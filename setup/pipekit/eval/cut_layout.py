"""
Cut layout: chip (DFC / HailoRT) outputs -> the split's cut tensors, the input of tail.onnx. numpy only, so the
same code serves kpt_probe on VM 102 (DFC emulator outputs) and bench on the edge (HEF outputs).
Moved unchanged from capstone_tools.kpt_probe 0.3.2 (2026-12-07); kpt_probe 0.3.3 imports it.

    dfc_to_cut       (N, 1, C, R) or (N, R, C) -> (N, R, C)       SimCC models' 3-D cuts
    dfc_to_nchw      (N, H, W, C) or (N, C, H, W) -> (N, C, H, W)  YOLO head convolutions
    to_cut_layout    by the cut's rank
    match_outputs    pair every chip output with the one cut tensor its shape fits (refuses ambiguity)
    rows             cut tensor -> rows for row_cosine
    split_cuts       split.json cut_tensors -> {name: shape} (the record, not tail.onnx, is the source)
    check_cuts       backbone outputs / tail inputs against the record's cut tensors
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np


def dfc_to_cut(arr: np.ndarray, cut_shape: Sequence[int]) -> np.ndarray:
    """
    DFC output -> the split's cut tensor layout. cut_shape is the backbone ONNX output shape
    [1, R, C]. DFC stores it as (N, 1, C, R): the last two axes transposed (proven against
    onnxruntime, session_log_2026-12-01_06 section 2.5). (N, R, C) is accepted as is.
    """
    want = tuple(int(v) for v in cut_shape[1:])
    if len(want) != 2:
        raise ValueError(f"cut shape {list(cut_shape)}: expected [1, R, C]")
    if arr.ndim == 3 and arr.shape[1:] == want:
        return arr
    if arr.ndim == 4 and arr.shape[1] == 1 and arr.shape[2:] == want[::-1]:
        return arr[:, 0].transpose(0, 2, 1)
    raise ValueError(f"DFC output {arr.shape} does not fit cut {list(cut_shape)} as (N,1,C,R) or (N,R,C)")


def dfc_to_nchw(arr: np.ndarray, cut_shape: Sequence[int]) -> np.ndarray:
    """
    DFC output -> a 4-D cut tensor's layout. cut_shape is [1, C, H, W] (the YOLO head convolutions);
    DFC stores it as (N, H, W, C) (probe_outputs.npz, 2026-12-05). (N, C, H, W) is accepted as is.
    A shape that fits both ways (C == H == W) is refused rather than guessed.
    """
    want = tuple(int(v) for v in cut_shape[1:])
    if len(want) != 3:
        raise ValueError(f"cut shape {list(cut_shape)}: expected [1, C, H, W]")
    c, h, w = want
    if arr.ndim != 4:
        raise ValueError(f"DFC output {arr.shape} does not fit cut {list(cut_shape)} as (N,H,W,C) or (N,C,H,W)")
    nhwc, nchw = arr.shape[1:] == (h, w, c), arr.shape[1:] == want
    if nhwc and nchw:
        raise ValueError(f"DFC output {arr.shape} fits cut {list(cut_shape)} both as (N,H,W,C) and (N,C,H,W)")
    if nhwc:
        return arr.transpose(0, 3, 1, 2)
    if nchw:
        return arr
    raise ValueError(f"DFC output {arr.shape} does not fit cut {list(cut_shape)} as (N,H,W,C) or (N,C,H,W)")


def to_cut_layout(arr: np.ndarray, cut_shape: Sequence[int]) -> np.ndarray:
    """By the cut's rank: [1, R, C] (SimCC models) -> dfc_to_cut; [1, C, H, W] (YOLO) -> dfc_to_nchw."""
    if len(cut_shape) == 3:
        return dfc_to_cut(arr, cut_shape)
    if len(cut_shape) == 4:
        return dfc_to_nchw(arr, cut_shape)
    raise ValueError(f"cut shape {list(cut_shape)}: expected [1, R, C] or [1, C, H, W]")


def match_outputs(dfc: Mapping[str, np.ndarray], cuts: Mapping[str, Sequence[int]]) -> Dict[str, np.ndarray]:
    """
    Pair each DFC output with the one cut tensor its shape fits (RTMW has two, of different
    sizes; YOLO nine, distinct by (C, H, W)). Refuses ambiguous or incomplete pairings rather than guess.
    """
    out: Dict[str, np.ndarray] = {}
    for key, arr in dfc.items():
        fits = []
        for name, shape in cuts.items():
            try:
                fits.append((name, to_cut_layout(arr, shape)))
            except ValueError:
                pass
        shapes = {n: list(s) for n, s in cuts.items()}
        if not fits:
            raise ValueError(f"DFC output {key} {arr.shape} does not fit any cut tensor {shapes} "
                             f"in the DFC layout")
        if len(fits) > 1:
            raise ValueError(f"DFC output {key} {arr.shape} is ambiguous: fits {[n for n, _ in fits]}")
        name, cut = fits[0]
        if name in out:
            raise ValueError(f"two DFC outputs fit cut tensor {name!r}")
        out[name] = cut
    if missing := set(cuts) - set(out):
        raise ValueError(f"no DFC output for cut tensors {sorted(missing)}")
    return out


def rows(x: np.ndarray) -> np.ndarray:
    """Cut tensor -> rows for row_cosine: (N, R, C) as is; (N, C, H, W) -> (N, H*W, C), one row per position."""
    if x.ndim == 4:
        n, c, h, w = x.shape
        return x.reshape(n, c, h * w).transpose(0, 2, 1)
    return x


def split_cuts(split_rec: Mapping[str, Any]) -> Dict[str, Tuple[int, ...]]:
    """split.json cut_tensors -> {tensor name: shape}. The record, not tail.onnx, is the source."""
    cuts = {}
    for t in split_rec.get("cut_tensors") or []:
        name, shape = t.get("tensor"), t.get("shape")
        if not name or not shape or not all(isinstance(v, int) for v in shape):
            raise ValueError(f"split.json cut_tensors entry without tensor name or integer shape: {t}")
        cuts[name] = tuple(shape)
    if not cuts:
        raise ValueError("split.json has no cut_tensors")
    return cuts


def check_cuts(cuts: Mapping[str, Sequence[int]], backbone, tail) -> None:
    """The backbone's outputs and the tail's inputs must be the split's cut tensors; shapes the
    tail declares (an RTM tail declares none) must equal the record's."""
    bb = {o.name for o in backbone.get_outputs()}
    if bb != set(cuts):
        raise ValueError(f"backbone outputs {sorted(bb)} != split cut tensors {sorted(cuts)}")
    for i in tail.get_inputs():
        if i.name not in cuts:
            raise ValueError(f"tail input {i.name!r} is not a split cut tensor {sorted(cuts)}")
        shape = list(i.shape or [])
        if shape and all(isinstance(v, int) for v in shape) and tuple(shape) != tuple(cuts[i.name]):
            raise ValueError(f"tail input {i.name!r} declares {shape}, split.json says {list(cuts[i.name])}")
