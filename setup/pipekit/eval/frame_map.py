"""
Frame map: model-input pixels -> upright frame pixels, the inverse of the set builders' preprocessing
(pipekit.workflows.calib.prep). numpy only, so the reference, the render and the evaluation share it.

    letterbox_params(src_wh, out_hw)       (scale, pad_x, pad_y) exactly as prep.letterbox computes them
    crop_params(box, out_hw, padding)      (scale, tx, ty) exactly as prep.topdown_crop's affine
    to_frame(xy, preprocessing, items)     (N, K, 2) model px -> (N, K, 2) frame px, by the set's record

A set's preprocessing record names its kind (yolo_letterbox | topdown_crop), size [H, W], pad or padding and
the upright source size; crops also need each item's box.
"""
from __future__ import annotations

from typing import Mapping, Sequence, Tuple

import numpy as np


def letterbox_params(src_wh: Sequence[int], out_hw: Sequence[int]) -> Tuple[float, int, int]:
    """frame point p maps to p * scale + (pad_x, pad_y) (prep.letterbox)"""
    w, h = int(src_wh[0]), int(src_wh[1])
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    s = min(out_w / w, out_h / h)
    nw, nh = round(w * s), round(h * s)
    return s, (out_w - nw) // 2, (out_h - nh) // 2


def crop_params(box: Sequence[float], out_hw: Sequence[int], padding: float) -> Tuple[float, float, float]:
    """frame point p maps to p * scale + (tx, ty) (prep.topdown_crop: centre, padding, aspect fix, no rotation)"""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = (x2 - x1) * padding, (y2 - y1) * padding
    aspect = out_w / out_h
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    s = out_w / bw
    return s, out_w / 2 - s * cx, out_h / 2 - s * cy


def to_frame(xy: np.ndarray, preprocessing: Mapping, items: Sequence[Mapping]) -> np.ndarray:
    """
    xy (N, K, 2) in model-input pixels, one row per set item -> (N, K, 2) in upright frame pixels.
    NaN stays NaN (a frame without a person).
    """
    xy = np.asarray(xy, np.float64)
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError(f"expected (N, K, 2), got {xy.shape}")
    kind, size = preprocessing.get("kind"), preprocessing.get("size")
    if kind == "yolo_letterbox":
        src = preprocessing.get("source_size")
        if not src:
            raise ValueError("letterbox preprocessing without source_size [W, H]")
        s, px, py = letterbox_params(src, size)
        return (xy - np.array([px, py])) / s
    if kind == "topdown_crop":
        if len(items) != len(xy):
            raise ValueError(f"{len(items)} items for {len(xy)} rows")
        pad = float(preprocessing.get("padding", 1.25))
        out = np.empty_like(xy)
        for i, it in enumerate(items):
            s, tx, ty = crop_params(it["box"], size, pad)
            out[i] = (xy[i] - np.array([tx, ty])) / s
        return out
    raise ValueError(f"preprocessing kind {kind!r}: expected yolo_letterbox or topdown_crop")
