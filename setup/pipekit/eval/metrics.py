"""
Keypoint fidelity metrics: a candidate (quantized emulator output now, HEF output later) against a
reference (FP32). Plain functions over numpy arrays; the caller decides where the arrays came from.

Shapes
    keypoints   (..., K, >=2)   x, y in model-input pixels (a score column may follow; ignored)
    cut tensors (..., R, C)     R rows (e.g. one per keypoint token), C features per row
    boxes       (..., 4)        x1, y1, x2, y2 in model-input pixels
"""
from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np


def keypoint_error(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Euclidean distance per keypoint, in pixels: (..., K, >=2) x 2 -> (..., K)."""
    a, b = np.asarray(candidate, np.float64), np.asarray(reference, np.float64)
    if a.shape[:-1] != b.shape[:-1] or a.shape[-1] < 2 or b.shape[-1] < 2:
        raise ValueError(f"keypoint shapes {a.shape} and {b.shape} do not match as (..., K, >=2)")
    return np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1])


def summarize(values: np.ndarray) -> Dict[str, float]:
    """median, 90th percentile and maximum over all values."""
    v = np.asarray(values, np.float64).ravel()
    if v.size == 0:
        raise ValueError("summarize: no values")
    if not np.all(np.isfinite(v)):
        raise ValueError("summarize: values contain NaN or inf")
    return {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}


def group_medians(err: np.ndarray, groups: Mapping[str, Sequence[int]]) -> Dict[str, float]:
    """
    Median error per keypoint group. err (..., K); groups maps a name to keypoint indices
    (pipekit.models.inference.LAYOUTS[layout] gives body / ankles / feet / face / hands).
    """
    e = np.asarray(err, np.float64)
    k = e.shape[-1]
    out = {}
    for name, idx in groups.items():
        idx = list(idx)
        if not idx or min(idx) < 0 or max(idx) >= k:
            raise ValueError(f"group {name!r}: indices {idx[:3]}... outside 0..{k - 1}")
        out[name] = float(np.median(e[..., idx]))
    return out


def row_cosine(candidate: np.ndarray, reference: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Cosine similarity per row along the last axis: (..., R, C) x 2 -> (..., R).
    A zero row in either tensor gives 0 (no direction to compare).
    Row cosine ignores scale, so it measures what survives a per-row normalization such as the
    ScaleNorm at the start of the RTM tails.
    """
    a, b = np.asarray(candidate, np.float64), np.asarray(reference, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"row_cosine: shapes {a.shape} and {b.shape} differ")
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    dot = np.sum(a * b, axis=-1)
    ok = (na > eps) & (nb > eps)
    return np.where(ok, dot / np.where(ok, na * nb, 1.0), 0.0)


def rel_max_abs(candidate: np.ndarray, reference: np.ndarray) -> float:
    """max |candidate - reference| / max |reference| (absolute if the reference is all zero)."""
    a, b = np.asarray(candidate, np.float64), np.asarray(reference, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"rel_max_abs: shapes {a.shape} and {b.shape} differ")
    scale = float(np.abs(b).max()) if b.size else 0.0
    diff = float(np.abs(a - b).max()) if a.size else 0.0
    return diff / scale if scale > 0 else diff


def box_iou(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Intersection over union of boxes (..., 4) x1, y1, x2, y2 -> (...). Empty union gives 0."""
    a, b = np.asarray(candidate, np.float64), np.asarray(reference, np.float64)
    if a.shape != b.shape or a.shape[-1] != 4:
        raise ValueError(f"box_iou: shapes {a.shape} and {b.shape} do not match as (..., 4)")
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih

    def area(x):
        return np.clip(x[..., 2] - x[..., 0], 0, None) * np.clip(x[..., 3] - x[..., 1], 0, None)

    union = area(a) + area(b) - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)
