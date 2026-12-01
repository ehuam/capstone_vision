"""
Preprocessing for calibration and probe sets. Pure functions on upright uint8 RGB frames.
Must equal deployment preprocessing (calibration runbook, B.3 and B.4).
"""
from typing import Sequence, Tuple

import cv2
import numpy as np

PREPS = ("yolo_letterbox", "topdown_crop")


def letterbox(rgb: np.ndarray, out_h: int, out_w: int, pad: int = 114
              ) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Keep aspect, scale to fit, pad centred (Hailo zoo base.yaml: centered: true).
    Returns (image, scale, (pad_x, pad_y)); frame point p maps to p * scale + pad.
    720x1280 upright -> 360x640, 140 px each side at 640x640.
    """
    h, w = rgb.shape[:2]
    s = min(out_w / w, out_h / h)
    nw, nh = round(w * s), round(h * s)
    out = np.full((out_h, out_w, 3), pad, np.uint8)
    px, py = (out_w - nw) // 2, (out_h - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, (px, py)


def topdown_crop(rgb: np.ndarray, box: Sequence[float], out_h: int, out_w: int,
                 padding: float = 1.25) -> np.ndarray:
    """
    mmpose top-down: box -> centre and size, size x padding, widened or heightened to the input
    aspect (out_w / out_h), affine warp (no rotation), border 0.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = (x2 - x1) * padding, (y2 - y1) * padding
    aspect = out_w / out_h
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    s = out_w / bw
    m = np.array([[s, 0, out_w / 2 - s * cx], [0, s, out_h / 2 - s * cy]], np.float32)
    return cv2.warpAffine(rgb, m, (out_w, out_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def contact_sheet(frames: np.ndarray, n: int = 16, cols: int = 4, tile: int = 256) -> np.ndarray:
    """
    n frames evenly spread over the set, tiled; BGR for cv2.imwrite
    """
    pick = np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int)
    tiles = []
    for i in pick:
        f = frames[i]
        s = tile / max(f.shape[:2])
        t = cv2.resize(f, (round(f.shape[1] * s), round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((tile, tile, 3), np.uint8)
        canvas[:t.shape[0], :t.shape[1]] = t
        cv2.putText(canvas, str(i), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        tiles.append(canvas)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    return cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)