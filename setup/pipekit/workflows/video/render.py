"""
Render helpers (plan: claude/video_workflow_plan_2026-12-08.org, section 5): the per-frame metrics and the drawing.
numpy for the metrics (tested without OpenCV); cv2 only inside the drawing functions.

Metrics, per configuration, on upright-frame pixels (frame_map), the clip's detector box height as scale:
    error_per_frame   median over joints of |INT8 - FP32|, px and % of box height
    rolling_jitter    RMS frame-to-frame motion over all joints in the last W frames (FP32 and INT8)
    end_still         the final stretch where the FP32 trace joint moves less than still_pct_box % per frame
    spikes            INT8 trace-joint steps above spike_pct_box % of box height, inside the end still
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

RENDER_VERSION = "1.1.0"                                          # 1.1: settling trim on the end still
JOINTS = {"nose": 0, "left_ankle": 15, "right_ankle": 16}        # COCO-17 indices, shared by Halpe-26
COCO_EDGES = ((15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
              (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6))
HALPE_EXTRA = ((17, 18), (18, 19), (15, 20), (15, 22), (15, 24), (16, 21), (16, 23), (16, 25))
FP32_BGR, INT8_BGR = (255, 255, 255), (0, 140, 255)                # white, orange
SPIKE_BGR, STILL_BGR, CURSOR_BGR = (60, 60, 230), (60, 60, 60), (0, 220, 255)


# ---------------------------------------------------------------- metrics

def error_per_frame(int8: np.ndarray, fp32: np.ndarray, box_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(N, K, 2) each -> per-frame median joint distance in px and in % of box height"""
    d = np.linalg.norm(int8 - fp32, axis=-1)
    with np.errstate(all="ignore"):
        px = np.nanmedian(d, axis=1)
    return px, px / box_h * 100.0


def rolling_jitter(xy: np.ndarray, window: int) -> np.ndarray:
    """per frame: RMS of frame-to-frame joint motion over the last `window` frames (NaN for frame 0)"""
    step2 = np.nanmean(np.sum(np.diff(xy, axis=0) ** 2, axis=-1), axis=1)      # (N-1,) mean over joints
    out = np.full(len(xy), np.nan)
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(step2))])
    n = np.concatenate([[0], np.cumsum(~np.isnan(step2))])
    for i in range(1, len(xy)):
        lo = max(0, i - window)
        cnt = n[i] - n[lo]
        if cnt:
            out[i] = np.sqrt((c[i] - c[lo]) / cnt)
    return out


def steps_pct(xy: np.ndarray, box_h: np.ndarray) -> np.ndarray:
    """(N, 2) one joint -> frame-to-frame step in % of box height, aligned to the later frame (NaN for frame 0)"""
    s = np.full(len(xy), np.nan)
    s[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=-1) / box_h[1:] * 100.0
    return s


def end_still(fp32_joint: np.ndarray, box_h: np.ndarray, still_pct_box: float) -> int:
    """first frame of the final stretch where the FP32 joint moves less than still_pct_box % per frame"""
    s = steps_pct(fp32_joint, box_h)
    i = len(s)
    while i > 1 and s[i - 1] < still_pct_box:
        i -= 1
    return i - 1 if i < len(s) else len(s)


def summarize(int8: np.ndarray, fp32: np.ndarray, box_h: np.ndarray, joint: int, window: int,
              still_pct_box: float, spike_pct_box: float, still_trim: int = 0) -> Dict[str, np.ndarray]:
    """every per-frame series the render draws, for one configuration"""
    err_px, err_pct = error_per_frame(int8, fp32, box_h)
    s0 = min(len(fp32), end_still(fp32[:, joint], box_h, still_pct_box) + still_trim)   # settling trim    
    q_steps = steps_pct(int8[:, joint], box_h)
    spike = np.zeros(len(int8), bool)
    spike[s0:] = q_steps[s0:] > spike_pct_box
    return {"err_px": err_px, "err_pct": err_pct, "jit_fp32": rolling_jitter(fp32, window),
            "jit_int8": rolling_jitter(int8, window), "still_from": np.array(s0), "spike": spike,
            "joint_fp32_y": fp32[:, joint, 1], "joint_int8_y": int8[:, joint, 1]}


def still_jitter(xy: np.ndarray, s0: int) -> float:
    """RMS frame-to-frame motion of one joint (N, 2) from frame s0 to the end"""
    if len(xy) - s0 < 2:
        return float("nan")
    return float(np.sqrt(np.nanmean(np.sum(np.diff(xy[s0:], axis=0) ** 2, axis=-1))))


# ---------------------------------------------------------------- layout and drawing

class Layout:
    """1920 x 1080: header, three panels (text block + frame image), one trace graph under each panel, footer"""

    def __init__(self, size=(1920, 1080), panels: int = 3, crop=(0, 0, 720, 1280),
                 header=70, footer=36, strip=200, text=112):
        self.w, self.h = int(size[0]), int(size[1])
        self.n, self.header, self.footer, self.strip, self.text = panels, header, footer, strip, text
        self.pw = self.w // panels
        self.img_h = self.h - header - footer - strip - text
        x0, y0, x1, y1 = crop
        self.crop = (int(x0), int(y0), int(x1), int(y1))
        cw, ch = x1 - x0, y1 - y0
        self.scale = min(self.pw / cw, self.img_h / ch)
        self.iw, self.ih = int(round(cw * self.scale)), int(round(ch * self.scale))
        self.ix = (self.pw - self.iw) // 2
        self.iy = header + text + (self.img_h - self.ih) // 2
        self.sy = self.h - footer - strip

    def to_canvas(self, xy: np.ndarray, panel: int) -> np.ndarray:
        """upright frame px (..., 2) -> canvas px in a panel"""
        x0, y0 = self.crop[0], self.crop[1]
        return np.stack([(xy[..., 0] - x0) * self.scale + panel * self.pw + self.ix,
                         (xy[..., 1] - y0) * self.scale + self.iy], -1)


def crop_region(boxes: Sequence[Sequence[float]], frame_wh=(720, 1280), margin: float = 0.1) -> Tuple[int, int, int, int]:
    """one fixed region for the whole take: the union of the detector boxes, widened by `margin`, inside the frame"""
    b = np.asarray(boxes, float)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return (int(max(0, x0 - mx)), int(max(0, y0 - my)),
            int(min(frame_wh[0], x1 + mx)), int(min(frame_wh[1], y1 + my)))


def edges_for(k: int) -> Tuple[Tuple[int, int], ...]:
    return COCO_EDGES + (HALPE_EXTRA if k >= 26 else ())


def draw_skeleton(img, pts: np.ndarray, colour, thick: int, k: int) -> None:
    import cv2
    ok = ~np.isnan(pts).any(-1)
    for a, b in edges_for(k):
        if a < len(pts) and b < len(pts) and ok[a] and ok[b]:
            cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), colour, thick, cv2.LINE_AA)
    for i in np.nonzero(ok)[0]:
        cv2.circle(img, tuple(int(v) for v in pts[i]), thick + 1, colour, -1, cv2.LINE_AA)


def text(img, s: str, x: int, y: int, scale: float = 0.55, colour=(235, 235, 235), thick: int = 1) -> None:
    import cv2
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def trace_background(lay: Layout, panel: int, fp_y: np.ndarray, q_y: np.ndarray, s0: int, spike: np.ndarray,
                     label: str):
    """the static graph under one panel: still shaded, FP32 and INT8 trace-joint height, spike ticks"""
    import cv2
    w, h = lay.pw, lay.strip
    g = np.zeros((h, w, 3), np.uint8)
    n = len(fp_y)
    lo, hi = np.nanpercentile(fp_y, 1), np.nanpercentile(fp_y, 99)
    pad = max(10.0, (hi - lo) * 0.6)
    lo, hi = lo - pad, hi + pad
    top, bot = 22, h - 14
    ys = lambda v: np.clip(bot - (v - lo) / (hi - lo) * (bot - top), top, bot)
    xs = np.linspace(4, w - 4, n)
    if s0 < n:
        cv2.rectangle(g, (int(xs[s0]), top), (w - 4, bot), STILL_BGR, -1)
        text(g, "end still", int(xs[s0]) + 4, top + 14, 0.45, (200, 200, 200))
    for y, col, t in ((q_y, INT8_BGR, 1), (fp_y, FP32_BGR, 1)):
        pts = np.stack([xs, ys(y)], -1)
        ok = ~np.isnan(pts).any(-1)
        for seg in np.split(np.arange(n), np.nonzero(~ok)[0]):
            seg = seg[ok[seg]] if len(seg) else seg
            if len(seg) > 1:
                cv2.polylines(g, [pts[seg].astype(np.int32)], False, col, t, cv2.LINE_AA)
    for i in np.nonzero(spike)[0]:
        cv2.line(g, (int(xs[i]), bot + 2), (int(xs[i]), h - 2), SPIKE_BGR, 1)
    text(g, label, 6, 16, 0.45, (200, 200, 200))
    return g, xs


def stats(a: np.ndarray) -> Dict[str, float]:
    a = a[~np.isnan(a)]
    if not len(a):
        return {"median": None, "p95": None}
    return {"median": round(float(np.median(a)), 3), "p95": round(float(np.percentile(a, 95)), 3)}


def per_frame_lines(name: str, err_px: float, err_pct: float, jf: float, jq: float, chip_ms: float,
                    people: Tuple[int, int] = None) -> List[str]:
    f = lambda v, d=1: "-" if v is None or np.isnan(v) else f"{v:.{d}f}"
    out = [name,
           f"error  {f(err_px)} px  ({f(err_pct, 2)} % of box)",
           f"jitter 1 s  FP32 {f(jf)} px   INT8 {f(jq)} px",
           f"chip  {f(chip_ms, 2)} ms" + ("" if people is None else f"   people FP32 {people[0]} / INT8 {people[1]}")]
    return out
