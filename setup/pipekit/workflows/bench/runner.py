"""
Bench modes over a chip and a host side; no HailoRT here, so tests drive it with fakes.

    Host            chip outputs -> the split's cut tensors -> tail.onnx -> decode to keypoints
    run_window      one timed window of one mode at one telemetry level
    summarize       per-window statistics (latency percentiles, FPS, power, energy per frame, counters)

Modes (edge plan 3.2):
    single      one frame in flight: send, chip, tail, decode, then the next frame; `frames` frames
    pipelined   up to `depth` frames on the chip; the host runs the tail of frame n while n+1.. are on the chip
    paced       frames released at `fps` (the camera's 30 fps); late releases go immediately and are counted
Levels (D11): T1 = timestamps + counters read at the window's start and end only; T2 = T1 + chip power
(the module's own averaging; nothing extra runs in the window) and chip temperature at the boundaries.
Each frame records, in monotonic ns: t_release (paced target; = t_send otherwise), t_send, t_chip (chip
outputs ready), t_tail (tail done), t_decode (keypoints ready).

Chip interface: infer(frame) -> outputs; submit(frame) -> token; collect(token) -> (outputs, chip_done_ns);
meter.start() / read() / stop(); temperature(). Outputs are per-frame arrays without a batch axis (HailoRT's
shapes); Host adds it before the cut layout.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pipekit.edge.identity import counter_delta, counters as read_counters, utc_ms
from pipekit.eval.cut_layout import match_outputs, to_cut_layout
from pipekit.inference.onnx_pose import simcc_decode, yolo_pose_decode

COLUMNS = ("idx", "t_release", "t_send", "t_chip", "t_tail", "t_decode")
YOLO_KPTS = 17


def _fits(arr: np.ndarray, cut_shape: Sequence[int]) -> bool:
    try:
        to_cut_layout(arr, cut_shape)
        return True
    except ValueError:
        return False


class Host:
    """the host side of the split: cut layout, tail.onnx, decode (the same code as kpt_probe)"""

    def __init__(self, tail_session, cuts: Mapping[str, Sequence[int]], decoder: str,
                 input_hw: Tuple[int, int], conf: float = 0.5, iou: float = 0.45):
        self.sess, self.cuts, self.decoder = tail_session, {k: tuple(v) for k, v in cuts.items()}, decoder
        self.input_hw, self.conf, self.iou = tuple(input_hw), conf, iou
        self.tail_inputs = [i.name for i in tail_session.get_inputs()]
        if set(self.tail_inputs) != set(self.cuts):
            raise ValueError(f"tail inputs {sorted(self.tail_inputs)} != split cut tensors {sorted(self.cuts)}")
        self.mapping: Optional[Dict[str, str]] = None          # chip output name -> cut tensor name

    def _cuts(self, outs: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        batched = {k: v.reshape((1,) + v.shape) for k, v in outs.items()}
        if self.mapping is None:                                # once: pair outputs with cuts by shape
            paired = match_outputs(batched, self.cuts)          # refuses ambiguous or incomplete pairings
            self.mapping = {k: next(n for n, s in self.cuts.items() if _fits(v, s)) for k, v in batched.items()}
            return paired
        return {self.mapping[k]: to_cut_layout(v, self.cuts[self.mapping[k]]) for k, v in batched.items()}

    def tail(self, outs: Mapping[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], List[np.ndarray]]:
        cuts = self._cuts(outs)
        feeds = {n: np.ascontiguousarray(cuts[n], dtype=np.float32) for n in self.tail_inputs}
        return cuts, self.sess.run(None, feeds)

    def decode(self, y: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, np.ndarray]:
        """keypoints (K, 3) of the best person, people found, its box (x1, y1, x2, y2; NaN for crops / none)"""
        nobox = np.full(4, np.nan, np.float32)
        if self.decoder == "simcc":
            return simcc_decode(y[0][0], y[1][0], self.input_hw), 1, nobox
        people = yolo_pose_decode(y[0][0], self.conf, self.iou)
        if not people:
            return np.full((YOLO_KPTS, 3), np.nan, np.float32), 0, nobox
        return people[0].keypoints, len(people), np.asarray(people[0].box, np.float32)


@dataclass(frozen=True)
class WindowSpec:
    mode: str                       # single | pipelined | paced
    level: str                      # warmup | T1 | T2
    seconds: float                  # pipelined, paced, warm-up: window length; single: a time cap
    frames: int = 0                 # single: frames to run (0 = time based)
    fps: float = 30.0               # paced
    depth: int = 4                  # pipelined


@dataclass
class Window:
    spec: WindowSpec
    utc_start: str
    utc_end: str
    t_begin: int
    t_end: int
    t: Dict[str, np.ndarray]
    counters_start: Dict[str, Any]
    counters_end: Dict[str, Any]
    temp_start: Optional[Dict[str, Any]]
    temp_end: Optional[Dict[str, Any]]
    power: Optional[Dict[str, Any]]
    kept: List[Tuple[int, Dict[str, np.ndarray], np.ndarray, int, np.ndarray]]   # (idx, cuts, kpts, people, box)
    late: int = 0                                                      # paced: releases after their target


def _safe(fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    try:
        return fn()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def run_window(chip, host: Host, frames: np.ndarray, spec: WindowSpec, power: bool = False, keep: int = 0,
               keep_cuts: bool = True, counters: Callable[[], Dict[str, Any]] = read_counters,
               clock: Callable[[], int] = time.monotonic_ns, sleep: Callable[[float], None] = time.sleep) -> Window:
    n = len(frames)
    rows: Dict[str, List[int]] = {c: [] for c in COLUMNS}
    kept: List[Tuple[int, Dict[str, np.ndarray], np.ndarray, int, np.ndarray]] = []
    late = 0

    def host_side(i: int, outs, t_release: int, t_send: int, t_chip: int) -> None:
        cuts, y = host.tail(outs)
        t_tail = clock()
        kp, people, box = host.decode(y)
        t_dec = clock()
        for c, v in zip(COLUMNS, (i, t_release, t_send, t_chip, t_tail, t_dec)):
            rows[c].append(v)
        if len(kept) < keep:
            kept.append((i, cuts if keep_cuts else {}, kp, people, box))

    c0, temp0 = counters(), _safe(chip.temperature) if power else None
    utc0, pw = utc_ms(), None
    if power:
        chip.meter.start()
    try:
        t_begin = clock()
        deadline = t_begin + int(spec.seconds * 1e9)
        if spec.mode == "single":
            i = 0
            while (i < spec.frames if spec.frames else True) and clock() < deadline:
                t_send = clock()
                outs = chip.infer(frames[i % n])
                host_side(i, outs, t_send, t_send, clock())
                i += 1
        elif spec.mode == "paced":
            period, i = int(1e9 / spec.fps), 0
            while (target := t_begin + i * period) < deadline:
                now = clock()
                if now < target:
                    sleep((target - now) / 1e9)
                elif now - target > period // 10:                       # more than 10 % of a period late
                    late += 1
                t_send = clock()
                outs = chip.infer(frames[i % n])
                host_side(i, outs, target, t_send, clock())
                i += 1
        elif spec.mode == "pipelined":
            inflight: deque = deque()
            i = 0
            while clock() < deadline:
                if len(inflight) >= spec.depth:
                    j, t_send, tok = inflight.popleft()
                    outs, t_chip = chip.collect(tok)
                    host_side(j, outs, t_send, t_send, t_chip)
                t_send = clock()
                inflight.append((i, t_send, chip.submit(frames[i % n])))
                i += 1
            while inflight:
                j, t_send, tok = inflight.popleft()
                outs, t_chip = chip.collect(tok)
                host_side(j, outs, t_send, t_send, t_chip)
        else:
            raise ValueError(f"unknown mode {spec.mode!r}")
        t_end = clock()
    finally:
        if power:
            try:
                pw = _safe(chip.meter.read)
            finally:
                chip.meter.stop()                                   # protection back on, also on failure
    temp1 = _safe(chip.temperature) if power else None
    c1, utc1 = counters(), utc_ms()
    t = {c: np.asarray(v, dtype=np.int64) for c, v in rows.items()}
    return Window(spec, utc0, utc1, t_begin, t_end, t, c0, c1, temp0, temp1, pw, kept, int(late))


def _stats(x_ms: np.ndarray) -> Dict[str, Optional[float]]:
    if x_ms.size == 0:
        return {k: None for k in ("p50", "p95", "p99", "mean", "min", "max")}
    p50, p95, p99 = np.percentile(x_ms, [50, 95, 99])
    return {"p50": round(float(p50), 4), "p95": round(float(p95), 4), "p99": round(float(p99), 4),
            "mean": round(float(x_ms.mean()), 4), "min": round(float(x_ms.min()), 4),
            "max": round(float(x_ms.max()), 4)}


def summarize(w: Window) -> Dict[str, Any]:
    t = w.t
    frames = int(t["idx"].size)
    seconds = (w.t_end - w.t_begin) / 1e9
    fps = frames / seconds if seconds > 0 else None
    ms = lambda a, b: (t[b] - t[a]) / 1e6
    power = w.power or None
    avg_w = power.get("avg_w") if power and "error" not in power else None
    out = {
        "mode": w.spec.mode, "level": w.spec.level,
        "utc_start": w.utc_start, "utc_end": w.utc_end,
        "spec": {"seconds": w.spec.seconds, "frames": w.spec.frames, "fps": w.spec.fps, "depth": w.spec.depth},
        "frames": frames, "seconds": round(seconds, 4), "fps": None if fps is None else round(fps, 3),
        "latency_ms": _stats(ms("t_send", "t_decode")),                 # what the application sees per frame
        "chip_ms": _stats(ms("t_send", "t_chip")),                      # write + chip + read back
        "tail_ms": _stats(ms("t_chip", "t_tail")),
        "decode_ms": _stats(ms("t_tail", "t_decode")),
        "power": power,
        "temp_start": w.temp_start, "temp_end": w.temp_end,
        "mj_per_frame": None if avg_w is None or not fps else round(avg_w / fps * 1000, 4),
        "counters": counter_delta(w.counters_start, w.counters_end),
    }
    if w.spec.mode == "paced":
        out["latency_from_release_ms"] = _stats(ms("t_release", "t_decode"))
        out["late_releases"] = w.late
    return out


def kept_arrays(w: Window) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """the kept frames -> (cut tensors, keypoints arrays), one row per frame; cuts {} when not kept"""
    if not w.kept:
        return {}, {}
    idx = np.asarray([k[0] for k in w.kept], np.int64)
    cuts = {name: np.concatenate([k[1][name] for k in w.kept]) for name in w.kept[0][1]}
    kps = np.stack([k[2] for k in w.kept]).astype(np.float32)
    people = np.asarray([k[3] for k in w.kept], np.int64)
    box = np.stack([k[4] for k in w.kept]).astype(np.float32)
    return ({"idx": idx, **cuts} if cuts else {}), {"idx": idx, "keypoints": kps, "people": people, "box": box}
