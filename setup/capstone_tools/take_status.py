"""
Status of one recorded take, from what was actually captured, not only from errors.
Pure function (no DepthAI): tested in tests/test_take_status.py.

failed    a camera error / missing summary / unfinished thread; Ctrl-C; any stop other than reaching
          the requested duration; a span too short; gaps above max_gap_fraction of expected frames
degraded  1 gap up to that limit; fps over the span below min_fps; RGB (+ frames skipped to the first
          I-frame) and depth counts differing by more than max_rgb_depth_diff
ok        none of the above
"""
from __future__ import annotations

CRITERIA = {
    "fps": 30,
    "span_tolerance_s": 1.5,        # span >= requested - this (first-I-frame wait + loop end)
    "min_fps": 28.5,                # over the recorded span (same as the link check's MIN_FPS)
    "max_gap_fraction": 0.001,      # gaps above 0.1 % of expected frames -> failed
    "max_rgb_depth_diff": 2,        # |(rgb written + skipped to I) - depth|
}


def take_status(summary: dict, cameras: list[str], requested_s: float, interrupted: bool,
                c: dict = CRITERIA) -> tuple[str, list[str]]:
    failed: list[str] = []
    degraded: list[str] = []
    if interrupted:
        failed.append("interrupted (Ctrl-C)")
    expected = requested_s * c["fps"]
    max_gaps = int(c["max_gap_fraction"] * expected)          # 120 s -> 3; short test takes -> 0
    min_span = requested_s - c["span_tolerance_s"]
    for k in cameras:
        s = summary.get(k)
        if s is None:
            failed.append(f"{k}: no summary")
            continue
        if s.get("error"):
            failed.append(f"{k}: error: {s['error']}")
            continue
        if s.get("stop_reason") != "duration":
            failed.append(f"{k}: stopped early ({s.get('stop_reason')})")
        for stream in ("rgb", "depth"):
            n, g = s.get(f"{stream}_frames", 0), s.get(f"{stream}_gaps", 0)
            span, fps = s.get(f"{stream}_span_s") or 0.0, s.get(f"{stream}_fps")
            if n == 0:
                failed.append(f"{k}: no {stream} frames")
                continue
            if span < min_span:
                failed.append(f"{k}: {stream} span {span:.2f} s < {min_span:.2f} s")
            if g > max_gaps:
                failed.append(f"{k}: {g} {stream} gaps > {max_gaps} allowed")
            elif g > 0:
                degraded.append(f"{k}: {g} {stream} gap(s)")
            if fps is not None and fps < c["min_fps"]:
                degraded.append(f"{k}: {stream} {fps:.2f} fps < {c['min_fps']}")
        if s.get("rgb_frames") and s.get("depth_frames"):
            diff = abs(s["rgb_frames"] + s.get("rgb_skipped_to_I", 0) - s["depth_frames"])
            if diff > c["max_rgb_depth_diff"]:
                degraded.append(f"{k}: rgb+skipped vs depth differ by {diff}")
    status = "failed" if failed else "degraded" if degraded else "ok"
    return status, failed + degraded