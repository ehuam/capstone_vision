"""
Render metrics and drawing without a take: error per frame, rolling jitter, the end still, spikes, the layout's
coordinates, and one drawn canvas (OpenCV). Run from setup/:  python -m pytest tests/test_video_render.py -q
"""
import numpy as np
import pytest

from pipekit.workflows.video import render as R

N, K = 120, 17


def _poses():
    rng = np.random.default_rng(0)
    fp = np.zeros((N, K, 2))
    fp[:, :, 0] = 300.0
    fp[:, :, 1] = np.linspace(400, 1000, K)
    fp[:60, :, 0] += np.arange(60)[:, None] * 5.0          # moving for 60 frames (5 px / frame) ...
    fp[60:, :, 0] += 59 * 5.0                               # ... then still where it stopped
    q = fp + rng.normal(0, 0.2, fp.shape)
    q[90, 16] += [0, 20.0]                                  # one INT8 ankle spike in the still
    return fp, q, np.full(N, 700.0)


def test_error_and_jitter():
    fp, q, box = _poses()
    px, pct = R.error_per_frame(q, fp, box)
    assert np.nanmedian(px) < 0.5 and pct[0] == pytest.approx(px[0] / 7.0)
    j = R.rolling_jitter(fp, 30)
    assert np.isnan(j[0]) and j[10] == pytest.approx(5.0) and j[100] == pytest.approx(0.0)


def test_end_still_and_spikes():
    fp, q, box = _poses()
    assert R.end_still(fp[:, 16], box, 0.5) == 59                 # last move: frame 58 -> 59
    s = R.summarize(q, fp, box, 16, 30, 0.5, 1.0)
    assert int(s["still_from"]) == 59 and np.nonzero(s["spike"])[0].tolist() == [90, 91]   # out and back
    assert R.still_jitter(fp[:, 16], 59) == pytest.approx(0.0) and R.still_jitter(q[:, 16], 59) > 1.0
    moving = np.cumsum(np.ones((N, 2)) * 10, axis=0)
    assert R.end_still(moving, box, 0.5) == N                     # no still at all


def test_layout_and_crop():
    lay = R.Layout((1920, 1080), 3, R.crop_region([[200, 300, 500, 1200], [250, 280, 520, 1180]]))
    x0, y0, x1, y1 = lay.crop
    assert (x0, y0) == (168, 188) and (x1, y1) == (552, 1280)     # union +10 %, clipped to the frame
    c = lay.to_canvas(np.array([[x0, y0]], float), 2)
    assert c[0] == pytest.approx([2 * lay.pw + lay.ix, lay.iy])
    assert lay.iy + lay.ih <= lay.sy and lay.ix + lay.iw <= lay.pw


def test_draw_canvas():
    pytest.importorskip("cv2")
    fp, q, box = _poses()
    lay = R.Layout((1920, 1080), 3, (0, 0, 720, 1280))
    s = R.summarize(q, fp, box, 16, 30, 0.5, 1.0)
    back, xs = R.trace_background(lay, 0, s["joint_fp32_y"], s["joint_int8_y"], int(s["still_from"]), s["spike"], "x")
    assert back.shape == (lay.strip, lay.pw, 3) and len(xs) == N and back.any()
    c = np.zeros((lay.h, lay.w, 3), np.uint8)
    R.draw_skeleton(c, lay.to_canvas(fp[0], 1), R.FP32_BGR, 3, K)
    assert c[:, lay.pw:2 * lay.pw].any() and not c[:, :lay.pw].any()
    lines = R.per_frame_lines("cfg", 4.0, 0.5, 1.0, np.nan, 10.8, (1, 1))
    assert lines[2].endswith("INT8 - px") and "people FP32 1 / INT8 1" in lines[3]
