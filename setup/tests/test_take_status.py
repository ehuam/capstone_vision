"""take_status rules; numbers modelled on the 2026-11-25 test take (10 s, both cameras)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capstone_tools.take_status import take_status


def cam(rgb=294, skipped=6, depth=300, rgb_gaps=0, depth_gaps=0, secs=10, stop="duration", fps=None, error=None):
    rspan, dspan = (rgb - 1) / 30, (depth - 1) / 30
    return {"error": error, "stop_reason": stop, "rgb_frames": rgb, "depth_frames": depth,
            "rgb_skipped_to_I": skipped, "rgb_gaps": rgb_gaps, "depth_gaps": depth_gaps,
            "rgb_span_s": rspan, "depth_span_s": dspan,
            "rgb_fps": fps if fps is not None else 30.0, "depth_fps": 30.0, "requested_s": secs}


def test_ok_like_test_take():
    s = {"front": cam(), "side": cam(rgb=284, skipped=16)}
    assert take_status(s, ["front", "side"], 10, False) == ("ok", [])


def test_interrupted_fails():
    st, why = take_status({"front": cam(stop="stopped")}, ["front"], 10, True)
    assert st == "failed" and "interrupted (Ctrl-C)" in why


def test_pipeline_stopped_fails():
    st, why = take_status({"front": cam(stop="pipeline_stopped")}, ["front"], 10, False)
    assert st == "failed" and any("stopped early" in r for r in why)


def test_missing_camera_fails():
    assert take_status({"front": cam()}, ["front", "side"], 10, False)[0] == "failed"


def test_error_fails():
    assert take_status({"front": cam(error="link check failed")}, ["front"], 10, False)[0] == "failed"


def test_short_span_fails():
    st, why = take_status({"front": cam(rgb=200, skipped=6, depth=206)}, ["front"], 10, False)
    assert st == "failed" and any("span" in r for r in why)


def test_few_gaps_degraded_120s():
    s = {"front": cam(rgb=3594, skipped=6, depth=3600, rgb_gaps=2, secs=120)}
    assert take_status(s, ["front"], 120, False)[0] == "degraded"


def test_many_gaps_fail_120s():
    s = {"front": cam(rgb=3594, skipped=6, depth=3600, depth_gaps=4, secs=120)}
    assert take_status(s, ["front"], 120, False)[0] == "failed"


def test_any_gap_fails_short_take():
    assert take_status({"front": cam(rgb_gaps=1)}, ["front"], 10, False)[0] == "failed"


def test_rgb_depth_mismatch_degraded():
    st, why = take_status({"front": cam(rgb=284, skipped=6, depth=300)}, ["front"], 10, False)
    assert st == "degraded" and any("differ by 10" in r for r in why)


def test_low_fps_degraded():
    assert take_status({"front": cam(fps=27.0)}, ["front"], 10, False)[0] == "degraded"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")