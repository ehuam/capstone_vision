"""
calib-check and the optimize gate with stand-in ONNX sessions (no real models):
yolov8_pose and simcc adapters, the check record, and require_checks().
Run from the repo root:  python tests/test_calib_check.py
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipekit.inference import load_model                                    # noqa: E402
from pipekit.models.calib_check import CheckRules                           # noqa: E402
from pipekit.models.inference import ModelSpec                              # noqa: E402
from pipekit.workflows.calib.check import run_check                         # noqa: E402
from pipekit.workflows.calib.check_store import require_checks, write_check  # noqa: E402
from pipekit.workflows.calib.store import write_set                         # noqa: E402


class FakeYolo:
    """one confident person per frame, except frames whose top-left pixel is 0 (nobody)"""
    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 640, 640])]

    def run(self, _, feed):
        x = feed["images"]
        out = np.zeros((1, 56, 8400), np.float32)
        out[0, 2:4] = 10.0
        if x[0, 0, 0, 0] > 0:
            out[0, :4, 0] = (320, 320, 200, 500)
            out[0, 4, 0] = 0.9
            out[0, 5:, 0] = np.tile([300, 300, 0.8], 17)
        return [out]


class FakeSimCC:
    """scores high when channel 0 (R after normalization) is brighter than channel 2"""
    def __init__(self, k, h, w):
        self.k, self.h, self.w = k, h, w

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[1, 3, self.h, self.w])]

    def run(self, _, feed):
        x = feed["input"][0]
        peak = 0.9 if x[0].mean() > x[2].mean() else 0.3
        sx = np.zeros((1, self.k, 2 * self.w), np.float32)
        sy = np.zeros((1, self.k, 2 * self.h), np.float32)
        sx[0, :, self.w] = peak
        sy[0, :, self.h] = peak
        return [sx, sy]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, onnx = Path(tmp), Path(tmp) / "m.onnx"
        onnx.write_bytes(b"stand-in model")
        rules, env = CheckRules(), {"test": True}
        items = lambda n: [{"session": "s", "take": "t", "camera": "front", "frame": i} for i in range(n)]

        # YOLO: 32 letterboxed frames, one without a person -> 31/32 passes, 2 empty fails
        frames = np.full((32, 640, 640, 3), 114, np.uint8)
        frames[5, 0, 0] = 0
        cs, d, _ = write_set(root, "probe", frames, "calib_99", {"kind": "yolo_letterbox", "color": "RGB"}, items(32))
        spec = ModelSpec("yolov8m_pose_640", onnx, "yolov8_pose", "coco17", "rgb", (0, 0, 0), (255, 255, 255))
        rec = run_check(spec, cs, d, rules, load_model(spec, FakeYolo()), env)
        assert rec.passed and rec.results["frames_one_person"] == 31, rec.results
        p = write_check(root, rec)
        print(f"yolo ok: {rec.results['frames_one_person']}/32 one person, PASS, {p.name}")
        frames[6, 0, 0] = 0
        cs2, d2, _ = write_set(root, "probe", frames, "calib_99", {"kind": "yolo_letterbox", "color": "RGB", "v": 2}, items(32))
        assert not run_check(spec, cs2, d2, rules, load_model(spec, FakeYolo()), env).passed
        print("yolo ok: 30/32 fails")

        # SimCC: crops recorded RGB, model declares rgb -> pass; recorded BGR -> fails colour_order
        crops = np.zeros((32, 256, 192, 3), np.uint8)
        crops[..., 0], crops[..., 2] = 200, 60
        spec2 = ModelSpec("rtmpose_m_halpe26_256x192", onnx, "simcc", "halpe26", "rgb",
                          (123.675, 116.28, 103.53), (58.395, 57.12, 57.375))
        ccal, dcal, _ = write_set(root, "calibration", crops, "calib_99", {"kind": "topdown_crop", "color": "RGB"},
                                  [{**i, "take": "c"} for i in items(32)])
        cprb, dprb, _ = write_set(root, "probe", crops, "calib_99", {"kind": "topdown_crop", "color": "RGB"}, items(32))
        m = load_model(spec2, FakeSimCC(26, 256, 192))
        for cs_, d_ in ((ccal, dcal), (cprb, dprb)):
            r = run_check(spec2, cs_, d_, rules, m, env)
            assert r.passed and r.checks == {"body_score": True, "colour_order": True} and not r.warnings, r
            write_check(root, r)
        print(f"simcc ok: stored {r.results['stored_order']['body']} vs swapped "
              f"{r.results['swapped_order']['body']}, feet/body {r.results['feet_body_ratio']}")
        bgr, dbgr, _ = write_set(root, "probe", crops[..., ::-1].copy(), "calib_99",
                                 {"kind": "topdown_crop", "color": "BGR"}, items(32))
        rb = run_check(spec2, bgr, dbgr, rules, m, env)
        assert not rb.passed and not rb.checks["colour_order"] and rb.warnings, (rb.checks, rb.warnings)
        print(f"simcc ok: set recorded BGR fails colour_order; warning: {rb.warnings[0][:45]}...")

        # RTMW-style rule: min_body_score None -> no body rule; low raw scores still pass
        spec3 = ModelSpec("rtmw_l_384x288", onnx, "simcc", "halpe26", "rgb",
                          (123.675, 116.28, 103.53), (58.395, 57.12, 57.375))
        dark = crops.copy(); dark[..., 0], dark[..., 2] = 60, 200          # fake model scores 0.3 here
        cd, dd, _ = write_set(root, "probe", dark, "calib_99", {"kind": "topdown_crop", "color": "RGB", "d": 1}, items(32))
        r_off = run_check(spec3, cd, dd, CheckRules.from_dict({"min_body_score": None}), load_model(spec3, FakeSimCC(26, 256, 192)), env)
        r_on = run_check(spec3, cd, dd, rules, load_model(spec3, FakeSimCC(26, 256, 192)), env)
        assert r_off.passed and "body_score" not in r_off.checks and r_off.rules["min_body_score"] is None
        assert not r_on.passed and r_on.checks["body_score"] is False
        print("rules ok: min_body_score null skips the body rule; 0.5 fails a 0.3 body score")

        # gate
        sha = rec.onnx_sha256
        out = require_checks(root, spec2.name, sha, {"calibration": ccal, "probe": cprb})
        assert out["probe"]["passed"] is True
        for sets, why in (({"calibration": ccal, "probe": cs2}, "no calib-check"),
                          ({"calibration": ccal, "probe": bgr}, "no calib-check")):
            try:
                require_checks(root, spec2.name, sha, sets)
                raise AssertionError("gate passed")
            except ValueError as e:
                assert why in str(e), e
        write_check(root, rb)
        try:
            require_checks(root, spec2.name, sha, {"calibration": ccal, "probe": bgr})
            raise AssertionError("gate passed a failed check")
        except ValueError as e:
            assert "failed calib-check" in str(e), e
        synth = SimpleNamespace(synthetic=True, set_key="x")
        assert require_checks(root, "m", "0" * 64, {"calibration": synth, "probe": synth})["probe"]["passed"] is None
        print("gate ok: passes checked sets, refuses unchecked and failed ones, skips synthetic")
    print("all passed")


if __name__ == "__main__":
    main()
