"""
kpt_probe and its library parts with stand-in ONNX sessions (no real models, no onnxruntime):
metrics, simcc_decode, yolo_pose_decode, the result record, the sinks, and records end to end
(SimCC and YOLO). Run from setup/:  python tests/test_kpt_eval.py
"""
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capstone_tools.kpt_probe import (COLUMNS, dfc_to_cut, dfc_to_nchw, match_outputs,     # noqa: E402
                                      probe_or_error, script_extra)
from capstone_tools.sinks import JsonlSink, JsonSink, TableSink, make_sink                 # noqa: E402
from pipekit.eval.metrics import (box_iou, group_medians, keypoint_error, rel_max_abs,     # noqa: E402
                                  row_cosine, summarize)
from pipekit.inference.onnx_pose import SimCCModel, simcc_decode, yolo_pose_decode        # noqa: E402
from pipekit.models.inference import LAYOUTS, ModelSpec                                   # noqa: E402
from pipekit.models.kpt_eval import KptProbeResult                                        # noqa: E402
from pipekit.workflows.calib.store import write_set                                       # noqa: E402

H, W, K, C, N = 8, 6, 26, 4, 5        # tiny crop, halpe26 keypoints, 4 features per row, 5 frames


def io_(name, shape):
    return SimpleNamespace(name=name, shape=shape)


class FakeBackbone:
    """input -> cut '633' (1, K, C): frame mean plus a fixed pattern"""
    def get_inputs(self):
        return [io_("input", [1, 3, H, W])]

    def get_outputs(self):
        return [io_("633", [1, K, C])]

    def run(self, _, feeds):
        x = feeds["input"]
        r, c = np.meshgrid(np.arange(K), np.arange(C), indexing="ij")
        return [(x.mean() + 0.1 * r + 0.01 * c)[None].astype(np.float32)]


class FakeTail:
    """cut (1, K, C) -> SimCC bins whose peak position follows each row's sum"""
    def get_inputs(self):
        return [io_("633", [])]

    def get_outputs(self):
        return [io_("simcc_x", [1, K, 2 * W]), io_("simcc_y", [1, K, 2 * H])]

    def run(self, _, feeds):
        rows = feeds["633"][0].sum(-1)
        px = np.round(np.abs(rows) * 7).astype(int) % (2 * W)
        py = np.round(np.abs(rows) * 5).astype(int) % (2 * H)
        sx = 1.0 - np.abs(np.arange(2 * W)[None] - px[:, None])
        sy = 0.9 - np.abs(np.arange(2 * H)[None] - py[:, None])
        return [sx[None].astype(np.float32), sy[None].astype(np.float32)]


def factory(path):
    return FakeBackbone() if path.name == "backbone.onnx" else FakeTail()


def test_metrics():
    a = np.zeros((2, 3, 3))
    b = a.copy()
    b[..., 0] += 3
    b[..., 1] += 4
    assert np.all(keypoint_error(a, a) == 0) and np.allclose(keypoint_error(b, a), 5)
    s = summarize(np.arange(11.0))
    assert s == {"median": 5.0, "p90": 9.0, "max": 10.0}, s
    g = group_medians(np.array([[1.0, 2.0, 9.0]]), {"first": (0, 1), "last": (2,)})
    assert g == {"first": 1.5, "last": 9.0}, g
    try:
        group_medians(np.zeros((1, 3)), {"bad": (3,)})
        raise AssertionError("out-of-range group accepted")
    except ValueError:
        pass
    x = np.random.default_rng(0).normal(size=(2, 3, 4))
    assert np.allclose(row_cosine(x, x), 1) and np.allclose(row_cosine(-x, x), -1)
    assert row_cosine(np.zeros((1, 4)), np.ones((1, 4)))[0] == 0
    assert rel_max_abs(x, x) == 0 and np.isclose(rel_max_abs(x * 1.1, x), 0.1)
    b1, b2 = np.array([0, 0, 2, 2]), np.array([1, 0, 3, 2])
    assert box_iou(b1, b1) == 1 and np.isclose(box_iou(b1, b2), 1 / 3) and box_iou(b1, b1 + 5) == 0
    print("metrics ok")


def test_simcc_decode():
    sx = np.zeros((2, K, 2 * W), np.float32)
    sy = np.zeros((2, K, 2 * H), np.float32)
    sx[:, :, 5] = 0.8                     # x = 5 / 2 = 2.5 px
    sy[:, :, 9] = 0.6                     # y = 9 / 2 = 4.5 px
    k = simcc_decode(sx, sy, (H, W))
    assert k.shape == (2, K, 3) and np.allclose(k[..., 0], 2.5) and np.allclose(k[..., 1], 4.5)
    assert np.allclose(k[..., 2], 0.6)    # min of the two peaks
    sess = SimpleNamespace(get_inputs=lambda: [io_("input", [1, 3, H, W])],
                           run=lambda _, feeds: [sx[:1], sy[:1]])
    spec = ModelSpec("m", Path("m.onnx"), "simcc", "halpe26", "rgb", (0, 0, 0), (1, 1, 1))
    person = SimCCModel(spec, sess)(np.zeros((H, W, 3), np.uint8))[0]
    assert np.array_equal(person.keypoints, k[0]) and np.isclose(person.score, 0.6)
    print("simcc_decode ok: batch decode equals SimCCModel's")


def test_layout_and_script():
    fp = np.random.default_rng(1).normal(size=(N, K, C)).astype(np.float32)
    dfc = fp.transpose(0, 2, 1)[:, None]                 # (N, 1, C, R) as DFC stores it
    assert np.array_equal(dfc_to_cut(dfc, [1, K, C]), fp)
    assert np.array_equal(dfc_to_cut(fp, [1, K, C]), fp)
    for bad in (fp[:, None], fp.transpose(0, 2, 1)):     # untransposed / wrong 3-D order
        try:
            dfc_to_cut(bad, [1, K, C])
            raise AssertionError(f"accepted {bad.shape}")
        except ValueError:
            pass
    two = {"a": [1, 133, 108], "b": [1, 133, 432]}       # RTMW: two cuts, told apart by shape
    got = match_outputs({"native_0": np.zeros((2, 1, 432, 133)), "native_1": np.zeros((2, 1, 108, 133))}, two)
    assert got["a"].shape == (2, 133, 108) and got["b"].shape == (2, 133, 432)
    alls = ("normalization1 = normalization([1, 2, 3], [4, 5, 6])\n"
            "model_optimization_flavor(optimization_level=1, compression_level=0)\n"
            "model_optimization_config(calibration, calibset_size=1024)\n\n"
            "quantization_param({dw*}, precision_mode=a16_w16)\n")
    assert script_extra(alls) == ("quantization_param({dw*}, precision_mode=a16_w16)",)
    print("layout ok: (N,1,C,R) -> (N,R,C), wrong orders refused, RTMW pairs by shape; script_extra ok")


def test_yolo_decode_and_layout():
    out = np.zeros((56, 100), np.float32)
    for a, (cx, cy, sc) in enumerate([(20, 20, 0.9), (21, 20, 0.8), (60, 60, 0.3)]):
        out[0:5, a] = (cx, cy, 10, 20, sc)
        out[5::3, a], out[6::3, a], out[7::3, a] = cx, cy, 0.7
    people = yolo_pose_decode(out, conf=0.5, iou=0.45)
    assert len(people) == 1 and np.isclose(people[0].score, 0.9)          # overlap suppressed, 0.3 below conf
    assert people[0].box == (15.0, 10.0, 25.0, 30.0) and people[0].keypoints.shape == (17, 3)
    assert len(yolo_pose_decode(out.T, 0.5, 0.45)) == 1                    # (A, 56) accepted
    assert yolo_pose_decode(out, conf=0.95) == []
    nchw = np.random.default_rng(3).normal(size=(2, 5, 4, 3)).astype(np.float32)
    nhwc = nchw.transpose(0, 2, 3, 1)                                      # DFC's (N, H, W, C)
    assert np.array_equal(dfc_to_nchw(nhwc, [1, 5, 4, 3]), nchw)
    assert np.array_equal(dfc_to_nchw(nchw, [1, 5, 4, 3]), nchw)
    for bad, shape in ((nhwc[:, :, :, :2], [1, 5, 4, 3]), (np.zeros((1, 4, 4, 4)), [1, 4, 4, 4])):
        try:
            dfc_to_nchw(bad, shape)
            raise AssertionError(f"accepted {bad.shape} for {shape}")
        except ValueError:
            pass
    heads = {"box": [1, 64, 8, 8], "score": [1, 1, 8, 8], "kpt": [1, 51, 8, 8]}   # one stride of the real nine
    got = match_outputs({f"native_{i}": np.zeros((2, 8, 8, c)) for i, c in enumerate((64, 1, 51))}, heads)
    assert {k: v.shape for k, v in got.items()} == {"box": (2, 64, 8, 8), "score": (2, 1, 8, 8), "kpt": (2, 51, 8, 8)}
    print("yolo decode ok: threshold, NMS, (A,56); layout ok: (N,H,W,C) -> (N,C,H,W), heads pair by (C,H,W)")


def make_record(root: Path, name: str, native: np.ndarray, quant: np.ndarray, frames_sha: str,
                probe_key: str, extra: str = "", tag: str = "", opt_extra: dict = None) -> Path:
    d = root / "optimized" / "rtm" / name
    d.mkdir(parents=True)
    opt = {"record_key": name, "model_name": "rtm", "opt_level": 1, "probe_set": probe_key,
           "inputs": {"split_key": "s1", "probe_frames_sha256": frames_sha},
           "normalization": {"mean": [10, 20, 30], "std": [50, 60, 70]}}
    if tag:
        opt["tag"] = tag                                 # records made after tags existed
    opt.update(opt_extra or {})
    (d / "optimize.json").write_text(json.dumps(opt))
    (d / "model_script.alls").write_text("model_optimization_flavor(optimization_level=1)\n" + extra)
    np.savez(d / "probe_outputs.npz", native_0=native, quant_0=quant)
    return d


def test_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        frames = np.random.default_rng(2).integers(0, 255, (N + 3, H, W, 3), dtype=np.uint8)
        cs, _, _ = write_set(root, "probe", frames, "test", {"kind": "topdown_crop", "color": "RGB"})
        split = root / "splits" / "rtm" / "s1"
        split.mkdir(parents=True)
        (split / "backbone.onnx").write_bytes(b"")
        (split / "tail.onnx").write_bytes(b"")
        (split / "split.json").write_text(json.dumps({"cut_tensors": [{"tensor": "633", "shape": [1, K, C]}]}))
        models = {"rtm": {"onnx": "rtm.onnx", "adapter": "simcc", "layout": "halpe26", "colour": "rgb",
                          "normalization": {"mean": [10, 20, 30], "std": [50, 60, 70]}}}

        bb = FakeBackbone()
        m, s = np.array([10, 20, 30], np.float32), np.array([50, 60, 70], np.float32)
        fp = np.stack([bb.run(None, {"input": ((f.astype(np.float32) - m) / s).transpose(2, 0, 1)[None]})[0][0]
                       for f in frames[:N]])
        native = fp.transpose(0, 2, 1)[:, None]
        sha = cs.frames_sha256
        cases = {
            "same": make_record(root, "same", native, native, sha, cs.set_key),
            "noisy": make_record(root, "noisy", native, native + 0.3, sha, cs.set_key, "quantization_param({dw*}, precision_mode=a16_w16)\n"),
            "badgate": make_record(root, "badgate", native * 1.1, native, sha, cs.set_key),
            "badlayout": make_record(root, "badlayout", fp[:, None], fp[:, None], sha, cs.set_key),
            "badsha": make_record(root, "badsha", native, native, "0" * 64, cs.set_key),
            "tagged": make_record(root, "tagged", native, native, sha, cs.set_key, tag="E9 own"),
            "ratio": make_record(root, "ratio", native, native, sha, cs.set_key,
                                 opt_extra={"ratio_requested": 0.3, "ratio_achieved": 0.31, "synthetic": False}),
            "synth": make_record(root, "synth", native, native, sha, cs.set_key, opt_extra={"synthetic": True}),
        }
        tags = {"same": "L1", "noisy": "E2 dw16", "badsha": "bad", "tagged": "E9 file"}
        res = {k: probe_or_error(d, root, models, root, session=factory, tags=tags) for k, d in cases.items()}

        r = res["same"]
        assert r.status == "ok" and r.n_frames == N and r.gate.passed, r
        assert r.error_px.median == 0 and r.error_px.max == 0 and r.gate.native_error_px_max == 0
        assert set(r.error_px.groups) == {"body", "ankles", "feet"} and r.row_cosine_median["633"] > 0.999
        r = res["noisy"]
        assert r.status == "ok" and r.error_px.max > 0 and r.script_extra == ("quantization_param({dw*}, precision_mode=a16_w16)",)
        assert res["badgate"].status == "gate_failed" and not res["badgate"].gate.passed
        assert res["badlayout"].status == "error" and "does not fit" in res["badlayout"].message
        assert res["badsha"].status == "error" and "frames sha" in res["badsha"].message
        assert res["badsha"].model_name == "rtm" and res["badsha"].tag == "bad"   # identity kept on errors
        assert res["same"].tag == "L1" and res["noisy"].tag == "E2 dw16" and res["badgate"].tag == ""
        assert res["tagged"].tag == "E9 own" and "--tags file says 'E9 file'" in res["tagged"].message
        assert res["tagged"].status == "ok"                           # a tag note is not a failure
        r = res["ratio"]
        assert r.status == "ok" and r.ratio_requested == 0.3 and r.ratio_achieved == 0.31 and r.synthetic is False
        assert res["same"].ratio_requested is None                    # older records: field absent
        r = res["synth"]
        assert r.status == "skipped" and r.synthetic is True and "synthetic" in r.message and r.error_px is None
        print("end to end ok: identical -> 0 px; noisy -> error > 0; gate, layout and sha failures reported; "
              "tags: record's own wins, --tags file fills the rest")

        # the record survives JSON and the sinks
        for x in res.values():
            assert KptProbeResult.from_dict(json.loads(json.dumps(x.to_dict()))) == x
        buf = io.StringIO()
        sink = JsonlSink(stream=buf)
        sink.open({})
        for x in res.values():
            sink.write(x)
        lines = buf.getvalue().splitlines()
        assert len(lines) == 8 and KptProbeResult.from_dict(json.loads(lines[1])) == res["noisy"]
        js = JsonSink(root / "out" / "k.json")
        js.open({"tool": "kpt_probe"})
        js.write(res["same"])
        js.close()
        doc = json.loads((root / "out" / "k.json").read_text())
        assert doc["header"]["tool"] == "kpt_probe" and doc["results"][0]["record_key"] == "same"
        tb = io.StringIO()
        table = TableSink(COLUMNS, tb)
        table.open({})
        for x in res.values():
            table.write(x)
        text = tb.getvalue()
        assert "gate_failed" in text and "does not fit" in text and "{dw*}" in text and "E2 dw16" in text
        print(text, end="")
        for kind, path, also in (("json", None, False), ("jsonl", None, True)):
            try:
                make_sink(kind, path, COLUMNS, also)
                raise AssertionError(f"make_sink accepted {kind} {path} {also}")
            except ValueError:
                pass
        print("record and sinks ok: JSON round trip, JSONL stream, JSON document, table")


YH = YW = 16          # tiny letterbox; the fake head puts one person's box at (6, 4)-(10, 12): height 8 px


class FakeYoloBackbone:
    """input -> two cut tensors in NCHW: 'k' (1, 34, 4, 4) from the frame mean, 's' (1, 2, 4, 4) = 0.9"""
    def get_inputs(self):
        return [io_("images", [1, 3, YH, YW])]

    def get_outputs(self):
        return [io_("k", [1, 34, 4, 4]), io_("s", [1, 2, 4, 4])]

    def run(self, _, feeds):
        m = feeds["images"].mean()
        k = (m + 0.1 * np.arange(34))[:, None, None] * np.ones((4, 4))
        return [k[None].astype(np.float32), np.full((1, 2, 4, 4), 0.9, np.float32)]


class FakeYoloTail:
    """cuts -> output0 (1, 56, 4): one person at anchor 0, score = mean of 's', keypoint j at
    (8 + mean of k channel j, 8 + mean of k channel 17 + j); a shift of k moves every keypoint"""
    def get_inputs(self):
        return [io_("k", [1, 34, 4, 4]), io_("s", [1, 2, 4, 4])]

    def get_outputs(self):
        return [io_("output0", [1, 56, 4])]

    def run(self, _, feeds):
        k, s = feeds["k"][0], feeds["s"][0]
        out = np.zeros((56, 4), np.float32)
        out[0:5, 0] = (8, 8, 4, 8, s.mean())
        out[5::3, 0] = 8 + k[0:17].mean((1, 2))
        out[6::3, 0] = 8 + k[17:34].mean((1, 2))
        out[7::3, 0] = 0.9
        return [out[None]]


def yolo_factory(path):
    return FakeYoloBackbone() if path.name == "backbone.onnx" else FakeYoloTail()


def test_yolo_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        frames = np.random.default_rng(4).integers(0, 255, (N, YH, YW, 3), dtype=np.uint8)
        cs, _, _ = write_set(root, "probe", frames, "test", {"kind": "yolo_letterbox", "color": "RGB"})
        split = root / "splits" / "yolo" / "y1"
        split.mkdir(parents=True)
        for f in ("backbone.onnx", "tail.onnx"):
            (split / f).write_bytes(b"")
        (split / "split.json").write_text(json.dumps({"cut_tensors": [{"tensor": "k", "shape": [1, 34, 4, 4]},
                                                                       {"tensor": "s", "shape": [1, 2, 4, 4]}]}))
        norm = {"mean": [0, 0, 0], "std": [255, 255, 255]}
        models = {"yolo": {"onnx": "y.onnx", "adapter": "yolov8_pose", "layout": "coco17", "colour": "rgb",
                           "normalization": norm, "calib_check": {"person_conf": 0.5}}}
        bb = FakeYoloBackbone()
        fp = [bb.run(None, {"images": (f.astype(np.float32) / 255).transpose(2, 0, 1)[None]}) for f in frames]
        k = np.stack([o[0][0] for o in fp]).transpose(0, 2, 3, 1)           # DFC stores (N, H, W, C)
        s = np.stack([o[1][0] for o in fp]).transpose(0, 2, 3, 1)

        def rec(name, qk, qs):
            d = root / "optimized" / "yolo" / name
            d.mkdir(parents=True)
            (d / "optimize.json").write_text(json.dumps({
                "record_key": name, "model_name": "yolo", "opt_level": 2, "probe_set": cs.set_key,
                "inputs": {"split_key": "y1", "probe_frames_sha256": cs.frames_sha256}, "normalization": norm}))
            (d / "model_script.alls").write_text("model_optimization_flavor(optimization_level=2)\n")
            np.savez(d / "probe_outputs.npz", native_0=k, native_1=s, quant_0=qk, quant_1=qs)
            return d

        shifted = k.copy()
        shifted[..., 0:17] += 1.0                                         # every keypoint 1 px to the right
        missing = s.copy()
        missing[:2] = 0.0                                                 # frames 0, 1: person score 0
        cases = {"same": rec("same", k, s), "shift": rec("shift", shifted, s),
                 "miss": rec("miss", k, missing), "none": rec("none", k, np.zeros_like(s))}
        res = {n: probe_or_error(d, root, models, root, session=yolo_factory) for n, d in cases.items()}

        r = res["same"]
        assert r.status == "ok" and r.gate.passed and r.gate.native_error_px_max == 0, r
        assert r.error_px.median == 0 and r.error_pct_box.median == 0 and set(r.error_px.groups) == set(LAYOUTS["coco17"])
        assert r.detection.box_iou_median == 1 and r.detection.misses == 0 and r.detection.quant_found == N
        assert set(r.row_cosine_median) == {"k", "s"}
        r = res["shift"]
        assert r.status == "ok" and np.isclose(r.error_px.median, 1.0, atol=1e-4), r.error_px
        assert np.isclose(r.error_pct_box.median, 12.5, atol=1e-3)         # 1 px of an 8 px box
        r = res["miss"]
        assert r.status == "ok" and r.detection.misses == 2 and r.detection.quant_found == N - 2
        assert "missed the person in 2 frame(s)" in r.message and r.error_px.median == 0
        r = res["none"]
        assert r.status == "ok" and r.error_px is None and r.detection.quant_found == 0
        assert "found no person in any frame" in r.message
        for x in res.values():
            assert KptProbeResult.from_dict(json.loads(json.dumps(x.to_dict()))) == x
        tb = io.StringIO()
        table = TableSink(COLUMNS, tb)
        table.open({})
        for x in res.values():
            table.write(x)
        print(tb.getvalue(), end="")
        print("yolo end to end ok: identical -> 0 px, IoU 1; shift 1 px -> 12.5 % of box height; "
              "misses counted; no person at all reported; JSON round trip")


def main():
    test_metrics()
    test_simcc_decode()
    test_layout_and_script()
    test_yolo_decode_and_layout()
    test_end_to_end()
    test_yolo_end_to_end()
    print("all passed")


if __name__ == "__main__":
    main()
