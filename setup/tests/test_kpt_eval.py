"""
kpt_probe and its library parts with stand-in ONNX sessions (no real models, no onnxruntime):
metrics, simcc_decode, the result record, the sinks, and one record end to end.
Run from setup/:  python tests/test_kpt_eval.py
"""
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capstone_tools.kpt_probe import (COLUMNS, dfc_to_cut, match_outputs, probe_or_error,  # noqa: E402
                                      script_extra)
from capstone_tools.sinks import JsonlSink, JsonSink, TableSink, make_sink                 # noqa: E402
from pipekit.eval.metrics import (group_medians, keypoint_error, rel_max_abs, row_cosine,  # noqa: E402
                                  summarize)
from pipekit.inference.onnx_pose import SimCCModel, simcc_decode                          # noqa: E402
from pipekit.models.inference import ModelSpec                                            # noqa: E402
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


def make_record(root: Path, name: str, native: np.ndarray, quant: np.ndarray, frames_sha: str,
                probe_key: str, extra: str = "", tag: str = "") -> Path:
    d = root / "optimized" / "rtm" / name
    d.mkdir(parents=True)
    opt = {"record_key": name, "model_name": "rtm", "opt_level": 1, "probe_set": probe_key,
           "inputs": {"split_key": "s1", "probe_frames_sha256": frames_sha},
           "normalization": {"mean": [10, 20, 30], "std": [50, 60, 70]}}
    if tag:
        opt["tag"] = tag                                 # records made after tags existed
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
        assert len(lines) == 6 and KptProbeResult.from_dict(json.loads(lines[1])) == res["noisy"]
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


def main():
    test_metrics()
    test_simcc_decode()
    test_layout_and_script()
    test_end_to_end()
    print("all passed")


if __name__ == "__main__":
    main()
