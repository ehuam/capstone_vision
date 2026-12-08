"""
bench without hardware: the runner's modes against a fake chip and a fake tail session; the plan, its inputs
and params; parse-hef contexts; the record's from_dict. No hailo_platform, no onnxruntime needed.
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipekit.models.bench import BENCH_RECORD_SCHEMA, BenchParams, BenchRecord
from pipekit.models.compile import COMPILE_RECORD_SCHEMA, CompileRecord
from pipekit.models.contract import Contract
from pipekit.workflows.bench.plan import BenchScheduler, bench_inputs, decoder_for
from pipekit.workflows.bench.runner import Host, WindowSpec, kept_arrays, run_window, summarize
from pipekit.workflows.bench.stages import parse_hef_contexts

K, H, W = 26, 256, 192
CUT = {"633": (1, K, 48)}                   # RTMPose: backbone output [1, R, C]; DFC / HailoRT give (1, C, R)


# ---------- fakes ----------
class FakeMeter:
    def __init__(self, fail_read=False):
        self.calls, self.running, self.fail_read = [], False, fail_read

    def start(self):
        self.calls.append("start"); self.running = True

    def read(self):
        self.calls.append("read")
        if self.fail_read:
            raise RuntimeError("sensor gone")
        return {"avg_w": 1.2, "min_w": 1.1, "max_w": 1.3, "samples": 5}

    def stop(self):
        self.calls.append("stop"); self.running = False


class FakeChip:
    def __init__(self, fail_at=None, fail_read=False):
        self.meter, self.n, self.fail_at = FakeMeter(fail_read), 0, fail_at
        self.inflight = 0
        self.max_inflight = 0

    def infer(self, frame):
        self.n += 1
        if self.fail_at is not None and self.n == self.fail_at:
            raise RuntimeError("chip fell over")
        return {"format_conversion1": np.full((1, 48, K), 0.5, np.float32)}       # HailoRT per-frame shape

    def submit(self, frame):
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        return self.infer(frame)

    def collect(self, token):
        self.inflight -= 1
        return token, time.monotonic_ns()

    def temperature(self):
        return {"ts0_c": 50.0, "ts1_c": 51.0}


class FakeTail:
    """simcc_x (1, K, W*2), simcc_y (1, K, H*2) with peaks at known bins"""
    def get_inputs(self):
        return [SimpleNamespace(name="633")]

    def run(self, _, feeds):
        assert feeds["633"].shape == (1, K, 48) and feeds["633"].dtype == np.float32
        sx, sy = np.zeros((1, K, W * 2), np.float32), np.zeros((1, K, H * 2), np.float32)
        sx[0, :, 100], sy[0, :, 50] = 1.0, 1.0
        return [sx, sy]


def fake_counters():
    return {"utc": "t", "cpu": {"user": 1, "nice": 0, "system": 1, "idle": 10, "iowait": 0, "irq": 0,
                                "softirq": 0, "steal": 0},
            "self_utime": 1, "self_stime": 1, "hailo_irq": {"hailo": 5}}


@pytest.fixture
def host():
    return Host(FakeTail(), CUT, "simcc", (H, W))


@pytest.fixture
def frames():
    return np.zeros((4, H, W, 3), np.uint8)


# ---------- runner ----------
def test_single_runs_frames_and_keeps_probe(host, frames):
    w = run_window(FakeChip(), host, frames, WindowSpec("single", "T1", 30.0, frames=10), keep=4,
                   counters=fake_counters)
    assert w.t["idx"].tolist() == list(range(10))
    assert all((w.t["t_decode"] >= w.t["t_tail"]) & (w.t["t_tail"] >= w.t["t_chip"]) & (w.t["t_chip"] >= w.t["t_send"]))
    cuts, kps = kept_arrays(w)
    assert cuts["633"].shape == (4, K, 48) and kps["keypoints"].shape == (4, K, 3)
    assert kps["box"].shape == (4, 4) and np.isnan(kps["box"]).all() and kps["people"].tolist() == [1] * 4
    assert kps["keypoints"][0, 0, 0] == pytest.approx(50.0) and kps["keypoints"][0, 0, 1] == pytest.approx(25.0)
    s = summarize(w)
    assert s["frames"] == 10 and s["latency_ms"]["p50"] is not None and s["power"] is None


def test_power_window_reads_and_stops(host, frames):
    chip = FakeChip()
    w = run_window(chip, host, frames, WindowSpec("single", "T2", 30.0, frames=3), power=True, counters=fake_counters)
    assert chip.meter.calls == ["start", "read", "stop"] and not chip.meter.running
    s = summarize(w)
    assert s["power"]["avg_w"] == 1.2 and s["mj_per_frame"] is not None and s["temp_start"]["ts0_c"] == 50.0


def test_power_stopped_when_chip_fails(host, frames):
    chip = FakeChip(fail_at=2)
    with pytest.raises(RuntimeError, match="fell over"):
        run_window(chip, host, frames, WindowSpec("single", "T2", 30.0, frames=5), power=True, counters=fake_counters)
    assert chip.meter.calls[-1] == "stop" and not chip.meter.running


def test_power_stopped_when_read_fails(host, frames):
    chip = FakeChip(fail_read=True)
    w = run_window(chip, host, frames, WindowSpec("single", "T2", 30.0, frames=2), power=True, counters=fake_counters)
    assert "error" in w.power and chip.meter.calls[-1] == "stop"
    assert summarize(w)["mj_per_frame"] is None


def test_pipelined_bounds_inflight_and_drains(host, frames):
    chip = FakeChip()
    w = run_window(chip, host, frames, WindowSpec("pipelined", "T1", 0.05, depth=3), counters=fake_counters)
    assert chip.max_inflight <= 3 and chip.inflight == 0
    assert sorted(w.t["idx"].tolist()) == list(range(len(w.t["idx"])))


def test_paced_releases_on_schedule(host, frames):
    w = run_window(FakeChip(), host, frames, WindowSpec("paced", "T1", 0.2, fps=50.0), counters=fake_counters)
    rel = np.diff(w.t["t_release"])
    assert len(w.t["idx"]) in (9, 10, 11) and np.all(rel == int(1e9 / 50))
    assert "latency_from_release_ms" in summarize(w)


def test_clip_window_keeps_keypoints_not_cuts(host, frames):
    w = run_window(FakeChip(), host, frames, WindowSpec("single", "clip", 30.0, frames=len(frames)),
                   keep=len(frames), keep_cuts=False, counters=fake_counters)
    cuts, kps = kept_arrays(w)
    assert cuts == {} and kps["keypoints"].shape == (len(frames), K, 3) and kps["idx"].tolist() == [0, 1, 2, 3]


def test_host_refuses_tail_inputs_not_in_split():
    with pytest.raises(ValueError, match="tail inputs"):
        Host(FakeTail(), {"other": (1, K, 48)}, "simcc", (H, W))


# ---------- params, contexts, record ----------
def test_params_refuse_unknown_and_bad_modes():
    base = dict(model_name="m", compile_key="k", probe_set="p", platform="edgesim", decoder="simcc")
    assert BenchParams.from_params(base).to_params()["modes"] == ["single", "pipelined", "paced"]
    with pytest.raises(ValueError, match="unknown"):
        BenchParams.from_params({**base, "colour": "rgb"})
    with pytest.raises(ValueError, match="subset"):
        BenchParams.from_params({**base, "modes": ["chip"]})
    with pytest.raises(ValueError, match="clip_set"):
        BenchParams.from_params({**base, "modes": ["clip"]})
    clip = BenchParams.from_params({**base, "modes": ["clip"], "clip_set": "C"}).to_params()
    assert clip["clip_set"] == "C" and "clip_set" not in BenchParams.from_params(base).to_params()


@pytest.mark.parametrize("text,want", [
    ("Architecture HEF was compiled for: HAILO8\nNetwork group name: x, Multi Context - Number of contexts: 4\n", 4),
    ("Network group name: x, Single Context\n", 1),
    ("nothing here", None),
])
def test_parse_hef_contexts(text, want):
    assert parse_hef_contexts(text) == want


def test_decoder_for():
    assert decoder_for("yolov8s_pose_640") == "yolov8_pose"
    assert decoder_for("rtmw_l_384x288") == "simcc"
    with pytest.raises(ValueError):
        decoder_for("vitpose")


def test_record_from_dict_refuses_other_schema():
    with pytest.raises(ValueError, match="schema"):
        BenchRecord.from_dict({"schema": BENCH_RECORD_SCHEMA + 1})


# ---------- plan ----------
def _compile(root: Path, model: str, key: str, tag="", synthetic=False, level=1, ratio=0.0, opt="o1"):
    d = root / "compiled" / model / key
    d.mkdir(parents=True)
    rec = {f: None for f in CompileRecord.__dataclass_fields__}
    rec.update(schema=COMPILE_RECORD_SCHEMA, record_key=key, contract_key="c", model_name=model, optimize_key=opt,
               opt_level=level, ratio_requested=ratio, ratio_achieved=None, synthetic=synthetic, hw_arch="hailo8",
               compiler_command=[], contexts=3, single_context_failed=False, facts={},
               tail={"path": f"splits/{model}/s1/tail.onnx", "sha256": "t"}, inputs={}, timings_s={},
               resources={}, tools={}, files={f"{model}.hef": {"sha256": "h", "bytes": 1}}, created_on={}, tag=tag)
    (d / "compile.json").write_text(json.dumps(rec))
    return rec


def test_plan_contracts_inputs_and_tags(tmp_path):
    _compile(tmp_path, "rtmpose_m_halpe26_256x192", "aaaa", tag="None", opt="o1")
    _compile(tmp_path, "rtmpose_m_halpe26_256x192", "bbbb", tag="E2 dw16")
    _compile(tmp_path, "yolov8n_pose_640", "cccc")
    _compile(tmp_path, "yolov8n_pose_640", "dddd", synthetic=True)
    od = tmp_path / "optimized" / "rtmpose_m_halpe26_256x192" / "o1"
    od.mkdir(parents=True)
    (od / "optimize.json").write_text(json.dumps({"tag": "E1 L1"}))
    probes = {"rtmpose_m_halpe26_256x192": "p_rtm", "yolov8n_pose_640": "p_yolo"}
    cs = BenchScheduler(tmp_path, "edgesim", probes).contracts()
    assert len(cs) == 3                                             # synthetic skipped
    by_key = {c.params["compile_key"]: c for c in cs}
    assert by_key["aaaa"].tag == "E1 L1" and by_key["bbbb"].tag == "E2 dw16" and by_key["cccc"].tag == ""
    assert by_key["cccc"].params["decoder"] == "yolov8_pose" and by_key["aaaa"].params["platform"] == "edgesim"
    assert by_key["aaaa"].requires.tags == frozenset({"hailo8"})
    assert [c.key for c in cs] == [c.key for c in BenchScheduler(tmp_path, "edgesim", probes).contracts()]
    assert bench_inputs(by_key["aaaa"], tmp_path) == [
        "compiled/rtmpose_m_halpe26_256x192/aaaa/compile.json",
        "compiled/rtmpose_m_halpe26_256x192/aaaa/rtmpose_m_halpe26_256x192.hef",
        "splits/rtmpose_m_halpe26_256x192/s1/split.json",
        "splits/rtmpose_m_halpe26_256x192/s1/tail.onnx",
        "probe/p_rtm/calib.json", "probe/p_rtm/frames.npy"]


def test_plan_clip_mode(tmp_path):
    _compile(tmp_path, "yolov8s_pose_640", "ffff")
    [c] = BenchScheduler(tmp_path, "edgesim", {"yolov8s_pose_640": "P"}, modes=["clip"],
                         clips={"yolov8s_pose_640": "CY"}, overrides={"cooldown_s": 0.0, "idle_s": 0.0}).contracts()
    assert c.params["clip_set"] == "CY" and c.params["modes"] == ["clip"] and c.label.endswith("_bench_clip")
    assert bench_inputs(c, tmp_path)[-2:] == ["clips/CY/calib.json", "clips/CY/frames.npy"]


def test_plan_needs_a_probe_per_model(tmp_path):
    _compile(tmp_path, "rtmw_l_384x288", "eeee")
    with pytest.raises(ValueError, match="no --probe"):
        BenchScheduler(tmp_path, "edgesim", {}).contracts()


def test_plan_overrides_change_the_key(tmp_path):
    _compile(tmp_path, "rtmw_l_384x288", "eeee")
    a = BenchScheduler(tmp_path, "edgesim", {"rtmw_l_384x288": "p"}).contracts()[0]
    b = BenchScheduler(tmp_path, "edgesim", {"rtmw_l_384x288": "p"}, overrides={"window_s": 10.0}).contracts()[0]
    c = BenchScheduler(tmp_path, "upboard", {"rtmw_l_384x288": "p"}).contracts()[0]
    assert len({a.key, b.key, c.key}) == 3
