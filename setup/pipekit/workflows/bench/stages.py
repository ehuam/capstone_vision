"""
Bench workflow (edge): RESOLVE -> RUN -> RECORD

RESOLVE  compile.json, split.json, probe set: hashes re-checked; cut tensors from the split record; identity and
         sensors (D10, D11); hailortcli parse-hef: contexts (the chip's count is the truth, C10; a different
         compile.json count is a note, not a failure)
RUN      cooldown; idle chip power (no network loaded); then the HEF is configured once and every mode runs
         warm-up (discarded), T1 window, T2 window, back to back. Per-frame timestamps to npz; the probe
         frames' cut tensors (float16: a YOLO frame's nine float32 cuts are ~4 MB) and keypoints kept from
         the first single T1 pass. Power is stopped in a finally.
         Mode clip: every clip frame once (single, T1), keypoints and boxes of all frames to
         keypoints_clip.npz (with the clip's frame numbers); no cut tensors; cooldown and idle skipped when 0.
RECORD   bench/<model>/<record_key>/ ... bench.json last; outputs.json

hailo_platform and onnxruntime are imported when RUN starts, so VM 102 can import this module (planning).
"""
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from pipekit.core.hashing import file_fact, sha256_file, sha256_json
from pipekit.core.outputs import place, write_outputs
from pipekit.core.proc import run_logged
from pipekit.core.stage import Stage
from pipekit.edge.identity import collect, sensors, utc_ms
from pipekit.eval.cut_layout import split_cuts
from pipekit.models.calib import CalibSet
from pipekit.models.bench import (
    BENCH_RECORD_SCHEMA,
    BenchInputs,
    BenchParams,
    BenchRecord,
    BenchRecordTelemetry,
    BenchResolveTelemetry,
    BenchRun,
    BenchRunTelemetry,
)
from pipekit.models.compile import CompileRecord
from pipekit.models.contract import Contract
from pipekit.models.split_record import SplitRecord
from pipekit.models.stage import StageContext

from .runner import Host, WindowSpec, kept_arrays, run_window, summarize

CONTEXTS_RE = re.compile(r"Number of contexts:\s*(\d+)", re.I)


def verify_probe(d: Path) -> CalibSet:
    """probe/<set>/calib.json + re-hashed frames.npy (as calib.store.verify_set; that package is not imported
    on the edge)"""
    rec = CalibSet.from_dict(json.loads((d / "calib.json").read_text()))
    got = sha256_file(d / "frames.npy")
    if got != rec.frames_sha256:
        raise ValueError(f"{d}/frames.npy: sha256 {got} != recorded {rec.frames_sha256}")
    return rec


def parse_hef_contexts(text: str):
    """hailortcli parse-hef -> contexts (Multi Context: 'Number of contexts: N'; Single Context: 1)"""
    found = [int(m) for m in CONTEXTS_RE.findall(text)]
    if found:
        return max(found)
    return 1 if re.search(r"single\s+context", text, re.I) else None


class ResolveBench(Stage):
    name = "bench_resolve"
    telemetry_type = BenchResolveTelemetry

    def run(self, ctx: StageContext, data: Contract) -> BenchInputs:
        t0, tel = time.monotonic(), self.telemetry
        p = BenchParams.from_params(data.params)
        if ctx.profile is not None and (why := data.requires.unmet(ctx.profile)):
            raise RuntimeError(f"host does not meet requirements: {why}")
        root = ctx.settings.artifact_root
        cdir = root / "compiled" / p.model_name / p.compile_key
        comp = CompileRecord.from_dict(json.loads((cdir / "compile.json").read_text()))
        if comp.record_key != p.compile_key:
            raise ValueError(f"{cdir}/compile.json: record_key {comp.record_key} != {p.compile_key}")
        hef_name = next(n for n in comp.files if n.endswith(".hef"))
        hef = file_fact(cdir / hef_name)
        if hef.sha256 != comp.files[hef_name]["sha256"]:
            raise ValueError(f"{hef.path}: sha256 differs from compile.json")
        tail = file_fact(root / comp.tail["path"])
        if tail.sha256 != comp.tail["sha256"]:
            raise ValueError(f"{tail.path}: sha256 differs from compile.json")
        sdir = tail.path.parent
        split = SplitRecord.from_dict(json.loads((sdir / "split.json").read_text())).to_dict()
        if split["tail"]["sha256"] != tail.sha256:
            raise ValueError(f"{sdir}/split.json: tail sha256 differs from tail.onnx")
        cuts = {k: list(v) for k, v in split_cuts(split).items()}
        pdir = root / "probe" / p.probe_set
        probe = verify_probe(pdir)                                    # re-hashes frames.npy
        clip_frames = clip = None
        if p.clip_set:
            cdir = root / "clips" / p.clip_set
            clip = verify_probe(cdir).to_dict()                       # same format and check as a probe set
            clip_frames = cdir / "frames.npy"

        identity = {**collect(ctx.work_dir), "sensors": sensors()}
        log = ctx.work_dir / "parse_hef.txt"
        rc, text = run_logged(("hailortcli", "parse-hef", str(hef.path)), ctx.work_dir, log, timeout=120)
        if rc != 0:
            raise RuntimeError(f"hailortcli parse-hef rc={rc}: see parse_hef.txt")
        contexts = parse_hef_contexts(text)
        notes = []
        if contexts is None:
            notes.append("parse-hef: no context count found")
        elif comp.contexts is not None and contexts != comp.contexts:
            notes.append(f"contexts: parse-hef {contexts}, compile.json {comp.contexts} (chip count used)")

        tel.hef_sha256, tel.contexts, tel.contexts_record = hef.sha256, contexts, comp.contexts
        tel.module_serial = identity["hailo"].get("serial_number")
        tel.environment_id = identity["environment_id"]
        tel.seconds = round(time.monotonic() - t0, 2)
        return BenchInputs(p, comp.to_dict(), split, hef, tail, pdir / "frames.npy", probe.to_dict(), cuts,
                           identity, log, contexts, notes, clip_frames, clip)


def _tail_session(path: Path, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class RunBench(Stage):
    name = "bench_run"
    telemetry_type = BenchRunTelemetry

    def run(self, ctx: StageContext, data: BenchInputs) -> BenchRun:
        from pipekit.hailo.hailort import HailoChip, idle_power

        t0, tel, p = time.monotonic(), self.telemetry, data.params
        tel.utc_start = utc_ms()
        out = ctx.work_dir / "bench"
        out.mkdir(parents=True, exist_ok=True)
        files: Dict[str, Path] = {"parse_hef.txt": data.parse_hef}

        tel.current = "cooldown"
        cooldown = {"utc_start": utc_ms(), "seconds": p.cooldown_s}
        time.sleep(p.cooldown_s)
        cooldown["utc_end"] = utc_ms()
        tel.current = "idle"
        if p.idle_s > 0:
            idle = {"utc_start": utc_ms(), **idle_power(p.idle_s, p.sampling_period_us, p.averaging)}
        else:
            idle = {"utc_start": utc_ms(), "skipped": True}
        idle["utc_end"] = utc_ms()
        tel.idle_w = idle.get("avg_w")

        frames = np.load(data.frames, allow_pickle=False)
        host = Host(_tail_session(data.tail.path, p.tail_threads), data.cuts, p.decoder, frames.shape[1:3])
        windows, run_windows = [], [{"step": "cooldown", **cooldown},
                                    {"step": "idle", "utc_start": idle["utc_start"], "utc_end": idle["utc_end"]}]
        with HailoChip(data.hef.path, p.depth, p.power_mode, p.sampling_period_us, p.averaging) as chip:
            if tuple(chip.input_shape) != tuple(frames.shape[1:]):
                raise ValueError(f"HEF input {list(chip.input_shape)} != probe frames {list(frames.shape[1:])}")
            describe = chip.describe()
            for mode in p.modes:
                if mode == "clip":
                    clip = np.load(data.clip_frames, mmap_mode="c")   # copy-on-write: HailoRT needs a writable buffer
                    if tuple(clip.shape[1:]) != tuple(chip.input_shape):
                        raise ValueError(f"clip frames {list(clip.shape[1:])} != HEF input {list(chip.input_shape)}")
                    tel.current = "clip/warmup"
                    run_window(chip, host, clip, WindowSpec("single", "warmup", p.warmup_s))
                    tel.current = "clip/T1"
                    w = run_window(chip, host, clip, WindowSpec("single", "clip", 3600.0, frames=len(clip)),
                                   keep=len(clip), keep_cuts=False)
                    if len(w.t["idx"]) != len(clip):
                        raise RuntimeError(f"clip window ran {len(w.t['idx'])} of {len(clip)} frames")
                    np.savez(out / "timings_single_clip.npz", **w.t)
                    _, kp_arr = kept_arrays(w)
                    kp_arr["frame"] = np.asarray([int(it["frame"]) for it in data.clip["items"]], np.int64)
                    np.savez(out / "keypoints_clip.npz", **kp_arr)
                    files["timings_single_clip.npz"] = out / "timings_single_clip.npz"
                    files["keypoints_clip.npz"] = out / "keypoints_clip.npz"
                    windows.append({**summarize(w), "mode": "clip"})
                    run_windows.append({"step": "clip", "utc_start": w.utc_start, "utc_end": w.utc_end})
                    tel.windows_done += 1
                    continue
                specs = {
                    "single": dict(seconds=120.0, frames=p.single_frames),
                    "pipelined": dict(seconds=p.window_s, depth=p.depth),
                    "paced": dict(seconds=p.window_s, fps=p.paced_fps),
                }[mode]
                tel.current = f"{mode}/warmup"
                run_window(chip, host, frames, WindowSpec(mode, "warmup", p.warmup_s,
                                                          **{k: v for k, v in specs.items() if k != "seconds"
                                                             and k != "frames"}))
                for level, power in (("T1", False), ("T2", True)):
                    tel.current = f"{mode}/{level}"
                    keep = len(frames) if (mode == "single" and level == "T1") else 0
                    w = run_window(chip, host, frames, WindowSpec(mode, level, **specs), power=power, keep=keep)
                    name = f"timings_{mode}_{level}.npz"
                    np.savez(out / name, **w.t)
                    files[name] = out / name
                    if keep:
                        cut_arr, kp_arr = kept_arrays(w)
                        cut_arr = {k: (v if k == "idx" else v.astype(np.float16)) for k, v in cut_arr.items()}
                        np.savez(out / "probe_cut.npz", **cut_arr)
                        np.savez(out / "keypoints_probe.npz", **kp_arr)
                        files["probe_cut.npz"], files["keypoints_probe.npz"] = out / "probe_cut.npz", out / "keypoints_probe.npz"
                    windows.append(summarize(w))
                    run_windows.append({"step": f"{mode}_{level}", "utc_start": w.utc_start, "utc_end": w.utc_end})
                    tel.windows_done += 1
        (out / "run_windows.json").write_text(json.dumps(run_windows, indent=2))
        files["run_windows.json"] = out / "run_windows.json"
        tel.current, tel.utc_end = "", utc_ms()
        tel.seconds = round(time.monotonic() - t0, 2)
        return BenchRun(data, cooldown, idle, describe, windows, files)


class RecordBench(Stage):
    name = "bench_record"
    telemetry_type = BenchRecordTelemetry

    def run(self, ctx: StageContext, data: BenchRun) -> BenchRecord:
        inp, root = data.inputs, ctx.settings.artifact_root
        p, ident, comp = inp.params, inp.identity, inp.compile
        serial = ident["hailo"].get("serial_number")
        key_inputs = {
            "hef_sha256": inp.hef.sha256,
            "tail_sha256": inp.tail.sha256,
            "probe_frames_sha256": inp.probe["frames_sha256"],
            "params": p.to_params(),
            "platform": p.platform,
            "module_serial": serial,
            "hailort": ident["hailo"].get("cli_version"),
            "environment_id": ident["environment_id"],
        }
        if inp.clip is not None:                                     # absent otherwise: probe records keep their keys
            key_inputs["clip_frames_sha256"] = inp.clip["frames_sha256"]
        facts = {n: file_fact(f) for n, f in data.files.items()}
        record = BenchRecord(
            schema=BENCH_RECORD_SCHEMA,
            record_key=sha256_json(key_inputs)[:16],
            contract_key=ctx.contract.key,
            model_name=p.model_name,
            compile_key=p.compile_key,
            optimize_key=comp["optimize_key"],
            opt_level=comp["opt_level"],
            ratio_requested=comp["ratio_requested"],
            platform=p.platform,
            module_serial=serial,
            environment_id=ident["environment_id"],
            hailort_version=ident["hailo"].get("cli_version"),
            probe_set=p.probe_set,
            decoder=p.decoder,
            params=p.to_params(),
            contexts=inp.contexts,
            contexts_record=comp["contexts"],
            hef={"path": str(inp.hef.path.relative_to(root)), "sha256": inp.hef.sha256, "bytes": inp.hef.bytes},
            tail={"path": str(inp.tail.path.relative_to(root)), "sha256": inp.tail.sha256},
            chip=data.chip,
            cooldown=data.cooldown,
            idle=data.idle,
            windows=data.windows,
            identity=ident,
            notes=list(inp.notes),
            inputs=key_inputs,
            files={n: {"sha256": f.sha256, "bytes": f.bytes} for n, f in facts.items()},
            created_on={"host": vars(ctx.host), "bundle_id": os.environ.get("PIPEKIT_BUNDLE_ID"),
                        "utc": utc_ms()},
            tag=ctx.contract.tag,
        )
        dest = root / "bench" / p.model_name / record.record_key
        dest.mkdir(parents=True, exist_ok=True)
        marker = dest / "bench.json"
        marker.unlink(missing_ok=True)
        for n, f in data.files.items():
            place(f, dest / n)
        tmp = dest / "bench.json.tmp"
        tmp.write_text(json.dumps(record.to_dict(), indent=2, default=str))
        os.replace(tmp, marker)
        write_outputs(ctx, dest)
        self.telemetry.record_key, self.telemetry.record_path = record.record_key, str(marker)
        return record
