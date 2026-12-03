"""
Optimize workflow: RESOLVE -> RUN -> GATE -> RECORD

RESOLVE check host, disk, dfc version, split HAR, calib/probe sets (and their calib-check for
        this model's source ONNX, real sets only); render the model script
RUN     DFC Python API in a subprocess (hailo/optimize_worker.py in the DFC venv, via dfc_env)
GATE    normalization, effective level, 4-bit ratio applied, GPU visible to TF (GPU contracts)
RECORD  optmized/<model>/<record_key>/ ... optimize.json; outputs.json

pipekit side is stdlib only; numpy / TF / DFC are imported by the worker alone.
"""
import json, os, shutil, time
from pathlib import Path
from typing import Optional

import pipekit.hailo as _hailo
from pipekit.core.hashing import file_fact
from pipekit.core.outputs import place, write_outputs
from pipekit.core.proc import run_logged
from pipekit.core.stage import Stage
from pipekit.hailo.dfc import dfc_env, dfc_version
from pipekit.hailo.dfc_log import level_ok, parse_optimize_log
from pipekit.models.contract import Contract
from pipekit.models.optimize import (
    GatedOptimize,
    OptGateTelemetry,
    OptimizeInputs,
    OptimizeParams,
    OptimizeRecord,
    OptimizeRun,
    OptRecordTelemetry,
    OptResolveTelemetry,
    OptRunTelemetry,
)
from pipekit.models.stage import StageContext
from pipekit.workflows.calib.check_store import require_checks
from pipekit.workflows.calib.store import FRAMES, set_dir, verify_set

from .record import build_optimize_record

WORKER = Path(_hailo.__file__).resolve().parent / "optimize_worker.py"
ARTIFACT_MIN_FREE_GB = 5.0         # records only (HARs, probe outputs); DFC scratch is checked via requires.disk_gb
DEADLINE_MARGIN_S = 600         # under Slurm: leave this much to copy results back
SCRATCH_GLOB = "*_cache_*"          # DFC caches in the worker cwd, e.g. bias_correction_cache_g95fsafq



def render_script(p: OptimizeParams) -> str:
    lines = [
        f"normalization1 = normalization({list(p.mean)}, {list(p.std)})",
        f"model_optimization_flavor(optimization_level={p.opt_level}, compression_level=0)",
        f"model_optimization_config(compression_params, auto_4bit_weights_ratio={p.ratio})",
        f"model_optimization_config(calibration, calibset_size={p.calibset_size})",
        *p.script_extra,
    ]
    script = "\n".join(lines) + "\n"
    for needed in ("normalization(", "optimization_level=", "compression_level=0",
                   "auto_4bit_weights_ratio=", "calibset_size="):
        if needed not in script:
            raise ValueError(f"model script is missing {needed!r}:\n{script}")
    return script

def _dir_bytes(d: Path) -> int:
    return sum(
        f.stat().st_size
        for f in d.rglob("*") if f.is_file()) if d.exists() else 0

class ResolveOptimize(Stage):
    name = "optimize_resolve"
    telemetry_type = OptResolveTelemetry
    
    def run(self, ctx: StageContext, data: Contract) -> OptimizeInputs:
        t0, p, tel = time.monotonic(), OptimizeParams.from_params(data.params), self.telemetry
        if ctx.profile is not None and (why := data.requires.unmet(ctx.profile)):
            raise RuntimeError(f"host does not meet requirements: {why}")
        
        root = ctx.settings.artifact_root
        tel.work_free_gb = round(shutil.disk_usage(ctx.work_dir).free / 2 ** 30,1)
        tel.artifact_free_gb = round(shutil.disk_usage(root).free / 2 ** 30,1)
        if data.requires.disk_gb and tel.work_free_gb < data.requires.disk_gb:
            raise RuntimeError(f"{ctx.work_dir}: {tel.work_free_gb} GB free < {data.requires.disk_gb} GB required")
        if tel.artifact_free_gb < ARTIFACT_MIN_FREE_GB:
            raise RuntimeError(f"{root}: {tel.artifact_free_gb} GB free < {ARTIFACT_MIN_FREE_GB} GB")
        tel.dfc_version = dfc_version(ctx.settings.dfc_bin)
        if tel.dfc_version != p.dfc_version:
            raise RuntimeError(f"DFC {tel.dfc_version} at {ctx.settings.dfc_bin} != contract {p.dfc_version}")
        
        split_dir = root / "splits" / p.model_name / p.split_key
        split = json.loads((split_dir / "split.json").read_text()) # missing = incomplete split
        if split["record_key"] != p.split_key or split["net_name"] != p.model_name:
            raise ValueError(f"{split_dir}/split.json: key/net_name do not match the contract")
        if split["hw_arch"] != p.hw_arch:
            raise ValueError(f"split hw_arch {split['hw_arch']} != {p.hw_arch}")
        
        har = file_fact(split_dir / "backbone.har")
        if har.sha256 != split["har"]["sha256"]:
            raise ValueError(f"{har.path}: sha256 {har.sha256} != split.json {split['har']['sha256']}")
        tel.har_sha256 = har.sha256
        
        calib_dir, probe_dir = set_dir(root, "calibration", p.calib_set), set_dir(root, "probe", p.probe_set)
        calib, probe = verify_set(calib_dir), verify_set(probe_dir)                      # re-hashes frames.npy
        tel.calib_set, tel.probe_set, tel.synthetic = calib.set_key, probe.set_key, calib.synthetic
        if calib.role != "calibration" or probe.role != "probe":
            raise ValueError(f"roles: calib_set is {calib.role}, probe_set is {probe.role}")
        if calib.synthetic != probe.synthetic:
            raise ValueError("calib and probe sets must both be synthetic or both real")
        if calib.hwc != probe.hwc:
            raise ValueError(f"calib {calib.hwc} != probe {probe.hwc}")
        if calib.shape[0] < p.calibset_size:
            raise ValueError(f"calib set has {calib.shape[0]} frames < calibset_size {p.calibset_size}")
        if overlap := calib.refs() & probe.refs():
            raise ValueError(f"{len(overlap)} frame(s) in both calib and probe sets, e.g. {sorted(overlap)[:3]}")
        
        tel.calib_checks = require_checks(root, p.model_name, split["source_sha256"],    # real sets only
                                          {"calibration": calib, "probe": probe})
        tel.worker_sha256 = file_fact(WORKER).sha256          # the code that will produce the record
        
         
        
        dfc_dir = ctx.work_dir / "dfc"
        dfc_dir.mkdir(parents=True, exist_ok=True)
        script = render_script(p)
        script_path = dfc_dir / "model_script.alls"
        script_path.write_text(script)
        job_path = dfc_dir / "job.json"
        job_path.write_text(json.dumps({
            "har": str(har.path),
            "script": str(script_path),
            "calib": str(calib_dir / FRAMES),
            "probe": str(probe_dir / FRAMES),
            "calibset_size": p.calibset_size,
            "mean": list(p.mean),
            "std": list(p.std),
            "out_har": str(dfc_dir / "optimized.har"),
            "result": str(dfc_dir / "result.json"),
            "probe_outputs": str(dfc_dir / "probe_outputs.npz") if p.save_probe_outputs else None,
            "worker_sha256": tel.worker_sha256,                  # provenance only; the worker ignores it
        }, indent=2))
        tel.seconds = round(time.monotonic() - t0, 2)
        return OptimizeInputs(p, split, har, calib, calib_dir, probe, probe_dir,
                              script, script_path, job_path, dfc_dir, tel.dfc_version, tel.worker_sha256)
    
    
class RunOptimize(Stage):
    name = "optimize_run"
    telemetry_type = OptRunTelemetry
    
    
    @staticmethod
    def _timeout(ctx: StageContext) -> Optional[float]:
        left = ctx.profile.seconds_left() if ctx.profile is not None else None
        return None if left is None else max(60.0, left - DEADLINE_MARGIN_S)
    
    def run(self, ctx: StageContext, data:OptimizeInputs) -> OptimizeRun:
        t0, tel = time.monotonic(), self.telemetry
        tmp = data.dfc_dir / "tmp"
        tmp.mkdir(exist_ok=True)
        tel.timeout_s = self._timeout(ctx)
        cmd = [str(ctx.settings.dfc_bin / "python"), str(WORKER), str(data.job_path)]
        try:
            rc, _ = run_logged(cmd, data.dfc_dir, data.dfc_dir / "worker.log",
                               env=dfc_env(ctx, tmpdir=tmp), timeout=tel.timeout_s)
        finally:
            tel.tmp_bytes = _dir_bytes(tmp)
            shutil.rmtree(tmp, ignore_errors=True)
            for d in data.dfc_dir.glob(SCRATCH_GLOB):
                if d.is_dir():
                    tel.scratch_left_bytes += _dir_bytes(d)
                    shutil.rmtree(d, ignore_errors=True)
        tel.rc, tel.seconds = rc, round(time.monotonic() - t0, 2)
        
        result_path = data.dfc_dir / "result.json"
        if not result_path.exists():
            raise RuntimeError(f"worker rc={rc} and no result.json (killed or crashed): see dfc/worker.log")
        result = json.loads(result_path.read_text())
        tel.tf_gpus = result.get("tf_gpus", [])
        tel.optimize_seconds = result.get("timings_s", {}).get("optimize")
        tel.peak_rss_gb = result.get("peak_rss_gb")
        tel.error = result.get("error")
        if rc != 0 or not result.get("ok"):
            raise RuntimeError(f"worker rc={rc}: {result.get('error')}")
        log = data.dfc_dir / "hailo_sdk.client.log"
        if not log.exists():
            raise RuntimeError(f"no DFC log at {log}")
        return OptimizeRun(
            data,
            result,
            file_fact(data.dfc_dir / "optimized.har"),
            log, 
            rc, 
            tel.seconds,
            tel.scratch_left_bytes
        )
            
class GateOptimize(Stage):
    name = "optimize_gate"
    telemetry_type = OptGateTelemetry
    
    def run(self, ctx: StageContext, data: OptimizeRun) -> GatedOptimize:
        p, tel = data.inputs.params, self.telemetry
        facts = parse_optimize_log(data.log.read_text(errors="replace"))
        rels = [ o["native_vs_fp_rel"] for o in data.result["outputs"]]
        lvl_ok, tel.level_detail = level_ok(p.opt_level, facts)
        identical = bool(rels) and all(r == 0.0 for r in rels)    # two different graphs never agree to the last bit
        tf32 = data.result.get("emulation", {}).get("tf32")       # None = old worker        
        gates = {
            "normalization": bool(rels) and not identical and max(rels) <= p.native_fp_tol,
            "emulation": tf32 is False,                               # TF32 (A100 default) changes numerics; worker must disable and record it
            "level": lvl_ok,
            "ratio": p.ratio == 0 or facts["ratio_achieved"] is not None,
            "gpu": ctx.contract.requires.gpus == 0 or bool(data.result.get("tf_gpus")),
        }
        tel.gates, tel.started, tel.skipped = gates, facts["started"], facts["skipped"]
        tel.ratio_achieved, tel.four_bit_layers = facts["ratio_achieved"], facts["four_bit_layers"]
        tel.max_native_vs_fp_rel = max(rels) if rels else None
        if failed := [k for k, ok in gates.items() if not ok]:
            raise ValueError(
                f"gates failed {failed}: max native_vs_fp_rel={tel.max_native_vs_fp_rel}"
                f"{' (native and fp identical: comparison invalid)' if identical else ''}, tf32={tf32}, "
                f"level {p.opt_level} {tel.level_detail}, started={facts['started']}, "
                f"ratio_achieved={facts['ratio_achieved']}, tf_gpus={data.result.get('tf_gpus')}"
            )
        return GatedOptimize(data, facts, gates)
    
class RecordOptimize(Stage):
    """
    hardlinks (or copies) the outputs into optimized/<model>/<record_key>/, then optimze.json last.
    """
    name = "optimize_record"
    telemetry_type = OptRecordTelemetry
    
    def run(self, ctx: StageContext, data: GatedOptimize) -> OptimizeRecord:
        inp = data.run.inputs
        files = {
            "optimized.har": data.run.har.path,
            "model_script.alls": inp.script_path,
            "hailo_sdk.client.log": data.run.log,
            "result.json": inp.dfc_dir / "result.json",            
        }
        if (npz := inp.dfc_dir / "probe_outputs.npz").exists():
            files["probe_outputs.npz"] = npz
        facts = { name: file_fact(path) for name, path in files.items() }
        record = build_optimize_record(ctx, data, facts)
        
        dest = ctx.settings.artifact_root / "optimized" / record.model_name / record.record_key
        dest.mkdir(parents=True, exist_ok=True)
        marker = dest / "optimize.json"
        marker.unlink(missing_ok=True)              # re-run: mark incomplete before replacing files
        for name, path in files.items():
            place(path, dest / name)
        tmp = dest / "optimize.json.tmp"
        tmp.write_text(json.dumps(record.to_dict(), indent=2))
        os.replace(tmp, marker)
        write_outputs(ctx, dest)
        self.telemetry.record_key, self.telemetry.record_path = record.record_key, str(marker)
        return record
        
        
        