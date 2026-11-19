"""DFC worker: runs ONE job inside ~/envs/hailo-dfc using the DFC Python API.
   Launched by the orchestrator:  <dfc_python> -m pipeline.dfc_worker <job_dir>
   Reads  job_dir/job.json + job_dir/worker_input.json
   Writes job_dir/{step_events,metrics,layer_snr}.dfc.jsonl, HAR/HEF/profile files, result.json
   Only stdlib + pipeline.recorder/backends.base are imported before hailo_sdk_client."""
from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Optional

from pipeline.backends.base import StepResult
from pipeline.recorder import AsyncSink, make_recorder

DOWNGRADE_RE = re.compile(r"reduc\w* optimization level", re.I)


@dataclass
class DFCContext:
    """Shared, mutable state handed to every step (the runner lives here between steps)."""
    job_dir: Path
    spec: dict
    inp: dict
    record: Any
    metric: Any
    runner: Any = None
    net: str = ""
    effective_opt_level: Optional[int] = None
    outputs: list[str] = field(default_factory=list)

    def out(self, name: str) -> Path:
        self.outputs.append(name)
        return self.job_dir / name


def state_name(runner) -> str:
    st = getattr(runner, "state", None)
    return getattr(st, "name", str(st))


def model_script(spec: dict) -> str:
    """Always explicit: DFC defaults are optimization_level=2, compression_level=1."""
    lines = [f'model_optimization_flavor(optimization_level={spec["opt_level"]}, '
             f'compression_level={spec["compression_level"]})']
    if spec.get("calibset_size"):
        lines.append(f'model_optimization_config(calibration, calibset_size={spec["calibset_size"]})')
    if spec["compression_ratio"] > 0:
        # UNVERIFIED against DFC 3.34 docs (bring-up Next Step 2)
        lines.append("model_optimization_config(compression_params, "
                     f'auto_4bit_weights_ratio={spec["compression_ratio"]})')
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- steps ----
def preflight(ctx: DFCContext) -> StepResult:
    import hailo_sdk_client                                      # TF loads here
    ver = getattr(hailo_sdk_client, "__version__", "unknown")
    want = ctx.inp.get("expected_dfc_version")
    facts = {"dfc_version": ver, "expected": want,
             "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if want and ver != want:
        return StepResult("failed", {**facts, "error": f"DFC {ver} != expected {want}"})
    return StepResult("ok", facts)


def parse(ctx: DFCContext) -> StepResult:
    from hailo_sdk_client import ClientRunner
    s = ctx.spec
    ctx.net = re.sub(r"[^A-Za-z0-9_]", "_", s["model_name"])
    ctx.runner = ClientRunner(hw_arch=s["hw_arch"])
    t0 = time.monotonic()
    ctx.runner.translate_onnx_model(
        str(ctx.job_dir / "input.onnx"),
        ctx.net,
        start_node_names=s["start_nodes"] or None,
        end_node_names=s["cut_nodes"] or None,
        net_input_shapes=s["net_input_shapes"],
    )
    secs = round(time.monotonic() - t0, 2)
    ctx.runner.save_har(str(ctx.out(f"{ctx.net}.har")))
    ctx.metric("parse_seconds", secs, "s", "dfc-api")
    st = state_name(ctx.runner)
    return StepResult("ok" if st == "HAILO_MODEL" else "failed",
                      {"seconds": secs, "runner_state": st})


def optimize(ctx: DFCContext) -> StepResult:
    s = ctx.spec
    script = model_script(s)
    ctx.out("opt.alls").write_text(script)
    ctx.runner.load_model_script(script)
    t0 = time.monotonic()
    ctx.runner.optimize(ctx.inp["calib_path"])                   # .npy -> CalibrationDataType.auto
    secs = round(time.monotonic() - t0, 2)
    ctx.runner.save_har(str(ctx.out(f"{ctx.net}_optimized.har")))
    st = state_name(ctx.runner)

    # effective level: private mo_flavor if exposed, else the documented log warning
    flavor = getattr(getattr(ctx.runner, "_sdk_backend", None), "mo_flavor", None)
    flavor_level = getattr(flavor, "optimization_level", None)
    sdk_log = ctx.job_dir / "hailo_sdk.client.log"
    downgraded = sdk_log.exists() and bool(DOWNGRADE_RE.search(sdk_log.read_text(errors="replace")))
    if isinstance(flavor_level, int):
        eff = flavor_level
    else:
        eff = 0 if downgraded else s["opt_level"]
    ctx.effective_opt_level = eff
    ctx.metric("optimize_seconds", secs, "s", "dfc-api")
    ctx.metric("effective_opt_level", eff, "", "mo_flavor" if isinstance(flavor_level, int) else "log")
    facts = {"seconds": secs, "runner_state": st, "requested_opt_level": s["opt_level"],
             "effective_opt_level": eff, "log_downgrade": downgraded,
             "mo_flavor": repr(flavor)[:500] if flavor is not None else None}
    if st != "QUANTIZED_MODEL":                                  # quantization did not finish
        return StepResult("failed", {**facts, "error": f"runner state {st} after optimize"})
    return StepResult("degraded" if eff != s["opt_level"] else "ok", facts)


def compile_(ctx: DFCContext) -> StepResult:
    t0 = time.monotonic()
    hef = ctx.runner.compile()
    secs = round(time.monotonic() - t0, 2)
    ctx.out(f"{ctx.net}.hef").write_bytes(hef)
    ctx.metric("compile_seconds", secs, "s", "dfc-api")
    ctx.metric("hef_bytes", len(hef), "B", "dfc-api")
    st = state_name(ctx.runner)
    return StepResult("ok" if st == "COMPILED_MODEL" and len(hef) > 0 else "failed",
                      {"seconds": secs, "runner_state": st, "hef_bytes": len(hef)})


def _numeric_leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numeric_leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, float(obj)


def profile(ctx: DFCContext) -> StepResult:
    """Non-fatal: profiler output is useful, not required for a valid .hef."""
    try:
        res = ctx.runner.profile()                               # (summary, csv, latency, accuracy)
    except Exception as e:
        return StepResult("warn", {"error": f"{e.__class__.__name__}: {e}"})
    summary = res[0] if isinstance(res, (tuple, list)) else res
    ctx.out("profile_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if isinstance(res, (tuple, list)) and len(res) > 1 and res[1] is not None:
        ctx.out("profile_layers.csv").write_text(str(res[1]))
    n = 0
    for name, val in _numeric_leaves(summary if isinstance(summary, dict) else {}):
        ctx.metric(f"profile.{name}", val, "", "profiler"); n += 1
    return StepResult("ok", {"numeric_fields": n})


def analyze_noise(ctx: DFCContext) -> StepResult:
    """Optional per-layer SNR (expensive on CPU). Docs: 64..200 images, not the calib set."""
    cfg = ctx.spec.get("analyze_noise")
    if not cfg:
        return StepResult("skipped")
    t0 = time.monotonic()
    ctx.runner.analyze_noise(ctx.inp["noise_data_path"], batch_size=cfg.get("batch_size", 2),
                             data_count=cfg.get("data_count", 64))
    secs = round(time.monotonic() - t0, 2)
    stats = ctx.runner.get_params_statistics()
    rows = 0
    with ctx.out("layer_snr.dfc.jsonl").open("w") as fh:
        for key in stats:                                        # ModelParams is dict-like
            if "layer_noise_analysis" in key:
                val = stats.get(key)
                vals = val.tolist() if hasattr(val, "tolist") else val
                fh.write(json.dumps({"key": key, "value": vals}) + "\n"); rows += 1
    ctx.runner.save_har(str(ctx.out(f"{ctx.net}_noise.har")))  # profiler can render SNR from this
    ctx.metric("analyze_noise_seconds", secs, "s", "dfc-api")
    return StepResult("ok" if rows else "warn", {"seconds": secs, "snr_keys": rows})


STEPS = [("PREFLIGHT", preflight), ("PARSE", parse), ("OPTIMIZE", optimize),
         ("COMPILE", compile_), ("PROFILE", profile), ("NOISE", analyze_noise)]


# ----------------------------------------------------------------- main ----
def main(job_dir: Path) -> int:
    spec = json.loads((job_dir / "job.json").read_text())
    inp = json.loads((job_dir / "worker_input.json").read_text())
    sink = AsyncSink(job_dir, source="dfc")
    record, metric = make_recorder(sink, inp["attempt_id"])
    ctx = DFCContext(job_dir, spec, inp, record, metric)
    result = {"outcome": "done", "failed_step": None, "error": None}
    try:
        for name, fn in STEPS:
            step = partial(fn, ctx)
            record(name, "started")
            try:
                res = step()
            except Exception as e:
                record(name, "failed", traceback=traceback.format_exc())
                result.update(outcome="failed", failed_step=name,
                              error=f"{e.__class__.__name__}: {e}")
                break
            except BaseException as e:                           # SIGINT / SystemExit
                record(name, "interrupted")
                result.update(outcome="failed", failed_step=name,
                              error=f"interrupted: {e.__class__.__name__}")
                raise
            record(name, res.status, **res.facts)
            if res.status == "failed":
                result.update(outcome="failed", failed_step=name, error=res.facts.get("error"))
                break
            if res.status == "degraded":
                result["outcome"] = "degraded"
    finally:
        sink.close()
        result.update(effective_opt_level=ctx.effective_opt_level, outputs=ctx.outputs)
        tmp = job_dir / "result.json.tmp"
        tmp.write_text(json.dumps(result, indent=2))
        os.replace(tmp, job_dir / "result.json")                 # orchestrator reads this
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
