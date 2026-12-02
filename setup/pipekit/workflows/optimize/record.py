"""
Builds an OptimizeRecord (pipekit.models.optimize) from a gated optimize run.
"""
import os
from dataclasses import asdict

from pipekit.core.hashing import sha256_json
from pipekit.models.files import FileFact
from pipekit.models.optimize import OPTIMIZE_RECORD_SCHEMA, GatedOptimize, OptimizeRecord
from pipekit.models.stage import StageContext


def build_optimize_record(ctx: StageContext, g: GatedOptimize, files: dict[str, FileFact]) -> OptimizeRecord:
    run, inp = g.run, g.run.inputs
    p = inp.params
    worker_schema = run.result.get("schema")
    tensorflow = run.result.get("tools", {}).get("tensorflow")
    if not inp.worker_sha256 or worker_schema is None or not tensorflow:
        raise ValueError(f"record key incomplete: worker_sha256={inp.worker_sha256!r}, "
                         f"worker schema={worker_schema!r}, tensorflow={tensorflow!r}")
    inputs = {
        "split_key": p.split_key,
        "har_sha256": inp.har.sha256,
        "script_sha256": files["model_script.alls"].sha256,   # level, ratio, calibset_size, normalization
        "calib_frames_sha256": inp.calib.frames_sha256,
        "probe_frames_sha256": inp.probe.frames_sha256,
        "hw_arch": p.hw_arch,
        "dfc": inp.dfc_version,
        "worker_sha256": inp.worker_sha256,                   # numerics of the worker (e.g. TF32 off)
        "worker_schema": worker_schema,
        "tensorflow": tensorflow,                             # QFT / AdaRound run in TensorFlow
    }
    profile = ctx.profile
    return OptimizeRecord(
        schema=OPTIMIZE_RECORD_SCHEMA,
        record_key=sha256_json(inputs)[:16],
        contract_key=ctx.contract.key,
        tag=ctx.contract.tag,
        model_name=p.model_name,
        opt_level=p.opt_level,
        ratio_requested=p.ratio,
        ratio_achieved=g.facts["ratio_achieved"],
        four_bit_layers=g.facts["four_bit_layers"],
        calibset_size=p.calibset_size,
        calib_set=p.calib_set,
        probe_set=p.probe_set,
        synthetic=inp.calib.synthetic,
        calib_source=inp.calib.source,
        normalization={"mean": list(p.mean), "std": list(p.std)},
        script=inp.script,
        inputs=inputs,
        gates=g.gates,
        algorithms={"started": g.facts["started"], "skipped": g.facts["skipped"]},
        outputs=run.result["outputs"],
        dfc_snr=g.facts["dfc_snr"],
        timings_s=run.result["timings_s"],
        resources={
            "peak_rss_gb": run.result.get("peak_rss_gb"),
            "scratch_gb_announced": g.facts["scratch_gb_announced"],
            "scratch_left_bytes": run.scratch_left_bytes,
        },
        tf_gpus=run.result.get("tf_gpus", []),
        tools=run.result.get("tools", {}),
        files={n: {"sha256": f.sha256, "bytes": f.bytes} for n, f in files.items()},
        created_on={
            "host": asdict(ctx.host),
            "gpus": [asdict(x) for x in profile.gpus] if profile else [],
            "bundle_id": os.environ.get("PIPEKIT_BUNDLE_ID"),       # set by task-run; None for local runs
        },
    )