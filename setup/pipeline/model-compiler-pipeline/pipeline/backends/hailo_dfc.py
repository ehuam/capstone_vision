"""Hailo DFC backend (orchestrator side). FETCH runs here; everything that imports
hailo_sdk_client runs in a separate process inside ~/envs/hailo-dfc (pipeline/dfc_worker.py),
one process per job: fresh TensorFlow each time, CUDA hidden before import, and a crash
in DFC fails one attempt instead of killing the worker loop."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from functools import partial
from pathlib import Path

import pipeline
from pipeline.backends.base import Step, StepResult
from pipeline.profile import HostProfile
from pipeline.recorder import sha256_file

SRC_ROOT = Path(pipeline.__file__).resolve().parent.parent      # so the worker can import pipeline.*


def fetch(job_dir: Path, *, spec: dict, profile: HostProfile, metric) -> StepResult:
    cached = profile.model_cache / f'{spec["model_name"]}.onnx'
    if not cached.exists():
        if not profile.allow_download:
            return StepResult("failed", {"error": f"not in cache and ALLOW_DOWNLOAD=0: {cached}"})
        cached.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(spec["source_url"], cached)
    actual = sha256_file(cached)
    dst = job_dir / "input.onnx"
    shutil.copy2(cached, dst)
    expected = spec["expected_sha256"]
    facts = {"onnx_sha256": actual, "expected_sha256": expected}
    metric("onnx_bytes", dst.stat().st_size, "B", "fetch")
    if expected.startswith("REPLACE"):
        return StepResult("degraded", {**facts, "warning": "model hash not pinned"}, [dst])
    if actual != expected:
        return StepResult("failed", {**facts, "error": "sha256 mismatch"})
    return StepResult("ok", facts, [dst])


def run_worker(job_dir: Path, *, spec: dict, profile: HostProfile, attempt_id: str) -> StepResult:
    calib = profile.artifact_root / spec["calib_rel_path"]
    if not calib.exists():
        return StepResult("failed", {"error": f"calibration set missing: {calib}"})
    noise = spec.get("analyze_noise") or {}
    noise_path = profile.artifact_root / noise["data_rel_path"] if noise else None
    if noise_path is not None and not noise_path.exists():
        return StepResult("failed", {"error": f"noise-analysis data missing: {noise_path}"})

    (job_dir / "worker_input.json").write_text(json.dumps({
        "attempt_id": attempt_id,
        "calib_path": str(calib),
        "noise_data_path": str(noise_path) if noise_path else None,
        "expected_dfc_version": profile.expected_dfc_version,
    }, indent=2))

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": profile.dfc_cuda_visible,      # must be set before TF import
        "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC_ROOT), env.get("PYTHONPATH")])),
        "PATH": f"{profile.dfc_bin}{os.pathsep}{env.get('PATH', '')}",
        "VIRTUAL_ENV": str(profile.dfc_bin.parent),
    })
    cmd = [str(profile.dfc_bin / "python"), "-m", "pipeline.dfc_worker", str(job_dir)]
    log = job_dir / "worker.log"
    t0 = time.monotonic()
    with log.open("w") as fh:
        try:
            rc = subprocess.run(cmd, cwd=job_dir, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                timeout=profile.worker_timeout_s).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    secs = round(time.monotonic() - t0, 2)

    result_path = job_dir / "result.json"
    if not result_path.exists():                               # crashed before writing a result
        tail = log.read_text(errors="replace").splitlines()[-20:]
        return StepResult("failed", {"rc": rc, "seconds": secs,
                                     "error": f"worker exited without result (rc={rc})",
                                     "log_tail": tail}, [log])
    res = json.loads(result_path.read_text())
    outputs = [log, result_path, job_dir / "worker_input.json"] + [job_dir / p for p in res["outputs"]]
    status = {"done": "ok"}.get(res["outcome"], res["outcome"])     # done->ok, degraded, failed
    facts = {"rc": rc, "seconds": secs, "worker_failed_step": res["failed_step"],
             "error": res["error"], "effective_opt_level": res["effective_opt_level"]}
    return StepResult(status, facts, outputs)


def preflight(profile: HostProfile) -> list[str]:
    py = profile.dfc_bin / "python"
    return [] if py.exists() else [f"DFC python not found: {py}"]


def build_steps(spec: dict, profile: HostProfile, metric, attempt_id: str) -> list[tuple[str, Step]]:
    return [("FETCH", partial(fetch, spec=spec, profile=profile, metric=metric)),
            ("DFC", partial(run_worker, spec=spec, profile=profile, attempt_id=attempt_id))]


def toolchain(profile: HostProfile) -> dict:
    """Runs in the background during FETCH. Cheap: no hailo_sdk_client import here."""
    import hashlib
    py = str(profile.dfc_bin / "python")
    def out(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
        except Exception as e:
            return f"unavailable: {e.__class__.__name__}"
    freeze = out([py, "-m", "pip", "freeze"])
    return {"dfc_python": out([py, "-c", "import sys;print(sys.version.split()[0])"]),
            "dfc_packages": [l for l in freeze.splitlines() if l.lower().startswith("hailo")],
            "dfc_env_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
            "cuda_visible_devices": profile.dfc_cuda_visible}
