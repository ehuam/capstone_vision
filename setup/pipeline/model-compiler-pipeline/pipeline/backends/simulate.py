"""Fake backend for testing the engine without DFC. model_name containing
'fail' fails at PARSE; 'slow' sleeps; opt_level >= 3 reports a CPU downgrade."""
from __future__ import annotations

import time
from functools import partial
from pathlib import Path

from pipeline.backends.base import Step, StepResult
from pipeline.profile import HostProfile


def _step(job_dir: Path, *, name: str, spec: dict, metric) -> StepResult:
    if "slow" in spec["model_name"]:
        time.sleep(0.5)
    if name == "PARSE" and "fail" in spec["model_name"]:
        return StepResult("failed", {"error": "simulated unsupported op"})
    out = job_dir / f"{name.lower()}.out"
    out.write_text(f"{name} {spec['job_id']}\n")
    metric(f"{name.lower()}_seconds", 0.01, "s", "simulate")
    if name == "OPTIMIZE" and spec["opt_level"] >= 3:
        return StepResult("degraded", {"requested_opt_level": spec["opt_level"],
                                       "effective_opt_level": 0, "downgraded": True}, [out])
    return StepResult("ok", {}, [out])


def preflight(profile: HostProfile) -> list[str]:
    return []


def build_steps(spec: dict, profile: HostProfile, metric, attempt_id: str) -> list[tuple[str, Step]]:
    return [(n, partial(_step, name=n, spec=spec, metric=metric))
            for n in ("FETCH", "PARSE", "OPTIMIZE", "COMPILE", "VERIFY")]


def toolchain(profile: HostProfile) -> dict:
    return {"backend": "simulate"}
