"""
Calib-check records on disk, and the gate optimize_resolve applies before a real optimize run.
Stdlib only: imported by the optimize stages, which run in the DFC environment.
"""
import json
import os
from pathlib import Path
from typing import Dict

from pipekit.models.calib import CalibSet
from pipekit.models.calib_check import CHECK_DIR, CheckRecord


def check_path(root: Path, set_key: str, onnx_sha256: str) -> Path:
    return root / CHECK_DIR / set_key / f"{onnx_sha256[:16]}.json"


def write_check(root: Path, rec: CheckRecord) -> Path:
    """
    replaces an earlier check of the same set with the same model (a re-run measures again)
    """
    p = check_path(root, rec.set_key, rec.onnx_sha256)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec.to_dict(), indent=2))
    os.replace(tmp, p)
    return p


def load_check(root: Path, set_key: str, onnx_sha256: str) -> CheckRecord:
    p = check_path(root, set_key, onnx_sha256)
    if not p.exists():
        raise FileNotFoundError(str(p))
    return CheckRecord.from_dict(json.loads(p.read_text()))


def require_checks(root: Path, model_name: str, onnx_sha256: str,
                   sets: Dict[str, CalibSet]) -> Dict[str, Dict[str, object]]:
    """
    the optimize gate: every real set needs a passing check for this model's source ONNX, made on
    the same frames. Synthetic sets are exempt (mechanics only). Raises with the command to run.
    Returns role -> {set, check, passed} for telemetry.
    """
    out: Dict[str, Dict[str, object]] = {}
    for role, cs in sets.items():
        if cs.synthetic:
            out[role] = {"set": cs.set_key, "check": None, "passed": None}
            continue
        p = check_path(root, cs.set_key, onnx_sha256)
        hint = (f"run: python -m pipekit calib-check --env <env> --config <optimize yaml> "
                f"--model {model_name}")
        if not p.exists():
            raise ValueError(f"{role} set {cs.set_key} has no calib-check for {model_name} "
                             f"(onnx {onnx_sha256[:16]}); {hint}")
        rec = CheckRecord.from_dict(json.loads(p.read_text()))
        if rec.frames_sha256 != cs.frames_sha256:
            raise ValueError(f"{p}: checked frames {rec.frames_sha256[:12]} != set {cs.frames_sha256[:12]}; {hint}")
        if rec.role != role:
            raise ValueError(f"{p}: check was made as {rec.role}, set is used as {role}")
        if not rec.passed:
            failed = [k for k, ok in rec.checks.items() if not ok]
            raise ValueError(f"{role} set {cs.set_key} failed calib-check for {model_name}: {failed} "
                             f"({p})")
        out[role] = {"set": cs.set_key, "check": str(p), "passed": True}
    return out
