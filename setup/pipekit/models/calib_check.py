"""
Calib-check family: one FP32 check of one calibration or probe set with one model.

    ARTIFACT_ROOT/calib_checks/<set_key>/<onnx_sha16>.json     (written last, atomically)

The file is named by the first 16 hex of the source ONNX's sha256, the value a split records as
source_sha256, so optimize_resolve can find the check for its own model without knowing names.
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any, Dict, Optional

CHECK_SCHEMA = 1
CHECK_DIR = "calib_checks"


@dataclass(frozen=True)
class CheckRules:
    """
    pass rules (agreed 2026-12-01). An optimize YAML sets them under a top-level calib_check:,
    and a model entry may override any of them under its own calib_check:.
    Colour order is not a threshold: the model declares it (colour:), the set records it.
    """
    min_one_person_frac: float = 0.96     # yolov8_pose: frames with exactly one person (31 of 32)
    person_conf: float = 0.5              # yolov8_pose: person score threshold
    min_body_score: float = 0.5           # simcc: mean body (COCO-17) score, channels as stored
    min_order_margin: float = 0.05        # simcc: stored order beats swapped by at least this
    min_body_score: Optional[float] = 0.5 # simcc: mean body (COCO-17) score; None = no rule (raw-logit
                                               # scores, e.g. RTMW: the person detector vouches for the crops)
    
    feet_ratio_warn: float = 0.8          # simcc: feet / body below this -> warning only

    @classmethod
    def from_dict(cls, raw: Any) -> CheckRules:
        raw = raw or {}
        if unknown := set(raw) - {f.name for f in fields(cls)}:
            raise ValueError(f"unknown keys in calib_check: {sorted(unknown)}")
        return cls(**{k: (None if v is None else float(v)) for k, v in raw.items()})

@dataclass(frozen=True)
class CheckRecord:
    schema: int
    set_key: str
    role: str                             # calibration | probe
    frames_sha256: str                    # of the set checked (optimize_resolve compares)
    frames: int
    model_name: str
    onnx_sha256: str
    adapter: str
    layout: str
    normalization: Dict[str, Any]
    rules: Dict[str, Any]
    results: Dict[str, Any]               # measured values
    checks: Dict[str, bool]               # rule -> passed
    warnings: list
    passed: bool
    env: Dict[str, Any]
    created_on: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> CheckRecord:
        if raw.get("schema") != CHECK_SCHEMA:
            raise ValueError(f"calib check schema {raw.get('schema')} != {CHECK_SCHEMA}")
        names = {f.name for f in fields(cls)}
        missing = [f.name for f in fields(cls) if f.default is MISSING and f.name not in raw]
        if missing or set(raw) - names:
            raise ValueError(f"calib check record: missing {missing}, unknown {sorted(set(raw) - names)}")
        return cls(**raw)