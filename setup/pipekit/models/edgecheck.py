"""
Edgecheck family: what this edge host is and which telemetry it has (D6, D10, D11); edgecheck.json is the
marker, written last. One contract per platform (the target's name and its edge spec).
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional

from .stage import Telemetry

EDGECHECK_SCHEMA = 1


@dataclass(frozen=True)
class EdgecheckParams:
    platform: str                       # target name
    edge: Dict[str, Any]                # the target's edge block: hard, soft, observers, platform
    power_probe_s: float = 2.0          # 0: skip the HailoRT power and temperature probe

    @classmethod
    def from_params(cls, raw: Dict[str, Any]) -> EdgecheckParams:
        if unknown := set(raw) - {f.name for f in fields(cls)}:
            raise ValueError(f"unknown edgecheck params: {sorted(unknown)}")
        return cls(platform=str(raw["platform"]), edge=dict(raw.get("edge") or {}),
                   power_probe_s=float(raw.get("power_probe_s", 2.0)))

    def to_params(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EdgecheckFacts:
    params: EdgecheckParams
    identity: Dict[str, Any]
    sensors: Dict[str, Any]
    power_probe: Dict[str, Any]         # {avg_w, ..., temperature} or {error}; proves the power API and enums


@dataclass(frozen=True)
class EdgecheckRecord:
    schema: int
    record_key: str
    contract_key: str
    platform: str
    verdict: str                        # pass | warn | fail
    checks: List[Dict[str, Any]]
    identity: Dict[str, Any]
    sensors: Dict[str, Any]
    power_probe: Dict[str, Any]
    telemetry_levels: List[str]         # what bench can record here: T0 T1 T2 (+ host / poe observers)
    created_on: Dict[str, Any]
    observers: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> EdgecheckRecord:
        if not isinstance(d, dict):
            raise ValueError(f"edgecheck.json: expected a JSON object, got {type(d).__name__}")
        got = d.get("schema")
        if type(got) is not int or got != EDGECHECK_SCHEMA:
            raise ValueError(f"edgecheck.json: schema {got!r}, expected {EDGECHECK_SCHEMA}")
        if unknown := sorted(set(d) - {f.name for f in fields(cls)}):
            raise ValueError(f"edgecheck.json: unknown keys {unknown}")
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        if missing := sorted(required - set(d)):
            raise ValueError(f"edgecheck.json: missing keys {missing}")
        return cls(**d)


@dataclass
class EdgecheckProbeTelemetry(Telemetry):
    hostname: str = ""
    module_serial: Optional[str] = None
    power_probe_ok: Optional[bool] = None
    seconds: float = 0.0


@dataclass
class EdgecheckRecordTelemetry(Telemetry):
    verdict: str = ""
    failed: int = 0
    warned: int = 0
    record_key: str = ""
    record_path: str = ""
