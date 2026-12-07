"""
Optimize family:
contract params, stage-to-stage data, telemetry, and the record (optimmize.json).
optimize.json is written last and atomically by RecordOptimize;
a dir without it is incomplete.
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

from .calib import CalibSet
from .files import FileFact
from .stage import Telemetry


OPTIMIZE_RECORD_SCHEMA = 3                  # 3: worker sha256, worker schema, tensorflow in record_key

@dataclass(frozen=True)
class OptimizeParams:
    model_name: str
    split_key: str
    opt_level: int
    ratio: float                         # requested auto_4bit_weights_ratio
    calibset_size: int
    calib_set: str
    probe_set: str
    mean: tuple[float, ...]
    std: tuple[float, ...]
    dfc_version: str                     # expected; resolve fails if the runtime differs
    hw_arch: str = "hailo8"
    native_fp_tol: float = 1e-4
    save_probe_outputs: bool = True
    script_extra: tuple[str, ...] = ()   # extra model-script lines (e.g. a 16-bit keypoint arm)

    @classmethod
    def from_params(cls, raw: dict[str, Any]) -> OptimizeParams:
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:                             # a typo would fall back to a default but still change they key
            raise ValueError(f"unknown optimize params: {sorted(unknown)}")
        p = cls(
            model_name=str(raw["model_name"]),
            split_key=str(raw["split_key"]),
            opt_level=int(raw["opt_level"]),
            ratio=float(raw["ratio"]),
            calibset_size=int(raw["calibset_size"]),
            calib_set=str(raw["calib_set"]),
            probe_set=str(raw["probe_set"]),
            mean=tuple(float(v) for v in raw["mean"]),
            std=tuple(float(v) for v in raw["std"]),
            dfc_version=str(raw["dfc_version"]),
            hw_arch=str(raw.get("hw_arch", "hailo8")),
            native_fp_tol=float(raw.get("native_fp_tol", 1e-4)),
            save_probe_outputs=bool(raw.get("save_probe_outputs", True)),
            script_extra=tuple(str(s) for s in raw.get("script_extra", ())),
        )
        p.validate()
        return p
    
    
    def validate(self) -> None:
        if self.hw_arch != "hailo8":
            raise ValueError(f"Unsupported hw_arch: {self.hw_arch}")
        if self.opt_level not in range(5):
            raise ValueError(f"opt_level must be 0-4, got {self.opt_level}")
        if not 0.0 <= self.ratio <= 1.0:
            raise ValueError(f"ratio must be in [0,1] got {self.ratio}")
        if len(self.mean) != 3 or len(self.std) != 3 or any(s <= 0 for s in self.std):
            raise ValueError(f"normalization needs 3 means and 3 positive stds: {self.mean} {self.std}")
        if self.calibset_size < 1:
            raise ValueError("calibset_size must be >= 1")
        
    def to_params(self) -> dict[str, Any]:
        """
        canonical params (floats as floats, tuples as lists): this dict is hashed into the contract key
        """
        d = asdict(self)
        d["mean"], d["std"], d["script_extra"] = list(self.mean), list(self.std), list(self.script_extra)
        return d

@dataclass(frozen=True)
class OptimizeInputs:
    params: OptimizeParams
    split: dict                          # split.json as read
    har: FileFact                        # splits/<model>/<split_key>/backbone.har
    calib: CalibSet
    calib_dir: Path
    probe: CalibSet
    probe_dir: Path
    script: str
    script_path: Path
    job_path: Path
    dfc_dir: Path                        # worker cwd: job.json, result.json, DFC log, outputs
    dfc_version: str
    worker_sha256: str = ""              # hailo/optimize_worker.py as run (part of the record key)
    
    
@dataclass(frozen=True)
class OptimizeRun:
    inputs: OptimizeInputs
    result: dict                         # worker result.json
    har: FileFact                        # optimized.har
    log: Path                            # hailo_sdk.client.log
    rc: int
    seconds: float
    scratch_left_bytes: int              # DFC cache left in dfc/ after exit ( 0 unless killed), then deleted

@dataclass(frozen=True)
class GatedOptimize:
    run: OptimizeRun
    facts: dict                          # parse_optimize_log output
    gates: dict[str, bool]


@dataclass(frozen=True)
class OptimizeRecord:
    schema: int
    record_key: str                      # hash of the inputs that decide the optimized HAR
    contract_key: str
    model_name: str
    opt_level: int
    ratio_requested: float
    ratio_achieved: Optional[float]
    four_bit_layers: list
    calibset_size: int
    calib_set: str
    probe_set: str
    synthetic: bool
    calib_source: str
    normalization: dict
    script: str
    inputs: dict                         # what record_key was computed from
    gates: dict
    algorithms: dict                     # {started, skipped}
    outputs: list                        # per-output native/fp/quant metrics on the probe set
    dfc_snr: dict                        # DFC's own Layer Noise Analysis SNR, where printed
    timings_s: dict
    resources: dict                      # peak_rss_gb, scratch_gb_announced, scratch_left_bytes
    tf_gpus: list
    tools: dict
    files: dict                          # name -> {sha256, bytes}
    created_on: dict                     # host facts (information, not part of record_key)
    tag: str = ""                        # experiment name from the contrat (information, not part of record_key)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> OptimizeRecord:
        """
        Inverse of to_dict (optimize.json as read). Refuses another schema, unknown keys and missing keys;
        a key with a default (tag) may be missing. Values are used as given (nested dicts stay dicts).
        """
        if not isinstance(d, dict):
            raise ValueError(f"optimize.json: expected a JSON object, got {type(d).__name__}")
        got = d.get("schema")
        if type(got) is not int or got != OPTIMIZE_RECORD_SCHEMA:       # type check: True == 1 would pass otherwise
            raise ValueError(f"optimize.json: schema {got!r}, expected {OPTIMIZE_RECORD_SCHEMA}")
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"optimize.json: unknown keys {unknown}")
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        missing = sorted(required - set(d))
        if missing:
            raise ValueError(f"optimize.json: missing keys {missing}")
        return cls(**d)


@dataclass
class OptResolveTelemetry(Telemetry):
    dfc_version: str = ""
    work_free_gb: float = 0.0
    artifact_free_gb: float = 0.0
    
    har_sha256: str = ""
    calib_set: str = ""
    probe_set: str = ""
    synthetic: Optional[bool] = None
    calib_checks: dict = field(default_factory=dict)     # role -> {set, check, passed}; synthetic: passed None
    worker_sha256: str = ""
    seconds: float = 0.0


@dataclass
class OptRunTelemetry(Telemetry):
    rc: Optional[int] = None
    seconds: float = 0.0
    timeout_s: Optional[float] = None
    optimize_seconds: Optional[float] = None
    peak_rss_gb: Optional[float] = None
    tf_gpus: list = field(default_factory=list)
    tmp_bytes_left: int = 0              # > 0 means DFC wrote scratch to TMPDIR
    scratch_left_bytes: int = 0          # > 0 means a killed worker left a DFC cache behind
    error: Optional[str] = None


@dataclass
class OptGateTelemetry(Telemetry):
    gates: dict = field(default_factory=dict)
    level_detail: str = ""
    started: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    ratio_achieved: Optional[float] = None
    four_bit_layers: list = field(default_factory=list)
    max_native_vs_fp_rel: Optional[float] = None


@dataclass
class OptRecordTelemetry(Telemetry):
    record_key: str = ""
    record_path: str = ""    