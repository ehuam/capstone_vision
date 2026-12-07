""""
Compile Family:
contract params, stage-to-stage data, telemetry, and the record (compile.json).
compile.json is written last and atomically by RecordCompile;
a dir without it is incomplete.
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

from .files import FileFact
from .stage import Telemetry

COMPILE_RECORD_SCHEMA = 1


@dataclass(frozen=True)
class CompileParams:
    model_name: str
    optimize_key: str                   # optimized/<model>/<optimize_key>/
    dfc_version: str                    # expected; resolve fails if the runtime differs
    hw_arch: str = "hailo8"
    compiler_extra: tuple[str, ...] = tuple()   # extra 'hailo compiler' args; empty = default settings (sweep rule)
    compiler_script: tuple[str, ...] = tuple()  # model-script lines for compile only (e.g. performance_param);
                                                # written to dfc/compile_script.alls, passed as --model-script
    
    
    
    @classmethod
    def from_params(cls, raw: dict[str, Any]) -> CompileParams:
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown compile params: {sorted(unknown)}")
        p = cls(
            model_name=str(raw["model_name"]),
            optimize_key=str(raw["optimize_key"]),
            dfc_version=str(raw["dfc_version"]),
            hw_arch=str(raw.get("hw_arch", "hailo8")),
            compiler_extra=tuple(str(s) for s in raw.get("compiler_extra", ())),
            compiler_script=tuple(str(s) for s in raw.get("compiler_script", ()))
        )
        if p.hw_arch != "hailo8":
            raise ValueError(f"unsupported hw_arch {p.hw_arch}")
        if p.compiler_script and "--model-script" in p.compiler_extra:
            raise ValueError("compiler_script and a --model-script in compiler_extra: give one model script")
        return p
    
    
    def to_params(self) -> dict[str, Any]:
        """
        canonical params (tuples as list): this dict is hashed into the contract key
        """
        d = asdict(self)
        d["compiler_extra"] = list(d["compiler_extra"])
        if self.compiler_script:
            d["compiler_script"] = list(self.compiler_script)
        else:
            del d["compiler_script"]        # absent when empty: default compiles keep their contract keys        
        return d
    
@dataclass(frozen=True)
class CompileInputs:
    params: CompileParams
    optimize: dict                          # optimize.json as read
    har: FileFact                           # optimized/<model>/<optimize_key>/optimized.har
    split: dict                             # split.json of the optimize record's split
    tail: FileFact                          # splits/<model>/<split_key>/tail.onnx (host side of the HEF)
    dfc_dir: Path
    dfc_version: str
    
    
@dataclass(frozen=True)
class CompileRun:
    inputs: CompileInputs
    hef: FileFact
    compiled_har: Optional[FileFact]
    log: Path                           # compile.log (CLI stdout + stderr)
    command: tuple[str, ...]
    rc: int
    seconds: float
    cpu: dict                           # user_s, sys_s, peak_rss_gb_children
    scratch_left_bytes: int
    

@dataclass(frozen=True)
class ParsedCompile:
    run: CompileRun
    facts: dict                         # parse_compile log output
    
    
@dataclass(frozen=True)
class CompileRecord:
    schema: int
    record_key: str
    contract_key: str
    model_name: str
    optimize_key: str
    opt_level: int
    ratio_requested: float
    ratio_achieved: Optional[float]
    synthetic: bool
    hw_arch: str
    compiler_command: list
    contexts: Optional[int]
    single_context_failed: bool
    facts: dict                         # parsed + raw lines (utilization, bandwith, partiioner)
    tail: dict                          # {path (ARTIFACT_ROOT-relative), sha256}: the host side of this HEF
    inputs: dict                        # what record_key was computed from
    timings_s: dict
    resources: dict
    tools: dict
    files: dict                         # name -> {sha256, bytes}
    created_on: dict                    # host facts (information, not part of record_key)
    tag: str = ""                       # experiment name from the contract (information, not part of record_key)
    
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> CompileRecord:
        """
        Inverse of to_dict (compile.json as read). Refuses another schema, unknown keys and missing keys;
        a key with a default (tag) may be missing. Values are used as given (nested dicts stay dicts).
        """
        if not isinstance(d, dict):
            raise ValueError(f"compile.json: expected a JSON object, got {type(d).__name__}")
        got = d.get("schema")
        if type(got) is not int or got != COMPILE_RECORD_SCHEMA:       # type check: True == 1 would pass otherwise
            raise ValueError(f"compile.json: schema {got!r}, expected {COMPILE_RECORD_SCHEMA}")
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"compile.json: unknown keys {unknown}")
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        missing = sorted(required - set(d))
        if missing:
            raise ValueError(f"compile.json: missing keys {missing}")
        return cls(**d)
    
    
@dataclass
class CmpResolveTelemetry(Telemetry):
    dfc_version: str = ""
    har_sha256: str = ""
    synthetic: Optional[bool] = None
    work_free_gb: float = 0.0
    seconds: float = 0.0
    

@dataclass
class CmpRunTelemetry(Telemetry):
    rc: Optional[int] = None
    seconds: float = 0.0
    timeout_s: Optional[float] = None
    user_s: float = 0.0
    sys_s: float = 0.0
    peak_rss_gb_children: Optional[float] = None
    hef_bytes: int = 0
    scratch_left_bytes: int = 0
    
    
@dataclass
class CmpParseTelemetry(Telemetry):
    contexts: Optional[int] = None
    single_context_failed: Optional[int] = None
    partition_iterations: Optional[int] = None
    utilization_lines: int = 0 
    
    
@dataclass
class CmpRecordTelemetry(Telemetry):
    record_key: str = ""
    record_path: str = ""
    
    
    
    
    
