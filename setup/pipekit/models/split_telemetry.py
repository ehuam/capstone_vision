"""
Split telemetry family:
what each split stage records (written to telemetry/NN_<stage>.json).
"""
from dataclasses import dataclass, field

from .stage import Telemetry

@dataclass
class PrepareTelemetry(Telemetry):
    source_sha256: str = ""
    prepared_sha256: str = ""
    seconds: float = 0.0
    renamed_nodes: int = 0
    
    
@dataclass
class SearchTelemetry(Telemetry):
    iterations: int = 0
    end_nodes: tuple[str, ...] = tuple()
    host_nodes: int = 0
    chip_nodes: int = 0
    seconds: float = 0.0
    
@dataclass
class ExtractTelemetry(Telemetry):
    backbone_nodes: int = 0
    tail_nodes: int = 0
    
@dataclass
class VerifyTelemetry(Telemetry):
    max_abs_diff: dict[str, float] = field(default_factory=dict)
    passed: bool = False
    
@dataclass
class RecordTelemetry(Telemetry):
    record_path: str= ""