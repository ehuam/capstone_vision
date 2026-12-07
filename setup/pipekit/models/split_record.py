"""
Split-record family:
everything need to reproduce and check a split (split.json)
Built by pipekit.workflows.split.record.build_split_record
split.json is written last and atomically by RecordSplit; a split dir without it is incomplete.
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields

SPLIT_RECORD_SCHEMA = 3 # 3: onnx / onnxsim / onnxruntime versions in record_key                     

@dataclass(frozen=True)
class SplitRecord:
    schema: int
    record_key: str                     # hash of the inputs that decided the split
    model_name: str
    contract_key: str
    
    source_sha256: str
    fixed_dims: dict
    simplify: bool
    hw_arch: str
    net_name: str                       # DFC network name = layer-name prefix
    
    rule: dict
    equivalence_seed: int
    tools: dict
    
    steps: list
    end_nodes: list
    cut_tensors: list                   # [{tensor, producer, producer_op, shape}]
    host_ops: dict                      # op_type -> count on the host side
    
    prepared_sha256: str
    backbone: dict                      # {sha256, bytes, nodes}
    tail: dict
    har: dict
    parse_command: list
    max_abs_diff: dict
    created_on: dict                    # host facts (information, not part of record_key)
    
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> SplitRecord:
        """
        Inverse of to_dict (split.json as read). Refuses another schema, unknown keys and missing keys
        (no field has a default, so every key is required). Values are used as given (nested dicts stay dicts).
        """
        if not isinstance(d, dict):
            raise ValueError(f"split.json: expected a JSON object, got {type(d).__name__}")
        got = d.get("schema")
        if type(got) is not int or got != SPLIT_RECORD_SCHEMA:       # type check: True == 1 would pass otherwise
            raise ValueError(f"split.json: schema {got!r}, expected {SPLIT_RECORD_SCHEMA}")
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"split.json: unknown keys {unknown}")
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        missing = sorted(required - set(d))
        if missing:
            raise ValueError(f"split.json: missing keys {missing}")
        return cls(**d)
    