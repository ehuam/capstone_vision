"""
Split-record family:
everything need to reproduce and check a split (split.json)
Built by pipekit.workflows.split.record.build_split_record
split.json is written last and atomically by RecordSplit; a split dir without it is incomplete.
"""
from dataclasses import asdict, dataclass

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
    