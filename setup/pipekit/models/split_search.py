"""
Split-search family:
the rule, candidate cuts and the logged search steps.

Host ops are specific to Hailo-8 architecture. 
"""
from __future__ import annotations
from dataclasses import dataclass, field, fields
from typing import Any

HAILO8_DEFAULT_HOST_ONLY_OPS: frozenset[str] = frozenset({
    "NonMaxSuppression",
    "TopK",
    "NonZero",
    "Unique",
    "Loop",
    "If",
    "Scan",
    "Einsum",
    "ScatterND",
    "ScatterElements",
    "GatherND",
})

## alias for changing default host only ops
DEFAULT_HOST_ONLY_OPS = HAILO8_DEFAULT_HOST_ONLY_OPS

@dataclass(frozen=True)
class SplitRule:
    """
    How the search starts and what counts as a bad boundary.
    Stored in the record. Partitioning policy
    """
    host_only_ops: tuple[str,...] = field(
        default_factory=lambda: tuple(sorted(HAILO8_DEFAULT_HOST_ONLY_OPS))
    )
    seed_nodes: tuple[str, ...] = tuple()
    max_iterations: int = 32
    
    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> SplitRule:
        raw = dict(raw or {})
        unknown = set(raw) - ({f.name for f in fields(cls)} | {"extra_host_ops"})
        if unknown:
            raise ValueError(f"unknown split rule keys: {sorted(unknown)}")
        # 'host_only_ops' replaces the Hailo-8 default list; 'extra_host_ops' adds to it
        base_ops = raw.get("host_only_ops", HAILO8_DEFAULT_HOST_ONLY_OPS)
        extra_ops = raw.get("extra_host_ops", ())
        return cls(
            host_only_ops=tuple(sorted(set(base_ops) | set(extra_ops))),
            seed_nodes=tuple(raw.get("seed_nodes", ())),
            max_iterations=int(raw.get("max_iterations", 32))
        )
    
@dataclass(frozen=True)
class CutTensor:
    """
    A tensor crossing the Hailo-8 backbone -> host cpu tail boundary
    """
    tensor: str
    producer_node: str
    producer_op: str
    
    
@dataclass(frozen=True)
class Cut:
    """
    Partition boundary returned by search_cut.
    """
    end_nodes: tuple[str,...]
    tensors: tuple[CutTensor,...]
    host_nodes: tuple[str,...]
    
    def violations(self, host_only_ops: tuple[str, ...] | frozenset[str]) -> tuple[CutTensor, ...]:
        forbidden = set(host_only_ops)
        return tuple(
            t for t in self.tensors if t.producer_op in forbidden
        )
    
@dataclass(frozen=True)
class SearchStep:
    """
    one iteration of the boundary search / dfc oracle loop
    """
    iteration: int
    seeds: tuple[str, ...]
    cut_tensors: tuple[CutTensor, ...]
    host_node_count: int
    verdict: str                                # accepted | boundary_violation | rejected_by_oracle
    added_seeds: tuple[str, ...] = tuple()
    note: str = ""
    
    
@dataclass(frozen=True)
class SearchResult:
    """
    Final cut and full step trace produced by search_cut.    
    """
    cut: Cut
    steps: tuple[SearchStep, ...]
    
    
    
