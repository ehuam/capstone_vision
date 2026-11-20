"""
Split-search family:
the rule, candidate cuts and the logged search steps.

Host ops are specific to Hailo-8 architecture. 
"""
from dataclasses import dataclass, field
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

@dataclass(frozen=True)
class SplitRule:
    """
    How the search starts and what counts as a bad boundary.
    Stored in the record. Partitioning policy
    """
    target_arch: str = "hailo8"
    host_only_ops: tuple[str,...] = field(
        default_factory=lambda: tuple(sorted(HAILO8_DEFAULT_HOST_ONLY_OPS))
    )
    extra_host_ops: tuple[str, ...] = tuple()
    extra_end_nodes: tuple[str, ...] = tuple()
    max_iterations: int = 32
    
    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> SplitRule:
        raw = dict(raw or {})
        ops = raw.get("host_only_ops", HAILO8_DEFAULT_HOST_ONLY_OPS)
        return cls(
            host_only_ops=tuple(sorted(set(ops))),
            extra_host_ops=tuple(raw.get("extra_host_ops", ())),
            extra_end_nodes=tuple(raw.get("extra_end_nodes", ())),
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
    
@dataclass(frozen=True)
class SearchStep:
    """
    one iteration of the boundary search / dfc oracle loop
    """
    iteration: int
    end_nodes: tuple[str, ...]
    rejected_node: str | None = None
    
    
@dataclass(frozen=True)
class SearchResult:
    """
    Final cut and full step trace produced by search_cut.    
    """
    cut: Cut
    steps: tuple[SearchStep, ...]
    
    
    
