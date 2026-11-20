"""
Stage to stage data contracts for the split workflow.
"""
from __future__ import annotations
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from pipekit.models.split_search import SearchResult, SplitRule

@dataclass(frozen=True)
class FileFact:
    path: Path
    sha256: str
    bytes: int
    
@dataclass(frozen=True)
class SplitParams:
    model_name: str
    source_file: str
    expected_sha256: str
    hw_arch: str = "hailo8"         # hard-coded for now, but could be extended to other archs in the future
    fixed_dims: dict[str, int] = field(default_factory=dict)
    simplify: bool = True
    rule: SplitRule = field(default_factory=SplitRule)
    equivalence_seed: int = 0
    equivalence_tolerance: float = 1e-5
    
    @classmethod
    def from_params(cls, raw: dict[str, Any]) -> SplitParams:
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown: # a typo would silently fail back to default but still change contract key
            raise ValueError(f"unknown split params: {sorted(unknown)}")
        hw_arch = raw.get("hw_arch", "hailo8")
        if hw_arch != "hailo8":
            raise ValueError(f"Unsupported hw_arch: {hw_arch}") # for now, only hailo8 is supported
        return cls(
            model_name=raw["model_name"],
            source_file=raw["source_file"],
            expected_sha256=raw["expected_sha256"],
            hw_arch=hw_arch,
            fixed_dims=dict(raw.get("fixed_dims", {})),
            simplify=bool(raw.get("simplify", True)),
            rule=SplitRule.from_dict(raw.get("rule")),
            equivalence_seed=int(raw.get("equivalence_seed", 0)),
            equivalence_tolerance=float(raw.get("equivalence_tolerance", 1e-5)),
        )
    
@dataclass(frozen=True)
class PreparedModel:
    params: SplitParams
    source: FileFact
    prepared: FileFact

@dataclass(frozen=True)    
class SplitDecision:
    model: PreparedModel
    search: SearchResult
    har: FileFact
    parse_command: tuple[str, ...]
    
@dataclass(frozen=True)
class ExtractedSplit:
    decision: SplitDecision
    backbone: FileFact
    tail: FileFact
    backbone_nodes: int
    tail_nodes: int
    
    
@dataclass(frozen=True)
class VerifiedSplit:
    extracted: ExtractedSplit
    max_abs_diff: dict[str, float]
    cut_shapes: dict[str, list[int]]