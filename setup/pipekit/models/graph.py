from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from typing import Optional

@dataclass(frozen=True)
class GraphNode:
    name: str
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    
@dataclass(frozen=True)
class GraphView:
    nodes: tuple[GraphNode, ...]        # topological order; same as in model
    graph_inputs: tuple[str, ...]            
    graph_outputs: tuple[str, ...]
    initializers: frozenset[str]
    
    @cached_property
    def by_name(self) -> dict[str, GraphNode]:
        return {n.name: n for n in self.nodes}
    
    @cached_property
    def producer(self) -> dict[str, GraphNode]:
        return {t: n for n in self.nodes for t in n.outputs}
    
    @cached_property
    def consumers(self) -> dict[str, list[GraphNode]]:
        out: dict[str, list[GraphNode]] = defaultdict(list)
        for n in self.nodes:
            for t in n.inputs:
                out[t].append(n)
        return dict(out)
    
    def op_count(self, names: Optional[frozenset[str]] = None) -> dict[str, int]:
        counts: dict[str, int] = dict()
        for n in self.nodes:
            if names is None or n.name in names:
                counts[n.op_type] = counts.get(n.op_type, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1])) # sort by desc keeping order; python sort is stable
    
    