"""
Find where to cut a graph into chip side (backbone) and host side (tail).

Optimal = the smallest host side that:
1. contains every seed node and everything down stream of it,
2. has no host-only op as a boundary producer (that means a branch was missed).
3. is accepted by the chip compiler's parser (the oracle) [ currently only hailo8 supported].

The search is a fixed-point loop: every iteration is recorded so it can be replayed.
"""

from typing import Callable, Optional

from pipekit.models.graph import GraphView
from pipekit.models.split_search import Cut, CutTensor, SearchResult, SearchStep, SplitRule

class SplitSearchError(RuntimeError):
    pass

# Oracle: Given a candidate cut and teh iteration number, return None if the chip side
# accepted, else the name of the node the compiler rejected (it becomes a new seed).
# Raise SplitSearchError if the failure names no node.
Oracle = Callable[[Cut, int], Optional[str]]

def compute_cut(graph: GraphView, seeds: tuple[str, ...]) -> Cut:
    """
    Forward closure from the seeds; any tensor entering that set from outside is a cut tensor.
    A cut tensor is a tensor that crosses the boundary between the chip side and the host side.
    """
    host: set[str] = set()
    stack = [graph.by_name[s] for s in seeds]
    while stack:
        node= stack.pop()
        if node.name in host:
            continue
        host.add(node.name)
        for t in node.outputs:
            stack.extend(graph.consumers.get(t, []))
            
    tensors: dict[str, CutTensor] = dict()
    for node in graph.nodes:                        # graph order -> stable output
        if node.name not in host:
            continue
        for t in node.inputs:
            p = graph.producer.get(t)
            if not t or t in graph.initializers or p is None:
                continue
            if p.name not in host and p.op_type != "Constant":
                tensors.setdefault(t, CutTensor(t, p.name, p.op_type))
    cut_tensors = tuple(tensors.values())
    return Cut(
        end_nodes=tuple(dict.fromkeys(t.producer_node for t in cut_tensors)),
        tensors = cut_tensors,
        host_nodes = tuple(n.name for n in graph.nodes if n.name in host), # graph order -> stable output
        )

def initial_seeds(graph: GraphView, rule: SplitRule) -> tuple[str, ...]:
    by_op = [n.name for n in graph.nodes if n.op_type in rule.host_only_ops]
    missing = [s for s in rule.seed_nodes if s not in graph.by_name]
    if missing:
        raise SplitSearchError(f"seed nodes not in graph: {missing}")
    seeds = tuple(dict.fromkeys([*by_op, *rule.seed_nodes]))
    if not seeds:
        raise SplitSearchError("no seeds: rule matched no nodes")
    return seeds

def search_cut(graph: GraphView, rule: SplitRule, oracle: Optional[Oracle] = None) -> SearchResult:
    seeds = initial_seeds(graph, rule)
    steps: list[SearchStep] = []
    for i in range(1, rule.max_iterations + 1):
        cut = compute_cut(graph, seeds)
        bad = cut.violations(rule.host_only_ops)
        if bad:                                         # a missed branch: pull it to the host
            added = tuple(dict.fromkeys(t.producer_node for t in bad))
            steps.append(SearchStep(
                                    i,
                                    seeds,
                                    cut.tensors,
                                    len(cut.host_nodes),
                                    "boundary_violation",
                                    added,
                                    "host-only producer(s) at boundary"
            ))
            seeds = tuple(dict.fromkeys((*seeds, *added)))
            continue
        rejected = oracle(cut, i) if oracle else None
        if rejected is not None:
            if rejected not in graph.by_name:
                raise SplitSearchError(f"oracle rejected unknown node {rejected!r}")
            if rejected in cut.host_nodes:
                raise SplitSearchError(f"oracle rejected {rejected!r}, already on the host side")
            steps.append(
                SearchStep(
                    i,
                    seeds,
                    cut.tensors,
                    len(cut.host_nodes),
                    "rejected_by_oracle",
                    (rejected,), # returns a tuple of new seeds
                    "chip parser failed",
                )
            )
            seeds = tuple(dict.fromkeys((*seeds, rejected)))
            continue
        steps.append(SearchStep(i, seeds, cut.tensors, len(cut.host_nodes), "accepted"))
        return SearchResult(cut, tuple(steps))
    raise SplitSearchError(f"no accepted cut after {rule.max_iterations} iterations")