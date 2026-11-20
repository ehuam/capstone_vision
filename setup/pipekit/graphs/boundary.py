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