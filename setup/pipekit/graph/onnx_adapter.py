"""
The only module in pipekit.graph that imports onnx
"""
from pathlib import Path

from pipekit.models.graph import GraphNode, GraphView

def graph_from_onnx(path: Path) -> GraphView:
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    g = m.graph
    inits = frozenset(i.name for i in g.initializer)
    return GraphView(
        nodes=tuple(GraphNode(
                                           n.name,
                                           n.op_type,
                                           tuple(n.input),
                                           tuple(n.output)) for n in g.node
                                ),
                                graph_inputs=tuple(i.name for i in g.input if i.name not in inits),
                                graph_outputs=tuple(o.name for o in g.output),
                                initializers=inits,
        )
    )