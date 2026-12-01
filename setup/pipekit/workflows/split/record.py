"""
Builds a SplitRecord (pipekit.models.split_record) from a verified split.
"""
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version


from pipekit.core.hashing import sha256_json
from pipekit.graph.onnx_adapter import graph_from_onnx
from pipekit.hailo.dfc import dfc_version
from pipekit.models.split import VerifiedSplit
from pipekit.models.split_record import SPLIT_RECORD_SCHEMA, SplitRecord
from pipekit.models.stage import StageContext


RECORDED_PACKAGES = (
    "onnx",
    "onnxruntime",
    "onnxsim",
    "numpy"
)
KEY_PACKAGES = ("onnx", "onnxsim", "onnxruntime")   # they rewrite the graph DFC parses: part of record_key


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"
        
def build_split_record(ctx: StageContext, v: VerifiedSplit) -> SplitRecord:
    ex, dec = v.extracted, v.extracted.decision
    p, cut = dec.model.params, dec.search.cut
    inputs = {
        "source_sha256": dec.model.source.sha256,
        "fixed_dims": p.fixed_dims,
        "simplify": p.simplify,
        "hw_arch": p.hw_arch,
        "net_name": p.model_name,                       # DFC Network name = layer-name prefix
        "rule": asdict(p.rule)
    }
    graph = graph_from_onnx(dec.model.prepared.path)
    tools = { n: pkg_version(n) for n in RECORDED_PACKAGES }
    tools["dfc_bin"] = str(ctx.settings.dfc_bin)
    tools["hailo-dataflow-compiler"] = dfc_version(ctx.settings.dfc_bin)
    return SplitRecord(
        schema=SPLIT_RECORD_SCHEMA,
        record_key=sha256_json({**inputs, "dfc": tools["hailo-dataflow-compiler"],
                                "prep_tools": {n: tools[n] for n in KEY_PACKAGES}})[:16],
        model_name=p.model_name,
        contract_key=ctx.contract.key,
        **inputs,
        equivalence_seed=p.equivalence_seed,
        tools=tools,
        steps=[asdict(s) for s in dec.search.steps],
        end_nodes=list(cut.end_nodes),
        cut_tensors=[{**asdict(t), "shape": v.cut_shapes.get(t.tensor)} for t in cut.tensors],
        host_ops=graph.op_count(frozenset(cut.host_nodes)),
        prepared_sha256=dec.model.prepared.sha256,
        backbone={"sha256": ex.backbone.sha256, "bytes": ex.backbone.bytes, "nodes": ex.backbone_nodes},
        tail={"sha256": ex.tail.sha256, "bytes": ex.tail.bytes, "nodes": ex.tail_nodes},
        har={"sha256": dec.har.sha256, "bytes": dec.har.bytes},
        parse_command=list(dec.parse_command),
        max_abs_diff=v.max_abs_diff,
        created_on=asdict(ctx.host),
    )
    