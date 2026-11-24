"""
Builds a SplitRecord (pipekit.models.split_record) from a verified split.
"""
import subprocess
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from pipekit.core.hashing import sha256_json
from pipekit.graph.onnx_adapter import graph_from_onnx
from pipekit.models.split import VerifiedSplit
from pipekit.models.split_record import SPLIT_RECORD_SCHEMA, SplitRecord
from pipekit.models.stage import StageContext


RECORDED_PACKAGES = (
    "onnx",
    "onnxruntime",
    "onnxsim",
    "numpy"
)

def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"
    
def dfc_version(dfc_bin: Path) -> str:
    """
    Hailo DFC version from its own venv (dfc_bin)
    The DFC isn't importable here, so we run it as a subprocess and parse its output.
    Raises: the version is part of record_key, so it must be known.
    """
    python_stmts = "import importlib.metadata as m; print(m.version('hailo-dataflow-compiler'))"
    cmd = [str(dfc_bin / "python"), "-c", python_stmts]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"cannot query DFC version via {cmd[0]}: {e}") from e
    ver = out.stdout.strip()
    if out.returncode != 0 or not ver:
        raise RuntimeError(f"cannot query DFC version (rc={out.returncode}): {out.stderr.strip()}")
    return ver
    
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
        record_key=sha256_json({**inputs, "dfc": tools["hailo-dataflow-compiler"]})[:16],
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
    