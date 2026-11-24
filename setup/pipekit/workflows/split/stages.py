"""
Split workflow: PREPARE -> SEARCH -> EXTRACT -> VERIFY -> RECORD

Runs in a python env with onnx, onnxruntime, onnxsim and numpy (e.g. ~/envs/onnx-tools).
The chip-side parse runs the DFC CLI from HostSettings.dfc_bin as a subprocess.""

Output rule: a split dir under artificat_root/splits/<model>/<record_key>/ is complete
only if it contains split.json. split.json is written last, atomically.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from pipekit.core.hashing import sha256_file
from pipekit.core.stage import Stage
from pipekit.graph.boundary import SplitSearchError, search_cut
from pipekit.graph.onnx_adapter import graph_from_onnx
from pipekit.models.contract import Contract
from pipekit.models.split import (
    ExtractedSplit,
    FileFact,
    PreparedModel,
    SplitDecision,
    SplitParams,
    VerifiedSplit
)
from pipekit.models.split_record import SplitRecord
from pipekit.models.split_search import Cut
from pipekit.models.split_telemetry import (
    ExtractTelemetry,
    PrepareTelemetry,
    RecordTelemetry,
    SearchTelemetry,
    VerifyTelemetry
)
from pipekit.models.stage import StageContext
from .record import build_split_record
from pipekit.models.dfc_args import DfcParserArgs

DFC_REJECTED_NODE = re.compile(r"translated from ([\w./:-]+)\)")

def file_fact(path: Path) -> FileFact:
    return FileFact(
        path,
        sha256_file(path),
        path.stat().st_size
    )

def run_logged(
        cmd: tuple[str, ...] | list[str],
        cwd: Path,
        log: Path,
        stdin: str = ""
) -> tuple[int, str]:
    cmd_list = list(cmd)
    out = subprocess.run(
        cmd_list,
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True
    )
    text = out.stdout + out.stderr
    log.write_text("$ " + shlex.join(cmd_list) + "\n" + text) # copy-pasteable 
    return out.returncode, text

def name_unnamed_nodes(src: Path, dst: Path) -> tuple[Path, int]:
    """
    avoids collisions with existing names; rejects duplicates; 
    """
    import onnx
    m = onnx.load(str(src))
    names = [n.name for n in m.graph.node if n.name]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate node names in {src}")
    seen, renamed = set(names), 0
    for i, n in enumerate(m.graph.node):
        if not n.name:
            name = f"{n.op_type}_{i}"
            while name in seen:
                name += "_"
            n.name, renamed = name, renamed + 1
            seen.add(name)
    if renamed == 0:
        return src, 0
    onnx.save(m, str(dst))
    return dst, renamed

class PrepareModel(Stage):
    """
    first stage in the split workflow; take original onnx model and produce a
    validated normalized model for next stages.
    """
    name = "split_prepare"
    telemetry_type = PrepareTelemetry
    
    def run(self, ctx: StageContext, data: Contract) -> PreparedModel:
        t0, p = time.monotonic(), SplitParams.from_params(data.params)
        cached = ctx.settings.model_cache / p.source_file
        source = file_fact(cached)
        self.telemetry.source_sha256 = source.sha256
        
        if source.sha256 != p.expected_sha256:
            raise ValueError(f"sha256 mismatch for {cached}: {source.sha256}")
        current = ctx.work_dir / "00_source.onnx"
        shutil.copy2(cached, current)
        for i, (dim, value) in enumerate(sorted(p.fixed_dims.items()), start=1):
            nxt = ctx.work_dir / f"{i:02d}_fixed_{dim}.onnx"
            rc, _ = run_logged([
                sys.executable,
                "-m", "onnxruntime.tools.make_dynamic_shape_fixed",
                "--dim_param", dim,
                "--dim_value", str(value),
                str(current),
                str(nxt)
            ],
            ctx.work_dir,
            ctx.work_dir / f"fix_{dim}.log"
            )
            if rc != 0:
                raise RuntimeError(f"fixing dim {dim} failed (see fix_{dim}.log)")
            current = nxt
        if p.simplify:
            nxt = ctx.work_dir / "prepared_sim.onnx"
            rc, _ = run_logged([
                sys.executable,
                "-m", "onnxsim",
                str(current),
                str(nxt),
            ],
                ctx.work_dir,
                ctx.work_dir / "onnxsim.log"
            )
            if rc != 0:
                raise RuntimeError("onnxsim failed (see onnxsim.log)")
            current = nxt
        current, renamed = name_unnamed_nodes(current, ctx.work_dir / "prepared_named.onnx")
        self.telemetry.renamed_nodes = renamed
        prepared = file_fact(current)
        self.telemetry.prepared_sha256 = prepared.sha256
        self.telemetry.seconds = round(time.monotonic() - t0, 2)
        return PreparedModel(p, source, prepared)
    
    
class DfcParseOracle:
    """
    Ask the DFC parser whether a cut's chip side is acceptable; keeps each try's HAR + log.
    """
    def __init__(self, ctx: StageContext, model: PreparedModel):
        self.ctx, self.model = ctx, model
        self.accepted_har: Path
        self.accepted_args: DfcParserArgs
        
    def __call__(self, cut: Cut, iteration:
    int) -> Optional[str]:
        d = self.ctx.work_dir / "search" / f"iter_{iteration:02d}"
        d.mkdir(parents=True, exist_ok=True)
        har_path: Path = d / "candidate.har"
        
        args = DfcParserArgs(
            dfc_bin=self.ctx.settings.dfc_bin,
            onnx_path=self.model.prepared.path,
            har_path=har_path,
            hw_arch=self.model.params.hw_arch,
            net_name=self.model.params.model_name,
            end_node_names=tuple(cut.end_nodes),
            auto_accept=False, # never let DFC substitute its own end nodes
        )
        cmd = args.to_cmd()
        stdin = "" if args.auto_accept else "n\n" # decline DFC's prompt
        rc, text = run_logged(cmd, d, d / "parse.log", stdin=stdin)
        
        if rc == 0 and har_path.exists():
            self.accepted_har = har_path
            self.accepted_args = args
            return None
        m = DFC_REJECTED_NODE.search(text)
        if m is None:
            raise SplitSearchError(f"DFC parse failed w/o naming a node (see {d}/parse.log)")
        return m.group(1)
    
class SearchSplit(Stage):
    name = "split_search"
    telemetry_type = SearchTelemetry
    
    def run(self, ctx: StageContext, data: PreparedModel) -> SplitDecision:
        t0 = time.monotonic()
        graph = graph_from_onnx(data.prepared.path)
        oracle = DfcParseOracle(ctx, data)
        result = search_cut(graph, data.params.rule, oracle)
        (ctx.work_dir / "search").mkdir(exist_ok=True)
        (ctx.work_dir/"search" / "steps.json").write_text(
            json.dumps([asdict(s) for s in result.steps], indent=2)
        )
        t = self.telemetry
        t.iterations, t.end_nodes = len(result.steps), result.cut.end_nodes
        t.host_nodes = len(result.cut.host_nodes)
        t.chip_nodes = len(graph.nodes) - t.host_nodes
        t.seconds = round(time.monotonic() - t0, 2)
        return SplitDecision(data, result, file_fact(oracle.accepted_har), oracle.accepted_args.to_cmd())
    
    
class ExtractSubgraphs(Stage):
    name = "split_extract"
    telemetry_type = ExtractTelemetry
    
    def run(self, ctx: StageContext, data: SplitDecision) -> ExtractedSplit:
        import onnx
        from onnx.utils import Extractor
        cut_names = [t.tensor for t in data.search.cut.tensors]
        model = onnx.load(str(data.model.prepared.path))
        inits = { i.name for i in model.graph.initializer }
        ins = [i.name for i in model.graph.input if i.name not in inits]
        outs = [o.name for o in model.graph.output]
        ex = Extractor(model)
        host = set(data.search.cut.host_nodes)
        host_reads = { t for n in model.graph.node if n.name in host for t in n.input}
        tail_ins = cut_names + [i for i in ins if i in host_reads]
        bb, tail = ex.extract_model(ins, cut_names), ex.extract_model(tail_ins, outs)
        bb_path, tail_path = ctx.work_dir / "backbone.onnx", ctx.work_dir / "tail.onnx"
        onnx.save(bb, str(bb_path))
        onnx.save(tail, str(tail_path))
        n_bb, n_tail = len(bb.graph.node), len(tail.graph.node)
        self.telemetry.backbone_nodes, self.telemetry.tail_nodes = n_bb, n_tail
        if n_tail >= n_bb:
            raise ValueError(f"tail ({n_tail} nodes) >= backbone ({n_bb}): the cut missed a branch")
        tail_set = {n.name for n in tail.graph.node if n.op_type != "Constant"}
        if tail_set != host:
            raise ValueError(
                f"tail != host side: extra={sorted(tail_set - host)[:5]}"
                f"missing={sorted(host - tail_set)[:5]}"
            )
        return ExtractedSplit(data, file_fact(bb_path), file_fact(tail_path), n_bb, n_tail)
    
class VerifyEquivalence(Stage):
    name = "split_verify"
    telemetry_type = VerifyTelemetry
    
    def run(self, ctx: StageContext, data: ExtractedSplit) -> VerifiedSplit:
        import numpy as np
        import onnxruntime as ort
        p = data.decision.model.params
        full = ort.InferenceSession(str(data.decision.model.prepared.path))
        bb = ort.InferenceSession(str(data.backbone.path))
        tail = ort.InferenceSession(str(data.tail.path))
        rng = np.random.default_rng(p.equivalence_seed)
        feed = { i.name: rng.standard_normal(i.shape).astype(np.float32) for i in full.get_inputs()}
        expected = full.run(None, feed)
        feats = bb.run(None, feed)
        bb_names = [o.name for o in bb.get_outputs()]
        out_names = [o.name for o in full.get_outputs()]
        avail = {**feed, **dict(zip(bb_names, feats))}
        got = tail.run(out_names, {i.name: avail[i.name] for i in tail.get_inputs()})
        diffs = { n: float(np.abs(e - g).max()) for n, e, g in zip(out_names, expected, got)}
        self.telemetry.max_abs_diff = diffs
        self.telemetry.passed = all(d <= p.equivalence_tolerance for d in diffs.values())
        if not self.telemetry.passed:
            raise ValueError(f"split not equivalent: {diffs} > tol {p.equivalence_tolerance}")
        return VerifiedSplit(
            data,
            diffs,
            {n: list(f.shape) for n, f in zip(bb_names, feats)}
        )
    
    
class RecordSplit(Stage):
    """
    copies backbone.onnx, tail.onnx, backbone.har, then atomically writes split.json last.
    a dir with out split.json is incomplete (crash mid-copy) and must not be used.
    """
    name = "split_record"
    telemetry_type = RecordTelemetry
    
    def run(self, ctx: StageContext, data: VerifiedSplit) -> SplitRecord:
        record = build_split_record(ctx, data)
        dest = ctx.settings.artifact_root / "splits" / record.model_name / record.record_key
        dest.mkdir(parents=True, exist_ok=True)
        record_path = dest / "split.json"
        record_path.unlink(missing_ok=True) # re-run: mark incomplete before overwriting files
        ex = data.extracted
        for fact, name in [(ex.backbone, "backbone.onnx"), (ex.tail, "tail.onnx"),
                           (ex.decision.har, "backbone.har")
                           ]:
            shutil.copy2(fact.path, dest / name)
        tmp = dest / "split.json.tmp"
        tmp.write_text(json.dumps(record.to_dict(), indent=2))
        os.replace(tmp, record_path) # atomic:
        self.telemetry.record_path = str(record_path)
        return record