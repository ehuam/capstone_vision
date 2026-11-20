"""
Split workflow: PREPARE -> SEARCH -> EXTRACT -> VERIFY -> RECORD

Runs in a python env with onnx, onnxruntime, onnxsim and numpy (e.g. ~/envs/onnx-tools).
This chip-side parse runs the DFC CLI from HostSettings.dfc_bin as a subprocess.""
"""
import json
import re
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
    log.write_text("$ " + " ".join(cmd_list) + "\n" + text)
    return out.returncode, text


class PrepareModel(Stage):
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
        prepared = file_fact(current)
        self.telemetry.prepared_sha256 = prepared.sha256
        self.telemetry.seconds = round(time.monotonic() - t0, 2)
        return PreparedModel(p, source, prepared)