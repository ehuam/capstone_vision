"""
Compile plan: every complete optimize record under ARTIFACT_ROOT/optimized -> one compile contract.
Order = claim order: level, then ratio, then model name (so each model's L0 r0 control compiles first).
"""
import argparse
import json
from pathlib import Path

from pipekit.core.cli import PlanCommand
from pipekit.core.bundle import register_inputs
from pipekit.core.logging_config import get_logger
from pipekit.core.scheduler import Scheduler
from pipekit.core.settings import load_settings
from pipekit.models.compile import CompileParams
from pipekit.models.contract import Contract
from pipekit.models.requirements import Requirements
from typing import Optional

from . import stages  # noqa: F401  registers the compile_* stages

logger = get_logger(None, __name__)

COMPILE_STAGES = ("compile_resolve", "compile_run", "compile_parse", "compile_record")
COMPILE_REQUIRES = Requirements(cpus=4, mem_gb=16, disk_gb=10)     # CPU only; test 4: ~3.4 cores busy

@register_inputs("compile")
def compile_inputs(c: Contract, artifact_root: Path) -> list[str]:
    """
    exactly what compile_resolve reads (ARTIFACT_ROOT-relative)
    """
    p = c.params
    opt_dir = f"optimized/{p['model_name']}/{p['optimize_key']}"
    opt = json.loads((artifact_root / opt_dir / "optimize.json").read_text())
    split = f"splits/{p['model_name']}/{opt['inputs']['split_key']}"
    return [f"{opt_dir}/optimize.json", f"{opt_dir}/optimized.har",
            f"{split}/split.json", f"{split}/tail.onnx"]

class CompileScheduler(Scheduler):
    def __init__(self, artifact_root: Path, include_synthetic: bool, models: list[str], records: list[str] = (),
                 compiler_script: list[str] = (), tag: Optional[str] = None):
        self.root, self.include_synthetic, self.models = artifact_root, include_synthetic, set(models)
        self.records = set(records)
        self.compiler_script, self.tag = list(compiler_script), tag                

    def contracts(self) -> list[Contract]:
        out, skipped, found = [], 0 , set()
        for marker in sorted((self.root / "optimized").glob("*/*/optimize.json")):
            opt = json.loads(marker.read_text())
            if ((opt["synthetic"] and not self.include_synthetic) 
                    or (self.models and opt["model_name"] not in self.models)
                    or (self.records and opt["record_key"] not in self.records)):
                skipped += 1
                continue
            found.add(opt["record_key"])
            p = CompileParams.from_params({
                "model_name": opt["model_name"],
                "optimize_key": opt["record_key"],
                "dfc_version": opt["tools"]["hailo-dataflow-compiler"],
                "hw_arch": opt["inputs"]["hw_arch"],
                "compiler_script": self.compiler_script,
            })
            tag = self.tag if self.tag is not None else str(opt.get("tag") or "")
            label = f"{opt['model_name']}_L{opt['opt_level']}_r{opt['ratio_requested']:g}_compile"
            out.append((opt["opt_level"], opt["ratio_requested"], opt["model_name"],
                        Contract(
                            "compile",
                            COMPILE_STAGES,
                            p.to_params(),
                            label,
                            COMPILE_REQUIRES,
                            tag,  # information only, not in the key
                        )))
        if missing := self.records - found:
            raise ValueError(f"[COMPILE-PLAN] no complete optimize record (or filtered out) for {sorted(missing)}")
        if skipped:
            logger.info(f"[COMPILE-PLAN] skipped {skipped} record(s) (synthetic, model, or record filter)")
        return [c for *_, c in sorted(out, key=lambda t: t[:3])]


class CompilePlanCommand(PlanCommand):
    name = "compile-plan"
    help = "plan one compile per complete optimize record under ARTIFACT_ROOT/optimized"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--include-synthetic", action="store_true")
        parser.add_argument("--model", action="append", default=[], help="repeatable; default: all")
        parser.add_argument("--record", action="append", default=[], help="repeatable; default: all (after the other filters)")
        parser.add_argument("--compiler-script", action="append", default=[], metavar="LINE",
                            help="model-script line for compile only (e.g. performance_param(...)), repeatable")
        parser.add_argument("--tag", help="tag for these compile contracts (default: the optimize record's tag)")
        
    def scheduler(self, args: argparse.Namespace) -> Scheduler:
        return CompileScheduler(
            load_settings(args.env).artifact_root,
            args.include_synthetic,
            args.model,
            args.record,
            args.compiler_script,
            args.tag          
        )