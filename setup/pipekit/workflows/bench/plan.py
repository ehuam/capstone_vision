"""
Bench plan (VM 102): every complete, non-synthetic compile record under ARTIFACT_ROOT/compiled -> one bench
contract for the target's platform. The order is a seeded shuffle (power follows chip temperature, so HEFs of
one model should not run back to back); the seed is not in the key.

    python -m pipekit bench-plan --ledger L --env pipekit/envs/ws.env --target pipekit/targets/edgesim.yaml \
        --probe yolov8n_pose_640=a890e2e06847bd58 ... [--model M] [--record K] [--modes single,pipelined,paced]

Tag rule (as the catalog): the compile record's tag, else the optimize record's, else the tags file.
"""
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from pipekit.core.bundle import load_target, register_inputs
from pipekit.core.cli import PlanCommand
from pipekit.core.logging_config import get_logger
from pipekit.core.scheduler import Scheduler
from pipekit.core.settings import load_settings
from pipekit.models.bench import MODES, BenchParams
from pipekit.models.compile import CompileRecord
from pipekit.models.contract import Contract
from pipekit.models.requirements import Requirements

from . import stages  # noqa: F401  registers the bench_* stages

logger = get_logger(None, __name__)

BENCH_STAGES = ("bench_resolve", "bench_run", "bench_record")
BENCH_REQUIRES = Requirements(cpus=2, mem_gb=2.0, disk_gb=2.0, tags=frozenset({"hailo8"}))
DECODER_BY_PREFIX = (("yolov8", "yolov8_pose"), ("rtmpose", "simcc"), ("rtmw", "simcc"))
NO_TAG = ("", "None")                       # two RTMPose compiles carry the literal "None" (D12)


def decoder_for(model_name: str) -> str:
    for prefix, dec in DECODER_BY_PREFIX:
        if model_name.startswith(prefix):
            return dec
    raise ValueError(f"no decoder for model {model_name!r} (known prefixes {[p for p, _ in DECODER_BY_PREFIX]})")


@register_inputs("bench")
def bench_inputs(c: Contract, artifact_root: Path) -> List[str]:
    """exactly what bench_resolve reads (ARTIFACT_ROOT-relative)"""
    p = c.params
    cdir = f"compiled/{p['model_name']}/{p['compile_key']}"
    comp = json.loads((artifact_root / cdir / "compile.json").read_text())
    hef = next(n for n in comp["files"] if n.endswith(".hef"))
    tail = comp["tail"]["path"]
    sdir = Path(tail).parent.as_posix()
    probe = f"probe/{p['probe_set']}"
    return [f"{cdir}/compile.json", f"{cdir}/{hef}", f"{sdir}/split.json", tail,
            f"{probe}/calib.json", f"{probe}/frames.npy"]


def _tag(rec: CompileRecord, root: Path, tags: Dict[str, str]) -> str:
    if str(rec.tag) not in NO_TAG:
        return str(rec.tag)
    opt = root / "optimized" / rec.model_name / rec.optimize_key / "optimize.json"
    if opt.is_file() and str(json.loads(opt.read_text()).get("tag") or "") not in NO_TAG:
        return str(json.loads(opt.read_text())["tag"])
    return str(tags.get(rec.optimize_key, ""))


class BenchScheduler(Scheduler):
    def __init__(self, artifact_root: Path, platform: str, probes: Dict[str, str], models: List[str] = (),
                 records: List[str] = (), modes: Optional[List[str]] = None, include_synthetic: bool = False,
                 tags: Optional[Dict[str, str]] = None, seed: int = 0, overrides: Optional[dict] = None):
        self.root, self.platform, self.probes = artifact_root, platform, dict(probes)
        self.models, self.records = set(models), set(records)
        self.modes = list(modes or MODES)
        self.include_synthetic, self.tags, self.seed = include_synthetic, dict(tags or {}), seed
        self.overrides = dict(overrides or {})

    def contracts(self) -> List[Contract]:
        out, found, skipped = [], set(), 0
        for marker in sorted((self.root / "compiled").glob("*/*/compile.json")):
            rec = CompileRecord.from_dict(json.loads(marker.read_text()))
            if ((rec.synthetic and not self.include_synthetic)
                    or (self.models and rec.model_name not in self.models)
                    or (self.records and rec.record_key not in self.records)):
                skipped += 1
                continue
            if rec.model_name not in self.probes:
                raise ValueError(f"[BENCH-PLAN] no --probe for {rec.model_name} (compile {rec.record_key})")
            found.add(rec.record_key)
            p = BenchParams.from_params({
                "model_name": rec.model_name,
                "compile_key": rec.record_key,
                "probe_set": self.probes[rec.model_name],
                "platform": self.platform,
                "decoder": decoder_for(rec.model_name),
                "modes": self.modes,
                **self.overrides,
            })
            label = f"{rec.model_name}_L{rec.opt_level}_r{rec.ratio_requested:g}_{rec.record_key[:8]}_bench"
            out.append(Contract("bench", BENCH_STAGES, p.to_params(), label, BENCH_REQUIRES,
                                _tag(rec, self.root, self.tags)))
        if missing := self.records - found:
            raise ValueError(f"[BENCH-PLAN] no compile record (or filtered out) for {sorted(missing)}")
        if skipped:
            logger.info(f"[BENCH-PLAN] skipped {skipped} record(s) (synthetic, model, or record filter)")
        random.Random(self.seed).shuffle(out)
        return out


def _pairs(values: List[str], flag: str) -> Dict[str, str]:
    out = {}
    for v in values:
        if "=" not in v:
            raise ValueError(f"{flag} {v!r}: expected MODEL=SET_KEY")
        k, s = v.split("=", 1)
        out[k.strip()] = s.strip()
    return out


class BenchPlanCommand(PlanCommand):
    name = "bench-plan"
    help = "plan one bench contract per compile record for an edge target (modes single, pipelined, paced)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--target", type=Path, required=True, help="edge target; its name is the platform")
        parser.add_argument("--probe", action="append", default=[], metavar="MODEL=SET_KEY", required=True,
                            help="probe set per model, repeatable")
        parser.add_argument("--model", action="append", default=[], help="repeatable; default: all")
        parser.add_argument("--record", action="append", default=[], help="compile key, repeatable")
        parser.add_argument("--modes", default=",".join(MODES), help=f"comma separated subset of {','.join(MODES)}")
        parser.add_argument("--include-synthetic", action="store_true")
        parser.add_argument("--tags", type=Path, help="tags file (optimize key -> tag), e.g. pipekit/config/tags_rtm_2026-12-01.yaml")
        parser.add_argument("--seed", type=int, default=0, help="run-order shuffle (not in the key)")
        parser.add_argument("--set", action="append", default=[], metavar="PARAM=VALUE",
                            help="override a bench param (numbers as JSON), e.g. window_s=10; changes the key")

    def scheduler(self, args: argparse.Namespace) -> Scheduler:
        tags = {}
        if args.tags:
            import yaml
            tags = {str(k): str(v) for k, v in (yaml.safe_load(args.tags.read_text()) or {}).items()}
        overrides = {k: json.loads(v) for k, v in _pairs(args.set, "--set").items()}
        return BenchScheduler(
            load_settings(args.env).artifact_root,
            load_target(args.target).name,
            _pairs(args.probe, "--probe"),
            args.model, args.record,
            [m.strip() for m in args.modes.split(",") if m.strip()],
            args.include_synthetic, tags, args.seed, overrides,
        )
