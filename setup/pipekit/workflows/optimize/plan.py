"""
Optimize plan:
YAML (models x grid, targets by level) -> one Optimize contract per point.
Order is in the ledger = claim order: level, then ration, then YAML moder order (controls first).
"""
import argparse
from pathlib import Path

from pipekit.core.cli import PlanCommand
from pipekit.core.bundle import register_inputs
from pipekit.core.logging_config import get_logger
from pipekit.core.scheduler import Scheduler
from pipekit.models.calib import ROLE_DIRS
from pipekit.models.contract import Contract
from pipekit.models.optimize import OptimizeParams
from pipekit.models.requirements import Requirements

from . import stages        # registers the optimize_* stages

logger = get_logger(None, __name__)

OPTIMIZE_STAGES= (
    "optimize_resolve",
    "optimize_run",
    "optimize_gate",
    "optimize_record")

@register_inputs("optimize")
def optimize_inputs(c: Contract, artifact_root: Path) -> list[str]:
    """
    exactly what optimize_resolve reads (ARTIFACT_ROOT-relative), including the calib-check records
    its gate (require_checks) reads for real sets. A missing check fails here, at bundle time,
    not on the remote host.    
    """
    import json
    from pipekit.models.calib import CalibSet
    from pipekit.workflows.calib.check_store import check_path
    
    p = c.params
    split = f"splits/{p['model_name']}/{p['split_key']}"
    cal = f"{ROLE_DIRS['calibration']}/{p['calib_set']}"
    prb = f"{ROLE_DIRS['probe']}/{p['probe_set']}"

    out = [f"{split}/split.json", f"{split}/backbone.har",
           f"{cal}/frames.npy", f"{cal}/calib.json",
           f"{prb}/frames.npy", f"{prb}/calib.json"]
    source = json.loads((artifact_root / split / "split.json").read_text())["source_sha256"]
    for d, key in ((cal, p["calib_set"]), (prb, p["probe_set"])):
        cs = CalibSet.from_dict(json.loads((artifact_root / d / "calib.json").read_text()))
        if cs.synthetic:                                   # the gate exempts synthetic sets too
            continue
        check = check_path(artifact_root, key, source)     # same path require_checks reads
        if not check.exists():
            raise ValueError(f"{d}: no calib-check for {p['model_name']} (onnx {source[:16]}) at {check}; "
                             f"run calib-check before bundling")
        out.append(str(check.relative_to(artifact_root)))
    return out

class OptimizeScheduler(Scheduler):
    def __init__(self, config: Path):
        self.config = config
        
        
    def contracts(self) -> list[Contract]:
        import yaml
        raw = yaml.safe_load(self.config.read_text())
        defaults, models = raw.get("defaults", {}), raw["models"]
        
        by_level: dict[int, tuple[str, Requirements]] = {}
        for tname, t in raw["targets"].items():
            for lv in t["levels"]:
                if lv in by_level:
                    raise ValueError(f"level {lv} is in targets {by_level[lv][0]} and {tname}")
                by_level[lv] = (tname, Requirements.from_dict(t.get("requires", {})))
        
        out, seen = [], set()
        for g in raw["grid"]:
            for m in g["models"]:
                mc = models[m]
                for lv in g["levels"]:
                    if lv not in by_level:
                        raise ValueError(f"level {lv} has no target")
                    for r in g["ratios"]:
                        overrides = dict(mc.get("overrides") or dict())
                        tag = str(overrides.pop("tag", ""))     # information: not a parameter, not in key
                        p = OptimizeParams.from_params({
                            **defaults,
                            "model_name": m,
                            "split_key": mc["split_key"],
                            "calib_set": mc["calib_set"],
                            "probe_set": mc["probe_set"],
                            "mean": mc["normalization"]["mean"],
                            "std": mc["normalization"]["std"],
                            "opt_level": lv,
                            "ratio": r,
                            **overrides,
                        })
                        c = Contract("optimize", OPTIMIZE_STAGES, p.to_params(),
                                     f"{m}_L{lv}_r{p.ratio:g}", by_level[lv][1], tag)
                        if c.key not in seen:
                            seen.add(c.key)
                            out.append(c)
        order = {m: i for i, m in enumerate(models)}
        out.sort(key=lambda c: (c.params["opt_level"], c.params["ratio"], order[c.params["model_name"]]))
        return out
    
class OptimizePlanCommand(PlanCommand):
    name = "optimize-plan"
    help = "plan optimize contracts from a sweem YAML (models x levels x ratios)"
    
    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--config", type=Path, required=True)
        
    def scheduler(self, args: argparse.Namespace) -> Scheduler:
        return OptimizeScheduler(args.config)
        
        
            