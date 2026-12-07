"""
Edgecheck plan (VM 102): one contract for an edge target, carrying the target's edge block (hard / soft checks,
observers). Bundled like any contract; it needs no inputs and no hailo8 tag (it must run to report what is
missing).

    python -m pipekit edgecheck-plan --ledger L --target pipekit/targets/edgesim.yaml
"""
import argparse
from pathlib import Path
from typing import List

from pipekit.core.bundle import load_target, register_inputs
from pipekit.core.cli import PlanCommand
from pipekit.core.scheduler import Scheduler
from pipekit.models.contract import Contract
from pipekit.models.edgecheck import EdgecheckParams
from pipekit.models.requirements import Requirements

from . import stages  # noqa: F401  registers the edgecheck_* stages

EDGECHECK_STAGES = ("edgecheck_probe", "edgecheck_record")


@register_inputs("edgecheck")
def edgecheck_inputs(c: Contract, artifact_root: Path) -> List[str]:
    return []


class EdgecheckScheduler(Scheduler):
    def __init__(self, platform: str, edge: dict, power_probe_s: float = 2.0):
        self.params = EdgecheckParams(platform, dict(edge), float(power_probe_s))

    def contracts(self) -> List[Contract]:
        return [Contract("edgecheck", EDGECHECK_STAGES, self.params.to_params(),
                         f"{self.params.platform}_edgecheck", Requirements())]


class EdgecheckPlanCommand(PlanCommand):
    name = "edgecheck-plan"
    help = "plan the edgecheck contract for an edge target"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--target", type=Path, required=True)
        parser.add_argument("--power-probe-s", type=float, default=2.0, help="0 skips the HailoRT power probe")

    def scheduler(self, args: argparse.Namespace) -> Scheduler:
        t = load_target(args.target)
        if "edge" not in t.raw:
            raise ValueError(f"{args.target}: no edge block (not an edge target)")
        return EdgecheckScheduler(t.name, t.raw["edge"], args.power_probe_s)
