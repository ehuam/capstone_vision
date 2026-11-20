"""
Split plan: YAML list of models -> one split contract per model.
"""
import argparse
from pathlib import Path

from pipekit.core.cli import PlanCommand
from pipekit.core.scheduler import Scheduler
from pipekit.models.contract import Contract

# set up logger
from pipekit.core.logging_config import get_logger
logger = get_logger(None, __name__)

from . import stages  # importing registers the split_* stages in Stage.registry

SPLIT_STAGES = (
    "split_prepare",
    "split_search",
    "split_extract",
    "split_verify",
    "split_record",
)

class SplitScheduler(Scheduler):
    def __init__(self, config: Path):
        self.config = config
        
    def contracts(self) -> list[Contract]:
        import yaml
        raw = yaml.safe_load(self.config.read_text())
        defaults = raw.get("defaults", {})
        return [Contract("split", SPLIT_STAGES, {**defaults, **m}, m["model_name"])
                for m in raw["models"]]
    
class SplitPlanCommand(PlanCommand):
    name = "split-plan"
    help = "plan one graph-split search per model"
    
    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument(
            "--config",
            type=Path,
            required=True
        )

    def scheduler(self, args: argparse.Namespace) -> Scheduler:
        return SplitScheduler(args.config)

