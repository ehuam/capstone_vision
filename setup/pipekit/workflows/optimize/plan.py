"""
Optimize plan:
YAML (models x grid, targets by level) -> one Optimize contract per point.
Order is in the ledger = claim order: level, then ration, then YAML moder order (controls first).
"""
import argparse
from pathlib import Path

from pipekit.core.cli import PlanCommand
from pipekit.core.logging_config import get_logger
from pipekit.core.scheduler import Scheduler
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

