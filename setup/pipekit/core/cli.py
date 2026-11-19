"""
CLI module for the pipekit.
Command = one CLI subcommand.
Workflows add commands by subclassing.
main() is the entry point and imports this module to register commands.
"""

import argparse
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Optional

# get global logger
from logging_config import get_logger
logger = get_logger(module_name=__name__)

# import data models
from pipekit.models.contract import Status

# import workflow objects
from .executor import Executor
from .ledger import Ledger
from .scheduler import Scheduler
from .settings import load_settings


class Command(ABC):
    """
    Base class for CLI commands
    Subclass this class to create a new command.
    """
    name: ClassVar[str]
    help: ClassVar[str]
    registry: ClassVar[dict[str,type["Command"]]] = {}
    
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            Command.registry[cls.name] = cls
    
    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """
        Add arguments to the parser.
        Subclasses should override this method to add their own arguments.
        """
        parser.add_argument("--ledger", type=Path, required=True, help="path to the ledger json file")
    
    @abstractmethod
    def run(self, args: argparse.Namespace) -> int: ...
    
class PlanCommand(Command):
    """
    Base for workflow-specific planning: subclass sets "name" and builds a Scheduler.
    """
    @abstractmethod
    def scheduler(self, args: argparse.Namespace) -> Scheduler: ...
    
    def run(self, args: argparse.Namespace) -> int:
        added, skipped = Ledger(args.ledger).add(self.scheduler(args).contracts())
        logger.info(f"[PLAN] {added=} already_present={skipped} -> {args.ledger}")
        return 0 
    

            
    
    