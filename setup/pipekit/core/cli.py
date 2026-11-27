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
from pipekit.core.logging_config import get_logger
logger = get_logger(None, __name__)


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
    
class RunCommand(Command):
    """
    defaults to cwd; when calling pass --env /path/to/.env explicitly.
    OR ensure ARTIFACT_ROOT, MODEL_CACHE, and DFC_BIN are exported to shell.
    """
    name = "run"
    help = "claim and execute a single contract from the ledger"
    
    def add_arguments(self, parser):
        super().add_arguments(parser)
        
        parser.add_argument("--work-root", type=Path, required=True)
        parser.add_argument("--limit", type=int)
        parser.add_argument("--env", type=Path, default=Path(".env"))
        parser.add_argument("--tag", action="append", default=[],
                            help="repeatable: host tags matched against requires.tags")
        
    def run(self, args):
        executor = Executor(
            Ledger(args.ledger),
            args.work_root,
            load_settings(args.env),
            tags=args.tag,
        )
        logger.info(
            json.dumps(
                executor.run_all(args.limit),
                indent=2
            )
        )
        return 0
        
        
class StatusCommand(Command):
    name = "status"
    help = "count contracts per status"
    
    def run(self, args):
        print(json.dumps(Ledger(args.ledger).summary(), indent=2))
        return 0
    
class ResetCommand(Command):
    name = "reset"
    help = "send failed (or other) contracts back to pending"
    
    def add_arguments(self, parser):
        super().add_arguments(parser)
        parser.add_argument(
            "--status", 
            action="append",
            choices=[s.value for s in Status],
            default=None,
            help="repeatable; default: failed"
        )
        
    def run(self, args):
        statuses = [Status(s) for s in args.status] if args.status else [Status.FAILED]
        print(f"[RESET] {Ledger(args.ledger).reset(statuses)} contracts -> pending")
        return 0
    

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="pipekit")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, cls in sorted(Command.registry.items()):
        cmd = cls()
        p = sub.add_parser(name, help=cls.help)
        cmd.add_arguments(p)
        p.set_defaults(_command = cmd)
    args = parser.parse_args(argv)
    return args._command.run(args)
    
    