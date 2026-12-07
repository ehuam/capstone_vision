"""
CLI: bundle (VM 102), task-run (target host, called by run_one.sh), ingest (VM 102).
"""
import argparse, dataclasses
import json
from pathlib import Path

from pipekit.core.bundle import build_bundle, load_target
from pipekit.core.cli import Command
from pipekit.core.ingest import ingest
from pipekit.core.ledger import Ledger
from pipekit.core.settings import load_settings
from pipekit.core.task import task_run


class BundleCommand(Command):
    name = "bundle"
    help = "package pending contracts a target can run (inputs, source, private ledgers, launcher)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--target", type=Path, required=True, help="e.g. pipekit/targets/local.yaml")
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--out", type=Path, help="default: ARTIFACT_ROOT/bundles")
        parser.add_argument("--limit", type=int)
        parser.add_argument("--label", action="append", default=[], help="repeatable; default: all eligible")
        parser.add_argument("--allow-dirty", action="store_true")
        parser.add_argument("--qos", help="override launch.qos, e.g. normal")
        parser.add_argument("--time", help="override launch.time, e.g. 00:50:00")
        parser.add_argument("--max-parallel", type=int, help="override launch.max_parallel")
         

    def run(self, args: argparse.Namespace) -> int:
        settings = load_settings(args.env)
        out = args.out or settings.artifact_root / "bundles"
        target = load_target(args.target)
        over = {k: v for k, v in (("qos", args.qos), ("time", args.time),
                                  ("max_parallel", args.max_parallel)) if v is not None}
        if over:                                   # recorded in bundle.json via target.raw
            launch = {**target.launch, **over}
            target = dataclasses.replace(target, launch=launch, raw={**target.raw, "launch": launch})        
        bdir = build_bundle(Ledger(args.ledger), target, settings.artifact_root,
                            out, args.limit, args.label, args.allow_dirty)
        meta = json.loads((bdir / "bundle.json").read_text())
        print(json.dumps({"bundle": str(bdir), "tasks": [t["label"] for t in meta["tasks"]],
                          "launch": str(bdir / "launch.sh")}, indent=2))
        return 0


class TaskRunCommand(Command):
    name = "task-run"
    help = "run one task of a bundle on this host and export its result (used by run_one.sh)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:     # no --ledger
        parser.add_argument("--bundle", type=Path, required=True)
        parser.add_argument("--index", type=int, required=True)
        parser.add_argument("--scratch", type=Path, required=True)
        parser.add_argument("--results", type=Path, required=True)
        parser.add_argument("--dfc-bin", type=Path, help="DFC venv bin dir; omitted on hosts without DFC (edge)")

    def run(self, args: argparse.Namespace) -> int:
        r = task_run(args.bundle, args.index, args.scratch, args.results, args.dfc_bin)
        print(json.dumps({k: r[k] for k in ("label", "status", "attempt", "failed_stage", "error", "outputs")}))
        return 0


class IngestCommand(Command):
    name = "ingest"
    help = "install a bundle's results into ARTIFACT_ROOT and the work root; update the ledger"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--bundle", type=Path, required=True)
        parser.add_argument("--results", type=Path, help="default: <bundle>/results")
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--work-root", type=Path, required=True)

    def run(self, args: argparse.Namespace) -> int:
        settings = load_settings(args.env)
        counts = ingest(args.bundle, args.results or args.bundle / "results", Ledger(args.ledger),
                        settings.artifact_root, args.work_root)
        print(json.dumps(counts, indent=2))
        return 0