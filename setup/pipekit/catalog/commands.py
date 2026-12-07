"""
CLI: `python -m pipekit catalog-build --env pipekit/envs/ws.env [--config pipekit/config/catalog.yaml]`.
Registered by importing this module (pipekit.app.WORKFLOWS). duckdb and PyYAML are imported when the command
runs, so the CLI starts without them.

Checks are reported through logging: errors at ERROR, warnings at WARNING, info (an older-schema source, a
reference to a superseded record, a sweep without a manifest) at DEBUG, shown with --verbose. All of them are
always in the catalog's checks.json and its v_problems view.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from pipekit.core.cli import Command
from pipekit.core.logging_config import get_logger
from pipekit.core.settings import load_settings

logger = get_logger(None, __name__)

DEFAULT_CONFIG = Path("pipekit/config/catalog.yaml")


class CatalogBuildCommand(Command):
    name = "catalog-build"
    help = "build (or reuse) the analysis catalog from every record and chip sweep (DuckDB + Parquet)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:          # no --ledger: not a workflow
        parser.add_argument("--env", type=Path, required=True, help="host settings file (ARTIFACT_ROOT)")
        parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"default {DEFAULT_CONFIG}")
        parser.add_argument("--out-root", type=Path, help="override the config's out_root")
        parser.add_argument("--strict", action="store_true", help="fail (write nothing) on any error check")
        parser.add_argument("--force", action="store_true", help="rebuild even if this key exists")
        parser.add_argument("--verbose", action="store_true", help="also log info checks (DEBUG level)")

    def run(self, args: argparse.Namespace) -> int:
        import yaml
        from .build import CatalogConfig, build

        if args.verbose:
            logging.getLogger("pipekit.catalog").setLevel(logging.DEBUG)      # this package only
        settings = load_settings(args.env)
        if not args.config.is_file():
            raise FileNotFoundError(f"catalog config not found: {args.config}")
        raw = yaml.safe_load(args.config.read_text()) or {}
        if args.out_root:
            raw["out_root"] = str(args.out_root)
        cfg = CatalogConfig.from_dict(raw, settings.artifact_root, Path.cwd())
        try:
            res = build(cfg, Path.cwd(), strict=args.strict, force=args.force)
        except RuntimeError as e:
            print(f"[catalog] {e}")
            return 1
        print(f"[catalog] key {res.key} -> {res.path}{' (reused)' if res.reused else ''}")
        print(f"[catalog] sources {res.sources}; checks {json.dumps(res.checks)}")
        print("[catalog] rows " + ", ".join(f"{k} {v}" for k, v in res.counts.items() if v))
        checks_file = res.path / "checks.json"
        if checks_file.is_file():
            for c in json.loads(checks_file.read_text()):
                level = {"error": logging.ERROR, "warning": logging.WARNING}.get(c["severity"], logging.DEBUG)
                logger.log(level, f"[catalog] {c['kind']} {c['subject']}: {c['message']}")
        return 1 if res.checks.get("error") else 0
