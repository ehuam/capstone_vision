"""
catalog-build: read every record and sweep, check them, and write one content-addressed catalog.

    1 resolve   the catalog config (pipekit/config/catalog.yaml) and ARTIFACT_ROOT (--env)
    2 read      records, tags, keypoint screens, chip sweeps, edgecheck and bench records (with their npz
                timings), host observer CSVs (pipekit.catalog.readers); every file hashed
    3 check     pipekit.catalog.checks
    4 key       sha256 of {CATALOG_SCHEMA, code sha256, sorted (path, sha256) of every source}, first 16 hex
    5 write     <out_root>/.staging-<key>-<pid>/: catalog.duckdb (tables + views), parquet/<table>.parquet,
                checks.json, catalog.json last (the marker); then renamed to <out_root>/<key>/
    6 report    counts, checks summary, key, path

The key covers the inputs and the code that reads them (models/catalog.py, this package, views.sql and the
hailo parsers), so the same sources and code always give the same key and the same content (C4): a copy on
the Mac is either this catalog or another key. An existing <key>/ with catalog.json is reused (--force
rebuilds it). built_at and the git commit are information only, not part of the key.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from pipekit.core.hashing import sha256_file, sha256_json
from pipekit.core.logging_config import get_logger
from pipekit.models.catalog import CATALOG_SCHEMA, TABLES, row_for

from .checks import run_checks, summary
from .readers import (Collector, read_chip_session, read_edge, read_kpt, read_observers, read_records,
                      read_tags)

logger = get_logger(None, __name__)

MARKER = "catalog.json"
_PKG = Path(__file__).resolve().parent
CODE_FILES = (                      # what decides the catalog's content besides its sources
    _PKG.parent / "models" / "catalog.py",
    _PKG / "readers.py", _PKG / "checks.py", _PKG / "sinks.py", _PKG / "build.py", _PKG / "views.sql",
    _PKG.parent / "hailo" / "cli_output.py", _PKG.parent / "hailo" / "model_script.py",
    _PKG.parent / "hailo" / "dfc_log.py",
    _PKG.parent / "models" / "bench.py", _PKG.parent / "models" / "edgecheck.py",
)


@dataclass
class CatalogConfig:
    artifact_root: Path
    out_root: Path
    kpt_jsonl: list[str] = field(default_factory=list)       # globs
    chip_sweeps: list[str] = field(default_factory=list)     # globs of sweep folders
    tags: list[str] = field(default_factory=list)            # globs of tags files
    observers: list[str] = field(default_factory=list)       # globs of host_observer.sh CSVs

    @classmethod
    def from_dict(cls, raw: dict, artifact_root: Path, base: Path) -> "CatalogConfig":
        """raw: the YAML mapping; relative globs are taken from base (the directory the command runs in)."""
        unknown = set(raw) - {"out_root", "kpt_jsonl", "chip_sweeps", "tags", "observers"}
        if unknown:
            raise ValueError(f"catalog config: unknown keys {sorted(unknown)}")
        as_list = lambda v: [str(x) for x in (v or [])]
        out = Path(os.path.expanduser(str(raw.get("out_root") or Path(artifact_root) / "analysis" / "catalogs")))
        return cls(Path(artifact_root), out if out.is_absolute() else base / out,
                   as_list(raw.get("kpt_jsonl")), as_list(raw.get("chip_sweeps")), as_list(raw.get("tags")),
                   as_list(raw.get("observers")))

    def expand(self, patterns: list[str], base: Path, dirs: bool = False) -> list[Path]:
        found = set()
        for pat in patterns:
            pat = os.path.expanduser(pat)
            pat = pat if os.path.isabs(pat) else str(base / pat)
            for p in glob.glob(pat):
                if (Path(p).is_dir() if dirs else Path(p).is_file()):
                    found.add(Path(p).resolve())
        return sorted(found)

    def to_dict(self) -> dict:
        return {"artifact_root": str(self.artifact_root), "out_root": str(self.out_root),
                "kpt_jsonl": self.kpt_jsonl, "chip_sweeps": self.chip_sweeps, "tags": self.tags,
                "observers": self.observers}


@dataclass
class BuildResult:
    key: str
    path: Path
    reused: bool
    counts: dict[str, int]
    checks: dict[str, int]
    sources: int


def code_sha256(files=CODE_FILES) -> str:
    return sha256_json([[Path(f).name, sha256_file(Path(f))] for f in files])


def collect(cfg: CatalogConfig, base: Path) -> Collector:
    """Steps 1-2: every source read into rows (no database involved)."""
    col = Collector()
    read_records(cfg.artifact_root, col)
    read_tags(cfg.expand(cfg.tags, base), col)
    read_kpt(cfg.expand(cfg.kpt_jsonl, base), col)
    for folder in cfg.expand(cfg.chip_sweeps, base, dirs=True):
        read_chip_session(folder, col)
    read_edge(cfg.artifact_root, col)
    read_observers(cfg.expand(cfg.observers, base), col)
    return col


def catalog_key(col: Collector, code_sha: str) -> str:
    return sha256_json({"catalog_schema": CATALOG_SCHEMA, "code": code_sha,
                        "sources": [[p, s] for p, s in col.sources()]})[:16]


def _git_commit(where: Path) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(where), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            return None
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def assemble(col: Collector, cfg: CatalogConfig, key: str, code_sha: str, built_at: str) -> tuple[dict, list[dict]]:
    """Step 3 plus the provenance tables: the full set of rows to write, and the checks."""
    rows = col.rows
    checks = run_checks(rows, col.superseded)
    rows["checks"] = checks
    counts = {name: len(rows.get(name) or []) for name in TABLES if name != "catalog_meta"}
    rows["catalog_meta"] = [row_for(TABLES["catalog_meta"], dict(
        catalog_key=key, catalog_schema=CATALOG_SCHEMA, built_at=built_at, pipekit_commit=_git_commit(_PKG),
        code_sha256=code_sha, config=json.dumps(cfg.to_dict(), sort_keys=True),
        counts=json.dumps(counts, sort_keys=True)))]
    return rows, checks


def build(cfg: CatalogConfig, base: Path, strict: bool = False, force: bool = False,
          now: Optional[dt.datetime] = None) -> BuildResult:
    from .sinks import export_parquet, write_duckdb

    col = collect(cfg, base)
    code_sha = code_sha256()
    key = catalog_key(col, code_sha)
    dest = cfg.out_root / key
    if (dest / MARKER).is_file() and not force:
        meta = json.loads((dest / MARKER).read_text())
        logger.info(f"[catalog] {key}: already built at {dest}")
        return BuildResult(key, dest, True, meta.get("counts", {}), meta.get("checks", {}), meta.get("sources", 0))

    built_at = (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds")
    rows, checks = assemble(col, cfg, key, code_sha, built_at)
    check_counts = summary(checks)
    if strict and check_counts["error"]:
        errors = [f"{c['kind']} {c['subject']}: {c['message']}" for c in checks if c["severity"] == "error"]
        raise RuntimeError(f"catalog {key}: {len(errors)} error check(s), nothing written (--strict):\n  "
                           + "\n  ".join(errors[:20]) + ("\n  ..." if len(errors) > 20 else ""))

    cfg.out_root.mkdir(parents=True, exist_ok=True)
    staging = cfg.out_root / f".staging-{key}-{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        counts = write_duckdb(staging / "catalog.duckdb", rows)
        parquet = export_parquet(staging / "catalog.duckdb", staging / "parquet")
        (staging / "checks.json").write_text(json.dumps(checks, indent=2))
        files = {p.relative_to(staging).as_posix(): sha256_file(p)
                 for p in sorted(staging.rglob("*")) if p.is_file()}
        manifest = {"catalog_key": key, "catalog_schema": CATALOG_SCHEMA, "built_at": built_at,
                    "code_sha256": code_sha, "config": cfg.to_dict(), "sources": len(col.sources()),
                    "counts": counts, "checks": check_counts, "parquet": parquet, "files": files}
        tmp = staging / (MARKER + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2))
        os.replace(tmp, staging / MARKER)
        if dest.exists():                       # --force, or a directory left without its marker
            shutil.rmtree(dest)
        os.rename(staging, dest)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return BuildResult(key, dest, False, counts, check_counts, len(col.sources()))
