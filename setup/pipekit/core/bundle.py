"""
Bundle = everything one batch of contracts needs to run on another host (HPC, AWS, or locally).

<out>/<bundle_id>/
  bundle.json               schema, id, target (as declared), git source, source ledger, tasks
  SHA256SUMS                every file except itself and results/   (sha256sum -c compatible)
  tasks/NNNN/task.json      contract key, label, workflow, attempt, inputs (ARTIFACT_ROOT-relative)
  tasks/NNNN/ledger.json    private one-contract ledger: pending, attempts = N-1 (remote claim -> attempt N)
  data/<rel>                inputs, hardlinked from ARTIFACT_ROOT when on the same filesystem
  src/<repo path>/pipekit   git archive HEAD
  run_one.sh                the same on every target
  launch.sh                 rendered from the target's launch block

Selection: pending contracts whose `requires` the target's declared profile meets.
"""
import io
import json
import os
import shlex
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

import pipekit
from pipekit.core.hashing import sha256_file, sha256_json
from pipekit.core.ledger import Ledger
from pipekit.core.logging_config import get_logger
from pipekit.core.outputs import place
from pipekit.models.contract import Contract, ContractRecord, HostInfo, Status, utc_now
from pipekit.models.host import GPU, HostProfile

logger = get_logger(None, __name__)

BUNDLE_SCHEMA = 1

# workflow -> function(contract, artifact_root) -> ARTIFACT_ROOT-relative input files
InputsFn = Callable[[Contract, Path], list[str]]
INPUT_RESOLVERS: dict[str, InputsFn] = {}


def register_inputs(workflow: str):
    def deco(fn: InputsFn) -> InputsFn:
        INPUT_RESOLVERS[workflow] = fn
        return fn
    return deco


# ---------- target profiles ----------
@dataclass(frozen=True)
class Target:
    name: str
    profile: HostProfile               # declared, used only to select contracts
    runtime: dict                      # python, dfc_bin (+ image etc. for apptainer)
    launch: dict                       # kind, parallel, scratch, ...
    raw: dict


def load_target(path: Path) -> Target:
    import yaml
    raw = yaml.safe_load(path.read_text())
    p, rt = raw["profile"], raw["runtime"]
    for k in ("python", "dfc_bin"):
        if k not in rt:
            raise ValueError(f"{path}: runtime.{k} is required")
    gpus = tuple(GPU(i, g["name"], str(g["compute_cap"]), float(g["mem_gb"]), str(g.get("driver", "")))
                 for i, g in enumerate(p.get("gpus", [])))
    profile = HostProfile(
        hostname=f"target:{raw['name']}",
        platform=p.get("platform", "linux-x86_64"),
        cpus=int(p["cpus"]),
        mem_gb=float(p["mem_gb"]),
        gpus=gpus,
        deadline=None,
        scheduler=raw["launch"]["kind"],
        tags=frozenset(p.get("tags", [])),
        disk_free_gb=float(p["disk_gb"]) if "disk_gb" in p else None,
    )
    return Target(raw["name"], profile, rt, raw["launch"], raw)


# ---------- integrity ----------
def write_sha256sums(root: Path, exclude_top: Iterable[str] = ("SHA256SUMS", "results")) -> int:
    skip, lines = set(exclude_top), []
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root)
        if rel.parts[0] in skip or not f.is_file():
            continue
        lines.append(f"{sha256_file(f)}  {rel.as_posix()}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return len(lines)


def verify_sha256sums(root: Path) -> list[str]:
    """
    relative paths that are missing or differ; [] = all good
    """
    bad = []
    for line in (root / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        f = root / rel
        if not f.is_file() or sha256_file(f) != digest:
            bad.append(rel)
    return bad


# ---------- source snapshot ----------
def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def source_snapshot(allow_dirty: bool) -> dict:
    pkg = Path(pipekit.__file__).resolve().parent
    top = Path(_git(pkg, "rev-parse", "--show-toplevel"))
    dirty = bool(_git(top, "status", "--porcelain", "--untracked-files=no"))
    if dirty and not allow_dirty:
        raise RuntimeError("tracked files have uncommitted changes; commit first "
                           "(the bundle ships git HEAD, not the working tree) or pass --allow-dirty")
    return {
        "top": top,
        "path": str(pkg.relative_to(top)),             # e.g. setup/pipekit
        "commit": _git(top, "rev-parse", "HEAD"),
        "branch": _git(top, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": dirty,
    }


def _archive(top: Path, rel: str, dest: Path) -> None:
    tar = subprocess.run(["git", "-C", str(top), "archive", "--format=tar", "HEAD", rel],
                         capture_output=True, check=True).stdout
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        tf.extractall(dest)                            # our own repo's HEAD


# ---------- scripts ----------
RUN_ONE = """#!/usr/bin/env bash
# Run task <index> of this bundle. The same on every target; the launcher sets:
#   PIPEKIT_PYTHON  python that runs pipekit (stdlib only)    DFC_BIN  DFC venv bin dir
#   SCRATCH         local disk for the task (default $TMPDIR or /tmp)
#   RESULTS         where results/<contract_key>/ is written (default <bundle>/results)
#   WRAP            optional command prefix, e.g. "apptainer exec --nv <image>"
set -euo pipefail
BUNDLE=$(cd "$(dirname "$0")" && pwd)
cd "$BUNDLE/src/{pkg_parent}"
exec ${{WRAP:-}} "${{PIPEKIT_PYTHON:?}}" -m pipekit task-run --bundle "$BUNDLE" --index "$1" \\
    --scratch "${{SCRATCH:-${{TMPDIR:-/tmp}}}}" --results "${{RESULTS:-$BUNDLE/results}}" \\
    --dfc-bin "${{DFC_BIN:?}}"
"""
LAUNCH_LOCAL = """#!/usr/bin/env bash
# Local launcher, target {name}: check the bundle, then run {n} task(s), {parallel} at a time.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
export PIPEKIT_PYTHON={python} DFC_BIN={dfc_bin} SCRATCH={scratch}
mkdir -p "$SCRATCH"
{wrap_lines}
seq 0 {last} | xargs -P {parallel} -I{{}} ./run_one.sh {{}}
"""

# apptainer runtime: check the image hash, give DFC a writable dir for its global logs, set WRAP
IMAGE_CHECK = """IMAGE={image}
[ "$(sha256sum "$IMAGE" | cut -d' ' -f1)" = {image_sha256} ] || {{ echo "image sha256 mismatch: $IMAGE" >&2; exit 1; }}
export DFC_ETC="$SCRATCH/dfc_etc"
mkdir -p "$DFC_ETC"
export WRAP="apptainer exec {flags} --bind $DFC_ETC:{dfc_etc_dir} $IMAGE"
"""


def _wrap_lines(target: Target) -> str:
    """
    shell lines that make run_one.sh run pipekit inside the target's runtime ("" for a plain venv)
    """
    rt = target.runtime
    kind = rt.get("kind", "venv")
    if kind == "venv":
        return ""
    if kind == "apptainer":
        for k in ("image", "image_sha256"):
            if k not in rt:
                raise ValueError(f"target {target.name}: runtime.{k} is required for kind apptainer")
        return IMAGE_CHECK.format(
            image=shlex.quote(str(rt["image"])),
            image_sha256=shlex.quote(str(rt["image_sha256"])),
            flags=" ".join(rt.get("flags", [])),
            dfc_etc_dir=(Path(rt["dfc_bin"]).parent / "etc" / "hailo" / "dfc").as_posix(),
        )
    raise ValueError(f"target {target.name}: unknown runtime kind {kind!r}")


def _render(bdir: Path, target: Target, src: dict, n: int) -> None:
    (bdir / "run_one.sh").write_text(RUN_ONE.format(pkg_parent=Path(src["path"]).parent.as_posix()))
    kind = target.launch["kind"]
    if kind == "local":
        text = LAUNCH_LOCAL.format(
            name=target.name, n=n, last=n - 1, parallel=int(target.launch.get("parallel", 1)),
            python=shlex.quote(str(target.runtime["python"])),
            dfc_bin=shlex.quote(str(target.runtime["dfc_bin"])),
            scratch=shlex.quote(str(target.launch.get("scratch", "/tmp"))),
            wrap_lines=_wrap_lines(target),
        )
    else:
        raise NotImplementedError(f"launch kind {kind!r}: the slurm launcher comes with step 5")
    (bdir / "launch.sh").write_text(text)
    for f in ("run_one.sh", "launch.sh"):
        (bdir / f).chmod(0o755)


# ---------- build ----------
def build_bundle(
    ledger: Ledger,
    target: Target,
    artifact_root: Path,
    out_root: Path,
    limit: Optional[int] = None,
    labels: Iterable[str] = (),
    allow_dirty: bool = False,
) -> Path:
    src = source_snapshot(allow_dirty)
    wanted = set(labels)
    picked: list[Contract] = []
    skipped: dict[str, list[str]] = {}
    for key, r in ledger.records().items():
        c = r.contract
        if r.status is not Status.PENDING or (wanted and c.label not in wanted):
            continue
        if c.workflow not in INPUT_RESOLVERS:
            skipped[c.label or key] = [f"workflow {c.workflow!r} cannot be bundled"]
        elif why := c.requires.unmet(target.profile):
            skipped[c.label or key] = why
        else:
            picked.append(c)
            if limit and len(picked) >= limit:
                break
    if skipped:
        logger.info(f"[BUNDLE] not for target {target.name}: {skipped}")
    if not picked:
        raise RuntimeError(f"nothing pending that target {target.name} can run")

    inputs = {c.key: INPUT_RESOLVERS[c.workflow](c, artifact_root) for c in picked}
    missing = sorted({r for rels in inputs.values() for r in rels if not (artifact_root / r).is_file()})
    if missing:
        raise FileNotFoundError(f"inputs missing under {artifact_root}: {missing[:5]}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bundle_id = f"{target.name}-{stamp}-{sha256_json(sorted(inputs))[:6]}"
    bdir, staging = out_root / bundle_id, out_root / f".staging-{bundle_id}"
    staging.mkdir(parents=True)
    marked: dict[str, int] = {}
    try:
        for rel in sorted({r for rels in inputs.values() for r in rels}):
            dst = staging / "data" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            place(artifact_root / rel, dst)
        _archive(src["top"], src["path"], staging / "src")

        marked = ledger.mark_bundled([c.key for c in picked], bundle_id)     # contracts now `running`
        tasks = []
        for c in picked:
            if c.key not in marked:                                          # claimed elsewhere meanwhile
                continue
            i = len(tasks)
            tdir = staging / "tasks" / f"{i:04d}"
            tdir.mkdir(parents=True)
            task = {"index": i, "contract_key": c.key, "label": c.label, "workflow": c.workflow,
                    "attempt": marked[c.key], "inputs": inputs[c.key]}
            (tdir / "task.json").write_text(json.dumps(task, indent=2))
            private = ContractRecord(c, attempts=marked[c.key] - 1)
            (tdir / "ledger.json").write_text(json.dumps({c.key: private.to_dict()}, indent=2))
            tasks.append({k: task[k] for k in ("index", "contract_key", "label", "workflow", "attempt")})

        if not tasks:
            raise RuntimeError("every selected contract was claimed or bundled elsewhere before marking; "
                               "nothing to publish")
        dropped = set(inputs) - set(marked)
        if dropped:                                    # inputs only those contracts needed
            needed = {r for k, rels in inputs.items() if k in marked for r in rels}
            for rel in {r for k in dropped for r in inputs[k]} - needed:
                (staging / "data" / rel).unlink(missing_ok=True)
            logger.warning(f"[BUNDLE] {len(dropped)} selected contract(s) were no longer pending; left out")

        (staging / "bundle.json").write_text(json.dumps({
            "schema": BUNDLE_SCHEMA,
            "bundle_id": bundle_id,
            "created_at": utc_now(),
            "created_on": vars(HostInfo.current()),
            "target": target.raw,
            "source": {k: src[k] for k in ("path", "commit", "branch", "dirty")},
            "ledger": str(ledger.path),
            "tasks": tasks,
        }, indent=2))
        _render(staging, target, src, len(tasks))
        write_sha256sums(staging)
        os.rename(staging, bdir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if marked:
            logger.error(f"[BUNDLE] {len(marked)} contract(s) left `running` for {bundle_id}; "
                         f"`pipekit reset --status running` returns them")
        raise
    logger.info(f"[BUNDLE] {bundle_id}: {len(tasks)} task(s) -> {bdir}")
    return bdir