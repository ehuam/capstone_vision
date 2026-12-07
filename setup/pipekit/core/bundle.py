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

Targets are YAML files under pipekit/targets/. A target may `extends: <file>` (relative to its own directory):
the base is loaded first and the target's mappings are merged into it, key by key (lists and values replace).
The edge targets use this: edge_base.yaml holds what every edge shares, edgesim.yaml / upboard.yaml what differs.
runtime.dfc_bin is optional for venv targets (the edge has no DFC); runtime.environment_id, when set, makes
launch.sh refuse a PIPEKIT_PYTHON whose venv is not edge-<environment_id>.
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
CURRENT_IMAGE = Path(pipekit.__file__).resolve().parent.parent / "container" / "current.json"   # setup/container/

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

def _resolve_image(rt: dict, target_name: str) -> dict:
    """
    image: current -> <image_dir>/<name> and image_sha256 from setup/container/current.json.
    A named image with an explicit image_sha256 is used as given (pin an older image).
    """
    if rt.get("kind") != "apptainer" or rt.get("image") != "current":
        return rt
    if "image_dir" not in rt:
        raise ValueError(f"target {target_name}: image: current needs runtime.image_dir")
    if not CURRENT_IMAGE.is_file():
        raise FileNotFoundError(f"{CURRENT_IMAGE} missing: run setup/container/build.sh")
    cur = json.loads(CURRENT_IMAGE.read_text())
    if rt.get("image_sha256") not in (None, cur["sha256"]):
        raise ValueError(f"target {target_name}: image_sha256 set together with image: current")
    return {**rt, "image": f"{str(rt['image_dir']).rstrip('/')}/{cur['name']}",
            "image_sha256": cur["sha256"], "image_ref": "current"}

def _merge(base: dict, over: dict) -> dict:
    """mappings merged key by key, recursively; anything else in `over` replaces the base's value"""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_target_yaml(path: Path, _seen: tuple = ()) -> dict:
    """a target file with its `extends:` chain resolved; `extends` is replaced by the chain of file names"""
    import yaml
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"target extends cycle: {' -> '.join(p.name for p in (*_seen, path))}")
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return {**raw, "extends": [path.name]}
    base = read_target_yaml(path.parent / parent, (*_seen, path))
    chain = base.pop("extends")
    return {**_merge(base, raw), "extends": [*chain, path.name]}


def load_target(path: Path) -> Target:
    raw = read_target_yaml(path)
    for k in ("name", "profile", "runtime", "launch"):
        if k not in raw:
            raise ValueError(f"{path}: target needs {k!r} (after extends)")
    rt = _resolve_image(raw["runtime"], raw["name"])
    raw = {**raw, "runtime": rt}               #  bundle.json records the resolved image and hash     
    p = raw["profile"]
    required = ("python", "dfc_bin") if rt.get("kind", "venv") == "apptainer" else ("python",)
    for k in required:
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
#   PIPEKIT_PYTHON  python that runs pipekit (stdlib only)    DFC_BIN  DFC venv bin dir (unset/empty: no DFC)
#   SCRATCH         local disk for the task (default $TMPDIR or /tmp)
#   RESULTS         where results/<contract_key>/ is written (default <bundle>/results)
#   WRAP            optional command prefix, e.g. "apptainer exec --nv <image>"
set -euo pipefail
BUNDLE=$(cd "$(dirname "$0")" && pwd)
cd "$BUNDLE/src/{pkg_parent}"
exec ${{WRAP:-}} "${{PIPEKIT_PYTHON:?}}" -m pipekit task-run --bundle "$BUNDLE" --index "$1" \\
    --scratch "${{SCRATCH:-${{TMPDIR:-/tmp}}}}" --results "${{RESULTS:-$BUNDLE/results}}" \\
    ${{DFC_BIN:+--dfc-bin "$DFC_BIN"}}
"""
LAUNCH_LOCAL = """#!/usr/bin/env bash
# Local launcher, target {name}: check the bundle, then run {n} task(s), {parallel} at a time.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
export PIPEKIT_PYTHON={python} DFC_BIN={dfc_bin} SCRATCH={scratch}
mkdir -p "$SCRATCH"
{env_check}{wrap_lines}
seq 0 {last} | xargs -P {parallel} -I{{}} bash ./run_one.sh {{}}

"""

LAUNCH_SLURM_SUBMIT = """#!/usr/bin/env bash
# Slurm launcher, target {name}. Run on the login node from anywhere: checks the bundle and the
# image once, then submits {n} task(s) as one array job, at most {max_parallel} at a time.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
{image_hash}
mkdir -p logs results
JOB=$(sbatch --parsable launch.sbatch)
echo "$JOB" > slurm_job_id
echo "submitted array job $JOB ({n} task(s)): squeue -j $JOB   logs: $(pwd)/logs"
"""

LAUNCH_SLURM_SBATCH = """#!/usr/bin/env bash
#SBATCH --job-name=pk-{job_name}
#SBATCH --account={account}
#SBATCH --partition={partition}
#SBATCH --qos={qos}
#SBATCH --time={time}
#SBATCH --gres={gres}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --array=0-{last}%{max_parallel}
#SBATCH --output=logs/%A_%a.out
# One array task = one bundle task. Submitted by launch.sh from the bundle dir.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# this job's end time, for pipekit's timeouts (squeue is not in the image, so read it here)
to_s() {{ local t=$1 d=0 a b c; [[ $t == *-* ]] && {{ d=${{t%%-*}}; t=${{t#*-}}; }}
  IFS=: read -r a b c <<< "$t"; [ -z "${{c:-}}" ] && {{ c=$b; b=$a; a=0; }}
  echo $(( ((10#$d*24 + 10#$a)*60 + 10#$b)*60 + 10#$c )); }}
LEFT=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || true)
if [[ "$LEFT" =~ ^[0-9] ]]; then export PIPEKIT_DEADLINE=$(( $(date +%s) + $(to_s "$LEFT") )); fi

export PIPEKIT_PYTHON={python} DFC_BIN={dfc_bin}
export SCRATCH={scratch}/pipekit-$SLURM_JOB_ID-$SLURM_ARRAY_TASK_ID RESULTS="$SLURM_SUBMIT_DIR/results"
mkdir -p "$SCRATCH"
trap 'rm -rf "$SCRATCH"' EXIT
{wrap_lines}
echo "task $SLURM_ARRAY_TASK_ID on $(hostname) CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}} deadline=${{PIPEKIT_DEADLINE:-none}}"
bash ./run_one.sh "$SLURM_ARRAY_TASK_ID"     # via bash: $HOME may be mounted noexec on compute nodes

"""

IMAGE_HASH = """IMAGE={image}
[ "$(sha256sum "$IMAGE" | cut -d' ' -f1)" = {image_sha256} ] || {{ echo "image sha256 mismatch: $IMAGE" >&2; exit 1; }}
"""

WRAP_SET = """export DFC_ETC="$SCRATCH/dfc_etc"
mkdir -p "$DFC_ETC"
export WRAP="apptainer exec {flags} --bind $DFC_ETC:{dfc_etc_dir} $IMAGE"
"""


def _q(v) -> str:
    return shlex.quote(str(v))


ENV_CHECK = """case "$("$PIPEKIT_PYTHON" -c 'import sys; print(sys.prefix)')" in
  *-{env_id}) ;;
  *) echo "PIPEKIT_PYTHON is not the edge-{env_id} environment this bundle was built for" >&2; exit 1 ;;
esac
"""


def _env_check(target: Target) -> str:
    env_id = target.runtime.get("environment_id")
    return ENV_CHECK.format(env_id=env_id) if env_id else ""


def _image_hash(target: Target) -> str:
    rt = target.runtime
    if rt.get("kind", "venv") != "apptainer":
        return ""
    for k in ("image", "image_sha256"):
        if k not in rt:
            raise ValueError(f"target {target.name}: runtime.{k} is required for kind apptainer")
    return IMAGE_HASH.format(image=_q(rt["image"]), image_sha256=_q(rt["image_sha256"]))


def _wrap_lines(target: Target, check_image: bool) -> str:
    """
    shell lines that make run_one.sh run pipekit inside the target's runtime ("" for a plain venv).
    check_image=False: only set IMAGE (the hash was checked once at submit time).
    """
    rt = target.runtime
    kind = rt.get("kind", "venv")
    if kind == "venv":
        return ""
    if kind != "apptainer":
        raise ValueError(f"target {target.name}: unknown runtime kind {kind!r}")
    head = _image_hash(target) if check_image else f"IMAGE={_q(rt['image'])}\n"
    return head + WRAP_SET.format(
        flags=" ".join(rt.get("flags", [])),
        dfc_etc_dir=(Path(rt["dfc_bin"]).parent / "etc" / "hailo" / "dfc").as_posix(),
    )


def _render(bdir: Path, target: Target, src: dict, n: int, bundle_id: str) -> None:
    (bdir / "run_one.sh").write_text(RUN_ONE.format(pkg_parent=Path(src["path"]).parent.as_posix()))
    L, rt, kind = target.launch, target.runtime, target.launch["kind"]
    if kind == "local":
        files = {"launch.sh": LAUNCH_LOCAL.format(
            name=target.name, n=n, last=n - 1, parallel=int(L.get("parallel", 1)),
            python=_q(rt["python"]), dfc_bin=_q(rt.get("dfc_bin") or ""), scratch=_q(L.get("scratch", "/tmp")),
            env_check=_env_check(target), wrap_lines=_wrap_lines(target, check_image=True),
        )}
    elif kind == "slurm":
        missing = [k for k in ("account", "partition", "qos", "time", "gres", "cpus", "mem") if k not in L]
        if missing:
            raise ValueError(f"target {target.name}: launch.{missing} required for kind slurm")
        max_parallel = int(L.get("max_parallel", n))
        files = {
            "launch.sh": LAUNCH_SLURM_SUBMIT.format(
                name=target.name, n=n, max_parallel=max_parallel, image_hash=_image_hash(target)),
            "launch.sbatch": LAUNCH_SLURM_SBATCH.format(
                job_name=bundle_id[-6:], account=L["account"], partition=L["partition"], qos=L["qos"],
                time=L["time"], gres=L["gres"], cpus=int(L["cpus"]), mem=L["mem"],
                last=n - 1, max_parallel=max_parallel,
                python=_q(rt["python"]), dfc_bin=_q(rt.get("dfc_bin") or ""), scratch=_q(L.get("scratch", "/tmp")),
                wrap_lines=_wrap_lines(target, check_image=False)),
        }
    else:
        raise ValueError(f"target {target.name}: unknown launch kind {kind!r}")
    for name, text in files.items():
        (bdir / name).write_text(text)
        (bdir / name).chmod(0o755)
    (bdir / "run_one.sh").chmod(0o755)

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
        _render(staging, target, src, len(tasks), bundle_id)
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