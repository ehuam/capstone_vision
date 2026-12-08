"""
task-run: run one bundled contract on this host and export its result.
Runs under the target's python (stdlib only; in a container: the DFC venv python; on the edge: the edge venv,
with no DFC, so dfc_bin is None).

results/<contract_key>/
  task_result.json   status (done | failed | ineligible), attempt, host, profile, outputs
  work/              the attempt dir; when it produced records, files already in them are left out,
                     when it failed, everything is kept (optimized.har etc. exist nowhere else)

  data/<rel>         record dirs listed in outputs.json
  SHA256SUMS
  DONE               written last; the dir is renamed from <key>.partial only after it
"""
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from pipekit.core.bundle import write_sha256sums
from pipekit.core.executor import Executor
from pipekit.core.ledger import Ledger
from pipekit.core.outputs import place, read_outputs
from pipekit.models.contract import Status, utc_now
from pipekit.models.settings import HostSettings

TASK_RESULT_SCHEMA = 1
IN_RECORD = ("optimized.har", "probe_outputs.npz", "*.hef", "*_compiled.har",   # not copied twice
            "timings_*.npz", "probe_cut.npz", "keypoints_probe.npz",          # bench
             "keypoints_clip.npz")             



def _export(results: Path, key: str, work: Path, data: Path, result: dict) -> Path:
    results.mkdir(parents=True, exist_ok=True)
    final, part = results / key, results / f"{key}.partial"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    outputs: list[str] = []
    attempt_dir = work / "work" / key / f"attempt-{result['attempt']}"
    if attempt_dir.exists():
        outputs = read_outputs(attempt_dir)
        skip = shutil.ignore_patterns(*IN_RECORD) if outputs else None
        shutil.copytree(attempt_dir, part / "work", ignore=skip)
        for rel in outputs:
            shutil.copytree(data / rel, part / "data" / rel)
    result["outputs"] = outputs
    (part / "task_result.json").write_text(json.dumps(result, indent=2, default=str))
    write_sha256sums(part, exclude_top=("SHA256SUMS", "DONE"))
    (part / "DONE").write_text(utc_now() + "\n")
    shutil.rmtree(final, ignore_errors=True)
    os.rename(part, final)
    return final


def task_run(bundle: Path, index: int, scratch: Path, results: Path, dfc_bin: Optional[Path] = None) -> dict:
    meta = json.loads((bundle / "bundle.json").read_text())
    tdir = bundle / "tasks" / f"{index:04d}"
    task = json.loads((tdir / "task.json").read_text())
    key, attempt = task["contract_key"], task["attempt"]
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"pipekit-{index:04d}-", dir=scratch))
    started = utc_now()
    try:
        data = work / "data"
        for rel in task["inputs"]:
            dst = data / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            place(bundle / "data" / rel, dst)
        ledger_path = work / "ledger.json"
        shutil.copy2(tdir / "ledger.json", ledger_path)

        os.environ["PIPEKIT_BUNDLE_ID"] = meta["bundle_id"]          # into attempt.json and the records
        settings = HostSettings(artifact_root=data, model_cache=work / "models", dfc_bin=dfc_bin)
        ex = Executor(Ledger(ledger_path), work / "work", settings,
                      tags=meta["target"]["profile"].get("tags", []))
        ex.run_all(limit=1)

        rec = Ledger(ledger_path).records()[key]
        if rec.status is Status.PENDING:                              # this host could not run it
            status, reasons = "ineligible", rec.contract.requires.unmet(ex.profile)
        else:
            status, reasons = rec.status.value, []
            if rec.attempts != attempt:
                raise RuntimeError(f"private ledger attempt {rec.attempts} != bundled attempt {attempt}")
        result = {
            "schema": TASK_RESULT_SCHEMA,
            "bundle_id": meta["bundle_id"],
            "index": index,
            "contract_key": key,
            "label": task["label"],
            "attempt": attempt,
            "status": status,
            "failed_stage": rec.failed_stage,
            "error": rec.error,
            "ineligible": reasons,
            "started_at": rec.started_at or started,
            "finished_at": rec.finished_at or utc_now(),
            "host": vars(rec.host) if rec.host else vars(ex.host),
            "profile": ex.profile.to_dict(),
        }
        _export(results, key, work, data, result)
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)
