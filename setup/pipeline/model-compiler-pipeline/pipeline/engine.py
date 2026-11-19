"""Per-job state machine: SETUP -> steps... -> TEARDOWN.
Sequential (critical path): the backend steps, then the TEARDOWN barrier.
Concurrent (off the critical path): event/metric writes, toolchain snapshot,
artifact hashing, lease heartbeat."""
from __future__ import annotations

import json
import platform
import socket
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pipeline.backends import BACKENDS
from pipeline.layout import RunLayout
from pipeline.profile import HostProfile
from pipeline.queue_files import FileQueue
from pipeline.recorder import AsyncSink, Heartbeat, hash_files, make_recorder, sha256_file

now = lambda: datetime.now(timezone.utc).isoformat()


@contextmanager
def attempt_context(spec: dict, attempt_no: int, layout: RunLayout, profile: HostProfile,
                    experiment: dict, pool: ThreadPoolExecutor):
    """SETUP on enter, TEARDOWN on exit (always). Yields a mutable `att` dict."""
    attempt_id = str(uuid.uuid4())
    staging = layout.attempt_staging(spec["job_key"], attempt_id)
    staging.mkdir(parents=True)
    sink = AsyncSink(staging)
    record, metric = make_recorder(sink, attempt_id)
    backend = BACKENDS[spec["backend"]]
    att = {"attempt_id": attempt_id, "job_key": spec["job_key"], "attempt_no": attempt_no,
           "host": socket.gethostname(), "site": profile.site, "started_at": now(),
           "outcome": "done", "failed_step": None, "error": None,
           "requested_opt_level": spec["opt_level"], "effective_opt_level": spec["opt_level"],
           "platform": platform.platform(), "schema_version": 1,
           "staging": staging, "record": record, "metric": metric, "outputs": []}

    # ---- SETUP -------------------------------------------------------------
    (staging / "experiment.json").write_text(json.dumps(experiment, indent=2))
    (staging / "job.json").write_text(json.dumps(spec, indent=2, sort_keys=True))
    toolchain_f = pool.submit(backend.toolchain, profile)       # async: runs during FETCH/PARSE
    errs = backend.preflight(profile)
    record("SETUP", "failed" if errs else "ok", errors=errs)
    if errs:
        att.update(outcome="failed", failed_step="SETUP", error="; ".join(errs))
    interrupted = None
    try:
        yield att
    except Exception as e:                                      # crash inside a step
        att.update(outcome="failed", error=f"{e.__class__.__name__}: {e}")
        record(att["failed_step"] or "ENGINE", "failed", traceback=traceback.format_exc())
    except BaseException as e:                                  # Ctrl-C / SystemExit
        att.update(outcome="failed", error=f"interrupted: {e.__class__.__name__}")
        record(att["failed_step"] or "ENGINE", "interrupted")
        interrupted = e
    finally:
        # ---- TEARDOWN (barrier: everything below must finish before _COMPLETE)
        att["ended_at"] = now()
        try:
            att["toolchain"] = toolchain_f.result(timeout=300)
        except Exception as e:
            att["toolchain"] = {"error": repr(e)}
        for row in hash_files(staging, att["outputs"]):         # parallel hashing
            sink.put("artifacts", {"attempt_id": attempt_id, **row})
        record("TEARDOWN", "ok", outcome=att["outcome"])
        sink.close()                                            # drain async writes
        public = {k: v for k, v in att.items()
                  if k not in ("staging", "record", "metric", "outputs")}
        (staging / "attempt.json").write_text(json.dumps(public, indent=2, default=str))
        sums = [f"{sha256_file(p)}  {p.relative_to(staging)}"
                for p in sorted(staging.rglob("*")) if p.is_file()]
        (staging / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        (staging / "_COMPLETE").write_text(now() + "\n")        # written last
        att["bundle"] = layout.promote(spec["job_key"], attempt_id)
    if interrupted is not None:
        raise interrupted                                       # job stays claimed until lease expiry


def run_steps(att: dict, spec: dict, profile: HostProfile) -> None:
    if att["outcome"] == "failed":                              # SETUP already failed
        return
    steps = BACKENDS[spec["backend"]].build_steps(spec, profile, att["metric"], att["attempt_id"])
    for name, step in steps:
        att["failed_step"] = name                               # if it raises, we know where
        att["record"](name, "started")
        res = step(att["staging"])
        att["outputs"] += [p for p in res.outputs if p]
        att["record"](name, res.status, **res.facts)
        if res.facts.get("effective_opt_level") is not None:
            att["effective_opt_level"] = res.facts["effective_opt_level"]
        if res.status == "failed":
            att.update(outcome="failed", error=res.facts.get("error"),
                       failed_step=res.facts.get("worker_failed_step") or name)
            return
        if res.status == "degraded":
            att["outcome"] = "degraded"                         # keep going, flag it
    att["failed_step"] = None


def work(queue: FileQueue, layout: RunLayout, profile: HostProfile,
         max_jobs: Optional[int] = None, log=print) -> dict[str, int]:
    experiment = json.loads((layout.exp_dir / "experiment.json").read_text())
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="bg") as pool:
        while max_jobs is None or sum(counts.values()) < max_jobs:
            claim = queue.claim()
            if claim is None:
                break
            claimed_path, rec = claim
            spec = rec["spec"]
            log(f"[CLAIM] {spec['job_id']} ({spec['job_key']}) attempt {rec['attempts']}")
            with Heartbeat(lambda: queue.heartbeat(claimed_path), profile.lease_seconds / 4):
                with attempt_context(spec, rec["attempts"], layout, profile,
                                     experiment, pool) as att:
                    run_steps(att, spec, profile)
            state = queue.finish(claimed_path, rec, att["outcome"], att["attempt_id"])
            counts[att["outcome"]] = counts.get(att["outcome"], 0) + 1
            log(f"[{att['outcome'].upper():8}] {spec['job_id']} -> queue/{state} "
                f"| bundle {att['bundle'].relative_to(layout.root)}")
    return counts
