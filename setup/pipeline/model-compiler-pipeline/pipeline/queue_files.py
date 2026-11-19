"""File-backed job queue for AWS/HPC (no database). States are directories:
   queue/pending/<job_key>.json -> queue/claimed/<job_key>.json -> queue/{done,degraded,failed}/
   A claim is an atomic rename, so two workers can never take the same job."""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Optional

STATES = ("pending", "claimed", "done", "degraded", "failed", "abandoned")


class FileQueue:
    def __init__(self, queue_dir: Path, lease_seconds: int, max_attempts: int = 2):
        self.dir = queue_dir
        self.lease = lease_seconds
        self.max_attempts = max_attempts
        self.worker = f"{socket.gethostname()}:{os.getpid()}"
        for s in STATES:
            (self.dir / s).mkdir(parents=True, exist_ok=True)

    # ---- seeding -----------------------------------------------------------
    def seed(self, jobs_jsonl: Path) -> tuple[int, int]:
        """Idempotent: a job_key already present in ANY state is skipped."""
        existing = {p.stem for s in STATES for p in (self.dir / s).glob("*.json")}
        added = skipped = 0
        for line in jobs_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            spec = json.loads(line)
            if spec["job_key"] in existing:
                skipped += 1
                continue
            self._write(self.dir / "pending" / f'{spec["job_key"]}.json',
                        {"spec": spec, "attempts": 0, "history": []})
            existing.add(spec["job_key"]); added += 1
        return added, skipped

    # ---- claim / lease -----------------------------------------------------
    def reclaim_expired(self) -> int:
        n, now = 0, time.time()
        for p in (self.dir / "claimed").glob("*.json"):
            if now - p.stat().st_mtime > self.lease:
                try:
                    os.rename(p, self.dir / "pending" / p.name); n += 1
                except FileNotFoundError:
                    pass                      # another worker got it first
        return n

    def claim(self) -> Optional[tuple[Path, dict]]:
        self.reclaim_expired()
        for p in sorted((self.dir / "pending").glob("*.json")):
            dst = self.dir / "claimed" / p.name
            try:
                os.rename(p, dst)             # the atomic claim
            except FileNotFoundError:
                continue                      # lost the race, try the next one
            rec = json.loads(dst.read_text())
            rec["attempts"] += 1
            rec["lease_owner"] = self.worker
            self._write(dst, rec)             # also refreshes mtime = lease start
            return dst, rec
        return None

    def heartbeat(self, claimed: Path) -> None:
        os.utime(claimed)                     # mtime is the lease clock

    def finish(self, claimed: Path, rec: dict, outcome: str, attempt_id: str) -> str:
        rec["history"].append({"attempt_id": attempt_id, "outcome": outcome,
                               "worker": self.worker, "ended_at": time.time()})
        rec.pop("lease_owner", None)
        if outcome == "failed" and rec["attempts"] < self.max_attempts:
            state = "pending"                 # automatic retry
        elif outcome == "failed":
            state = "abandoned"
        else:
            state = outcome                   # done | degraded (no auto-retry)
        self._write(claimed, rec)
        os.rename(claimed, self.dir / state / claimed.name)
        return state

    def requeue(self, job_key: str) -> bool:
        """Manual re-run: move from any finished state back to pending."""
        for s in ("done", "degraded", "failed", "abandoned"):
            p = self.dir / s / f"{job_key}.json"
            if p.exists():
                rec = json.loads(p.read_text()); rec["attempts"] = 0
                self._write(p, rec)
                os.rename(p, self.dir / "pending" / p.name)
                return True
        return False

    def status(self) -> dict[str, int]:
        return {s: len(list((self.dir / s).glob("*.json"))) for s in STATES}

    @staticmethod
    def _write(path: Path, obj: dict) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=2))
        os.replace(tmp, path)
