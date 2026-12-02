"""
Ledger module for the pipekit.
WARNING: local file systems only. not reliable across NFS/SMB network mounts.

Ledger = one JSON file;
contract key -> status + host details.

Read-modify-write under an exclusive lock, then atomic replace.
"""
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from pipekit.models.contract import Contract, ContractRecord, HostInfo, Status, utc_now

class Ledger:
    def __init__(self, path: Path):
        self.path = path
        self.lock_path = path.with_suffix(path.suffix + ".lock")
        
    @contextmanager
    def _locked(self) -> Iterator[dict[str, ContractRecord]]:
        """
        Yields the records; whatever is in the dictionary on exit is written back.
        An exception inside the block skips the write.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            records = self._read()
            yield records
            tmp = self.path.with_suffix(".tmp")
            with tmp.open("w") as f:
                json.dump({k: r.to_dict() for k,r in records.items()}, f, indent=2) # send buffered data to the OS
                f.flush() # flush the OS buffer to storage
                os.fsync(f.fileno()) # data on disk before the rename makes it visible
            os.replace(tmp, self.path)
            
    def _read(self) -> dict[str, ContractRecord]:
        if not self.path.exists():
            return dict()
        raw = json.loads(self.path.read_text())
        records = {k: ContractRecord.from_dict(v) for k, v in raw.items()}
        if bad := [k for k, r in records.items() if r.contract.key != k]:
            raise ValueError(
                f"{self.path}: {len(bad)} entr(y/ies) whose key no longer matches the contract, e.g. {bad[0]} "
                f"-> {records[bad[0]].contract.key}. The params were changed outside pipekit "
                f"(jq rewrites numbers such as 0.0 -> 0). Rebuild the ledger with pipekit or Python."
            )
        return records    
        
    def add(self, contracts: Iterable[Contract]) -> tuple[int, int]:
        """
        an existing key in the ledger is left alone.
        """
        added = skipped = 0
        with self._locked() as records:
            for c in contracts:
                if c.key in records:
                    skipped += 1
                else:
                    records[c.key] = ContractRecord(c)
                    added += 1
        return added, skipped
    
    @staticmethod
    def _start(rec: ContractRecord, host: HostInfo) -> None:
        rec.status, rec.host, rec.started_at = Status.RUNNING, host, utc_now()
        rec.attempts += 1
        rec.finished_at = rec.failed_stage = rec.error = None
    
    def claim(
            self,
            host: HostInfo,
            eligible: Optional[Callable[[Contract], bool]] = None
    ) -> Optional[ContractRecord]:
        """
        first pending contract that 'eligible' accepts (None = any)
        """
        with self._locked() as records:
            for rec in records.values():
                if rec.status is Status.PENDING and (eligible is None or eligible(rec.contract)):
                    self._start(rec, host)
                    return rec
        return None
    
    def mark_bundled(self, keys: Iterable[str], bundle_id: str) -> dict[str, int]:
        """
        Hand pending contracts to a bundle: running, owned by host 'bundle:<id>'.
        Returns key -> attempt number; ingest must present the same number to adopt().
        keys that are missing or no longer pending are left out of the result.
        """
        host = HostInfo(f"bundle:{bundle_id}", 0, "", "")
        out: dict[str, int] = {}
        with self._locked() as records:
            for k in keys:
                r = records.get(k)
                if r is not None and r.status is Status.PENDING:
                    self._start(r, host)
                    out[k] = r.attempts
        return out

    def adopt(
            self,
            key: str,
            attempt: int,
            status: Status,
            host: HostInfo,
            started_at: Optional[str],
            finished_at: Optional[str],
            failed_stage: Optional[str] = None,
            error: Optional[str] = None,
            before: Optional[Callable[[], None]] = None
    ) -> bool:
        """
        record the outcome of an attempt that ran elsewhere (a bundle).
        false if the contract was reset or reclaimed since it was bundled.
        before: runs under the lock, only if this attempt still owns the contract (e.g. install files).
                If it raises, nothing is written and the contract stays running.
        """
        if status not in (Status.DONE, Status.FAILED):
            raise ValueError(f"adopt needs done or failed, got {status.value}")
        with self._locked() as records:
            r = records.get(key)
            if r is None or not self._owns(r, attempt):
                return False
            if before is not None:
                before()
            r.status, r.host = status, host
            r.started_at, r.finished_at = started_at, finished_at
            r.failed_stage, r.error = failed_stage, error
            return True
        


    @staticmethod
    def _owns(r:ContractRecord, attempt: int) -> bool:
        """
        True if this attempt is still the live one (not reset or reclaimed).
        """
        return r.status is Status.RUNNING and r.attempts == attempt
    
    def complete(self, key: str, attempt: int) -> bool:
        with self._locked() as records:
            r = records[key]
            if not self._owns(r, attempt):
                return False
            r.status, r.finished_at = Status.DONE, utc_now()
            return True
        
    def fail(self, key:str, attempt:int, stage: Optional[str], error: str) -> bool:
        with self._locked() as records:
            r = records[key]
            if not self._owns(r, attempt):
                return False
            r.status, r.finished_at, r.failed_stage, r.error = Status.FAILED, utc_now(), stage, error
            return True
    
    
    def release(self, key: str, attempt: int, before: Optional[Callable[[], None]] = None) -> bool:
            """
            A bundled attempt that never ran (the target host could not run it): back to pending.
            The attempt number stays used; the next bundle or claim gets attempt + 1.
            """
            with self._locked() as records:
                r = records.get(key)
                if r is None or not self._owns(r, attempt):
                    return False
                if before is not None:
                    before()
                r.status, r.host, r.started_at = Status.PENDING, None, None
                return True    
    
    def reset(self, statuses: Iterable[Status], keys: Iterable[str]= tuple()) -> int:
        """
        Send contracts in the given statuses back to pending; with keys, only those contracts.
        A key that is not in the ledger, or not in one of the statuses, is an error (nothing is reset).
        """
        wanted, keys, n = set(statuses), set(keys), 0
        with self._locked() as records:
            if keys:
                bad = {k: (records[k].status.value if k in records else "missing") for k in keys
                       if k not in records or records[k].status not in wanted}
                if bad:
                    raise ValueError(f"reset: not resettable with --status {sorted(s.value for s in wanted)}: {bad}")
            
            for r in records.values():
                if r.status in wanted and (not keys or r.contract.key in keys):
                    r.status = Status.PENDING
                    n += 1
        return n
    
    def records(self) -> dict[str, ContractRecord]:
        return self._read()
    
    def summary(self) -> dict[str, int]:
        counts = {s.value: 0 for s in Status}
        for r in self._read().values():
            counts[r.status.value] += 1
        return counts