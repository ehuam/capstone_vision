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
from typing import Iterable, Iterator, Optional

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
        return {
            k: ContractRecord.from_dict(v) for k, v in raw.items()
        }
        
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
    
    def claim(self, host: HostInfo) -> Optional[ContractRecord]:
        with self._locked() as records:
            for rec in records.values():
                if rec.status is Status.PENDING:
                    rec.status, rec.host, rec.started_at = Status.RUNNING, host, utc_now()
                    rec.attempts += 1
                    rec.finished_at = rec.failed_stage = rec.error = None
                    return rec
        return None
    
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
    
    def reset(self, statuses: Iterable[Status]) -> int:
        """
        Send contracts in the given statuses back to pending.
        """
        wanted, n = set(statuses), 0
        with self._locked() as records:
            for r in records.values():
                if r.status in wanted:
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