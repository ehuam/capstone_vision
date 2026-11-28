""""
Executor = claim a contract, run its pipeline, report done/failed to ledger.
Nothing else
"""
import json
import os
import traceback
from pathlib import Path
from typing import Iterable, Optional

from pipekit.core.capabilities import probe
from pipekit.core.logging_config import get_logger
from pipekit.models.contract import Contract, ContractRecord, HostInfo, Status, utc_now
from pipekit.models.settings import HostSettings
from pipekit.models.stage import StageContext

from .ledger import Ledger
from .pipeline import Pipeline, StageFailed

logger = get_logger(None, __name__)

ATTEMPT_SCHEMA = 1

class Executor:
    def __init__(self,
        ledger: Ledger,
        work_root: Path,
        settings: HostSettings,
        tags: Iterable[str] = (),
    ):
        self.ledger = ledger
        self.work_root = work_root
        self.settings = settings
        self.host = HostInfo.current()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.profile = probe(tags, disk_path=work_root)              # what this process can use (cgroups, Slurm, CUDA_VISIBLE_DEVICES)
        
    def eligible(self, c: Contract) -> bool:
        return not c.requires.unmet(self.profile)
    
    def ineligible(self) -> dict[str, list[str]]:
        """
        pending contracts this host may not run, with the reasons
        """
        return {
            r.contract.label or k: why
            for k, r in self.ledger.records().items()
            if r.status is Status.PENDING and (why := r.contract.requires.unmet(self.profile))
        }
        
    def work_dir (self, rec: ContractRecord) -> Path:
        return self.work_root / rec.contract.key / f"attempt-{rec.attempts}"
    
    @staticmethod
    def write_error(work_dir: Path, e: BaseException) -> None:
        """
        full chained traceback next to the telemetry; the ledger only keeps one line.
        """
        (work_dir / "error.txt").write_text("".join(traceback.format_exception(e)))
        
    @staticmethod
    def _report(updated: bool, key: str, attempt: int) -> None:
        if not updated:
            logger.warning(f"{key} attempt {attempt}: superseded (reset/re-claimed); result not recorded")
    
    def _finish(self, work_dir: Path, rec:ContractRecord, status: Status, stage: Optional[str], error: Optional[str]) -> None:
        """
        Attempt .json first (one row per attempt, kept forever),
        then the ledger (latest only.)
        """
        key, attempt = rec.contract.key, rec.attempts
        (work_dir / "attempt.json").write_text(json.dumps({
            "schema": ATTEMPT_SCHEMA,
            "contract_key": key,
            "workflow": rec.contract.workflow,
            "label": rec.contract.label,
            "attempt": attempt,
            "status": status.value,
            "failed_stage": stage,
            "error": error,
            "started_at": rec.started_at,
            "finished_at": utc_now(),
            "bundle_id": os.environ.get("PIPEKIT_BUNDLE_ID"),           # None for local runs
            "host": vars(self.host),
            "profile": self.profile.to_dict(),
            "settings": self.settings.to_dict(),
            "contract": rec.contract.to_dict(),           
        }, indent=2, default=str))
        if status is Status.DONE:
            updated = self.ledger.complete(key, attempt)
        else:
            updated = self.ledger.fail(key, attempt, stage, error or "")
        self._report(updated, key, attempt)
        
    
    def run_one(self) -> Optional[Status]:
        rec = self.ledger.claim(self.host, self.eligible)
        if rec is None:
            return None
        
        contract = rec.contract
        work_dir = self.work_dir(rec)
        work_dir.mkdir(parents=True, exist_ok=True)
        ctx = StageContext(contract, work_dir, self.host, self.settings, self.profile)
        status, stage, error, = Status.FAILED, None, "interrupted"
        try:
            Pipeline.from_names(contract.stages).run(ctx, contract) # first input is the contract
            status, error = Status.DONE, None
        except StageFailed as e:
            stage, error = e.stage, str(e)
            self.write_error(work_dir, e)
        except BaseException as e:
            error = f"{e.__class__.__name__}: {e}"
            self.write_error(work_dir, e)
            if not isinstance(e, Exception):
                raise
            return Status.FAILED
        finally:
            self._finish(work_dir, rec, status, stage, error)
        return status
    
    def run_all(self, limit: Optional[int] = None) -> dict[str, int]:
        counts: dict[str, int] = dict()
        while limit is None or sum(counts.values()) < limit:
            status = self.run_one()
            if status is None:
                break
            counts[status.value] = counts.get(status.value, 0) + 1
        if skipped := self.ineligible():
            reasons = sorted( {w for why in skipped.values() for w in why})
            logger.info(f"{len(skipped)} pending contract(s) not eligible on {self.host.hostname}: {reasons}")
        return counts
        