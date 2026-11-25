""""
Executor = claim a contract, run its pipeline, report done/failed to ledger.
Nothing else
"""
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
        self.profile = probe(tags)              # what this process can use (cgroups, Slurm, CUDA_VISIBLE_DEVICES)
        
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
    
    
    def run_one(self) -> Optional[Status]:
        rec = self.ledger.claim(self.host)
        if rec is None:
            return None
        
        key, contract, attempt = rec.contract.key, rec.contract, rec.attempts
        work_dir = self.work_dir(rec)
        work_dir.mkdir(parents=True, exist_ok=True)
        ctx = StageContext(contract, work_dir, self.host, self.settings)
        try:
            Pipeline.from_names(contract.stages).run(ctx, contract) # first input is the contract
        except StageFailed as e:
            self.write_error(work_dir, e)
            self._report(self.ledger.fail(key, attempt, e.stage, str(e)), key, attempt)
            return Status.FAILED
        except BaseException as e:
            self.write_error(work_dir, e)
            self._report(self.ledger.fail(key, attempt, None, f"{e.__class__.__name__}: {e}"), key, attempt)
            if not isinstance(e, Exception):
                raise
            return Status.FAILED
        self._report(self.ledger.complete(key, attempt), key, attempt)
        return Status.DONE
    
    def run_all(self, limit: Optional[int] = None) -> dict[str, int]:
        counts: dict[str, int] = dict()
        while limit is None or sum(counts.values()) < limit:
            status = self.run_one()
            if status is None:
                break
            counts[status.value] = counts.get(status.value, 0) + 1
        return counts
        