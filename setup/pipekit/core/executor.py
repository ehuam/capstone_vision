""""
Executor = claim a contract, run its pipeline, report done/failed to ledger.
Nothing else
"""

from pathlib import Path
from typing import Optional

from pipekit.models.contract import ContractRecord, HostInfo, Status
from pipekit.models.settings import HostSettings
from pipekit.models.stage import StageContext

from .ledger import Ledger
from .pipeline import Pipeline, StageFailed

class Executor:
    def __init__(self,
        ledger: Ledger,
        work_root: Path,
        settings: HostSettings
    ):
        self.ledger = ledger
        self.work_root = work_root
        self.settings = settings
        self.host = HostInfo.current()
        
    def work_dir (self, rec: ContractRecord) -> Path:
        return self.work_root / rec.contract.key / f"attempt-{rec.attempts}"
    
    def run_one(self) -> Optional[Status]:
        rec = self.ledger.claim(self.host)
        if rec is None:
            return None
        
        key, contract = rec.contract.key, rec.contract
        work_dir = self.work_dir(rec)
        work_dir.mkdir(parents=True, exist_ok=True)
        ctx = StageContext(contract, work_dir, self.host, self.settings)
        try:
            Pipeline.from_names(contract.stages).run(ctx, contract) # first input is the contract
        except StageFailed as e:
            self.ledger.fail(key, e.stage, str(e))
            return Status.FAILED
        except BaseException as e:
            self.ledger.fail(key, None, f"{e.__class__}: {e}")
            if not isinstance(e, Exception):
                raise
            return Status.FAILED
        self.ledger.complete(key)
        return Status.DONE
    
    def run_all(self, limit: Optional[int] = None) -> dict[str, int]:
        counts: dict[str, int] = dict()
        while limit is None or sum(counts.values()) < limit:
            status = self.run_one()
            if status is None:
                break
            counts[status.value] = counts.get(status.value, 0) + 1
        return counts
        