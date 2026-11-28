from dataclasses import dataclass, asdict
from typing import Optional
import time

@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    compute_cap: str                # 8.9 Ada, 8.6 Ampere, 12.0 Blackwell
    mem_gb: float
    driver: str
    
    
@dataclass(frozen=True)    
class HostProfile:
    hostname: str
    platform: str                    # linux-x86_64
    cpus: int                        # usable by this process, not the node
    mem_gb: Optional[float]     
    gpus: tuple[GPU, ...]
    deadline: Optional[float]   # epoch s; None = no limit
    scheduler: str                   # slurm | none
    tags: frozenset[str] = frozenset()
    disk_free_gb: Optional[float]= None # at the work root (where DFC writes its scratch); None = unknown
    
    def seconds_left(self) -> Optional[float]:
        return None if self.deadline is None else self.deadline - time.time()
    
    def to_dict(self) -> dict:
        d = asdict(self)
        d['tags'] = sorted(self.tags)
        return d

