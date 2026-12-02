"""
Contract Family: the unit of work and its ledger entry.
"""
from __future__ import annotations
import hashlib
import json
import os
import platform
import socket
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from .requirements import Requirements

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

class Status(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    
@dataclass(frozen=True)
class Contract:
    """
    What must run, in what order and with its parameters.
    No host paths here.
    """
    workflow: str               # who made the contract
    stages: tuple[str, ...]     # Stage.name values, run strictly in this order
    params: dict[str, Any]      # read by stages; never host specific
    label: str = ""             # easy to read file name; e.g. "rtmw_l_384x288"
    requires: Requirements = field(default_factory=Requirements) # where it may run; NOT in key
    tag: str = ""               # experiment name from the YAML (e.g. "E2 dw16"); informational only, not in key
    
    @property
    def key(self) -> str:
        """
        unique key for this contract hashed from content
        """
        body = json.dumps(
            {
                "workflow": self.workflow,
                "stages": list(self.stages),
                "params": self.params
            },
            sort_keys=True,
            separators=(",",":"))
        return hashlib.sha256(body.encode()).hexdigest()[:16] # 16 hex chars = 64 bits
    
    def to_dict(self) -> dict:
        return {
            "workflow": self.workflow,
            "stages": list(self.stages),
            "params": self.params,
            "label": self.label,
            "tag": self.tag,
            "requires": self.requires.to_dict()
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> Contract:
        return cls(
            d["workflow"],
            tuple(d["stages"]),
            d["params"],
            d.get("label", ""),
            Requirements.from_dict(d.get("requires", {})),
            d.get("tag", "")
        )
    
@dataclass(frozen=True)
class HostInfo:
    """
    Collect host information for the ledger entry.
    """
    hostname: str
    pid: int
    platform: str
    python: str
    
    @classmethod
    def current(cls) -> HostInfo:
        return cls(
            socket.gethostname(),
            os.getpid(),
            platform.platform(),
            platform.python_version()
        )

@dataclass
class ContractRecord:
    """
    One entry in the ledger for a Contract.
    """
    contract: Contract
    status: Status = Status.PENDING
    attempts: int = 0
    host: Optional[HostInfo] = None
    started_at : Optional[str] = None
    finished_at: Optional[str] = None
    failed_stage: Optional[str] = None
    error: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "contract": self.contract.to_dict(),
            "status": self.status.value,
            "attempts": self.attempts,
            "host": vars(self.host) if self.host else None,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "failed_stage": self.failed_stage,
            "error": self.error
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> ContractRecord:
        return cls(
            contract=Contract.from_dict(d["contract"]),
            status=Status(d["status"]),
            attempts=d["attempts"],
            host=HostInfo(**d["host"]) if d.get("host") else None,
            started_at=d.get("started_at"),
            finished_at=d.get("finished_at"),
            failed_stage=d.get("failed_stage"),
            error=d.get("error")
        )
    
    