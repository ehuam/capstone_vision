"""
Stage Family: What every stage receives besides its data and the telemetry base.
"""

from dataclasses import dataclass
from pathlib import Path

from .contract import Contract, HostInfo
from .host import HostProfile
from .settings import HostSettings

from typing import Optional

@dataclass
class Telemetry:
    """
    Empty base.
    Each stage subclasses it with the fields it records (all with defaults)
    """
    
@dataclass
class StageContext:
    contract: Contract
    work_dir: Path
    host: HostInfo
    settings: HostSettings
    profile: Optional[HostProfile] = None # None only in tests / ad-hoc runs    