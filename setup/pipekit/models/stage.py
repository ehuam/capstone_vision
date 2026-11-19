""""
Stage Family: What every stage receives besides its data and the telemetry base.
"""

from dataclasses import dataclass
from pathlib import Path

from .contract import Contract, HostInfo
from .settings import HostSettings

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