"""
Settings family: paths that differ per machine.
Loaded by pipekit.core.settings.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

@dataclass(frozen=True)
class HostSettings:
    artifact_root: Path             # Artifacts are stored here, e.g. /data/artifacts
    model_cache: Path               # Models are cached here, e.g. /data/models
    dfc_bin: Optional[Path]         # DFC venv bin dir; None on hosts without DFC (the edge: VM 103, the board)
    
    def to_dict(self) -> dict[str, Optional[str]]:
        return {k: (None if v is None else str(v)) for k, v in asdict(self).items()}