"""
Settings family: paths that differ per machine.
Loaded by pipekit.core.settings.
"""

from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class HostSettings:
    artifact_root: Path             # Artifacts are stored here, e.g. /data/artifacts
    model_cache: Path               # Models are cached here, e.g. /data/models
    dfc_bin: Path                   # DFC binary path, e.g. /usr/local/bin/dfc
    
    