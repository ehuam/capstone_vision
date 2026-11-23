from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class FileFact:
    path: Path
    sha256: str
    bytes: int