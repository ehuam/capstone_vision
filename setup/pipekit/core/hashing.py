import hashlib
import json
from pathlib import Path

from pipekit.models.files import FileFact


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def file_fact(path: Path) -> FileFact:
    return FileFact(
        path,
        sha256_file(path),
        path.stat().st_size
    )