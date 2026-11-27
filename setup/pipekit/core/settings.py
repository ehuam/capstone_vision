"""
Load HostSettings from .env (shell environment wins over the file).
Using this to explicitly set shell/ci variables without polluting os.environ for child subprocesses.
"""

import os
from pathlib import Path

from pipekit.models.settings import HostSettings

def read_dotenv(path:Path) -> dict[str, str]:
    out: dict[str, str] = dict()
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = os.path.expandvars(
                v.split("#", 1)[0].strip().strip("'\"")
            )
    return out

def load_settings(dotenv: Path) -> HostSettings:
    """
    the file must exist: a missing .env used to fall back to default silently.
    (2026-11-24: MODEL_CACHE=/data/models instead of ws.env's path).
    """
    if not dotenv.is_file():
        raise FileNotFoundError(f"settings file not found: {dotenv}")
    file_vars = read_dotenv(dotenv)
    
    def get(key: str, default: str) -> str:
        return os.environ.get(key, file_vars.get(key, default))
    
    root = Path(get("ARTIFACT_ROOT", "/data")).expanduser()
    return HostSettings(
        artifact_root=root,
        model_cache=Path(get("MODEL_CACHE", str(root / "models"))).expanduser(),
        dfc_bin=Path(get("DFC_BIN", "~/envs/hailo-dfc/bin")).expanduser()
    )