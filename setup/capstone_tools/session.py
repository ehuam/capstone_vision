"""
Module: session.py

Load a session file, write the template, and resolve one take's setting.
The schema lives in capstone.tools.models.session.
Precedence: command line > take entry > session > TakeSettings defaults

"""
import hashlib
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from capstone_tools.models.session import DEFAULT_CAMERAS, SessionConfig, Take, TakeSettings

TEMPLATE_PATH = Path(__file__).parent / "templates" / "session.yaml"

def load(path: Path) -> Tuple[SessionConfig, str]: 
    try:
        import yaml
    except ImportError:
        raise SystemExit(
            "[config] pyyaml missing: pip install --python ~/envs/capture/bin/python pyyaml"
        )
    raw = path.read_bytes()
    return SessionConfig.from_dict(yaml.safe_load(raw)), hashlib.sha256(raw).hexdigest()

def write_template(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"[config] {path} exists; not overwriting")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE_PATH.read_text())
    
    
def resolve(cli: Dict[str, Any], cfg: SessionConfig, take: int) -> Tuple[TakeSettings, Optional[Take]]:
    entry = cfg.find_take(take)
    if cfg.takes and entry is None:
        raise SystemExit(
            f"[config] take {take} not in session file (takes : {[t.take for t in cfg.takes]})"
        )
    values: Dict[str, Any] = {"take": take}
    missing: List[str] = []
    for f in fields(TakeSettings):
        if f.name == "take":
            continue
        v = next(
            (x for x in (cli.get(f.name),
                         getattr(entry, f.name, None),
                         getattr(cfg, f.name, None)
                         )
            if x not in (None, "")), None
        )
        if v is not None:
            values[f.name] = v
        elif f.default is MISSING:
            missing.append(f.name)
    if missing:
        raise SystemExit(
            f"[config] missing {missing}: set them in the session file or pass"
            + " ".join(f"--{m.replace('_', '-')}" for m in missing)
        )
    return TakeSettings(**values), entry

def cameras(cli_cam: Optional[str], cfg: SessionConfig) -> Tuple[List[str], Dict[str, str]]:
    """
    --cam; 
    the session's cameras, front, side. 
    Every listed camera is required.
    """
    if cli_cam:
        keys = [ k.strip() for k in cli_cam.split(",") if k.strip()] 
    elif cfg.cameras:
        keys = list(cfg.cameras)
    else:
        keys = list(DEFAULT_CAMERAS)
    return keys, {k: cfg.cameras.get(k, "unknown") for k in keys}