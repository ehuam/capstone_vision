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
import re

from capstone_tools.models.session import DEFAULT_CAMERAS, SessionConfig, Take, TakeSettings, SESSION_KEYS, KINDS, \
    ROTATIONS, TAKE_KEYS, OUTFIT_KEYS, SHOE_KEYS, SHOE_TYPES, REQUIRED

TEMPLATE_PATH = Path(__file__).parent / "templates" / "session.yaml"

def _unknown(d: Dict[str, Any], allowed: set, where: str) -> None:
    bad = set(d) - allowed
    if bad:                                 # a typo would silently fall back to a default
        raise SystemExit(f"[config] unknown keys in {where}: sorted({bad})")
    
    
def validate(cfg: Dict[str, Any]) -> None:
    _unknown(cfg, SESSION_KEYS, "session")
    if cfg.get("kind") not in (None, *KINDS):
        raise SystemExit(f"[config] kind {cfg['kind']!r} not in {KINDS}")
    for cam, rot, in (cfg.get("cameras") or {}).items():
        if rot not in ROTATIONS:
            raise SystemExit(f"[config] camera {cam}: rotation {rot!r} not in {ROTATIONS}")
    seen = set()
    for t in cfg.get("takes") or []:
        where = f"take {t.get('take')}"
        _unknown(t, TAKE_KEYS, where)
        if "take" not in t:
            raise SystemExit("[config] every entry under takes needs a 'take': number")
        if t["take"] in seen:
            raise SystemExit(f"[config] {where} listed twice")
        seen.add(t["take"])
        outfit = t.get("outfit") or {}
        _unknown(outfit, OUTFIT_KEYS, f"{where} outfit")
        shoes = outfit.get("shoes") or {}
        if not isinstance(shoes, dict):
            raise SystemExit(f"[config] {where}: outfit.shoes must be a mapping (type, sole_color, ...)")
        _unknown(shoes, SHOE_KEYS, f"{where} outfit.shoes")
        if shoes and shoes.get("type") not in SHOE_TYPES:
            raise SystemExit(f"[config] {where}: outfit.shoes.type {shoes.get('type')!r} not in {SHOE_TYPES}")
        
    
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
    
def take_entry(cfg: Dict[str, Any], take: int) -> Dict[str,Any]:
    takes = cfg.get("takes") or []
    if not takes:
        return Dict()
    for t in takes:
        if t.get("take") == take:
            return dict(t)
    raise SystemExit(
        f"[config] take {take} not in session file (takes: {[t.get('take') for t in takes]})"
    )
    
    
def resolve(cli: Dict[str, Any], cfg: SessionConfig, take: int) -> Tuple[TakeSettings, Optional[Take]]:
    """
    flat values for this take, plus the take entry (outfit, moves, song, ... go to the manifest as-is)
    """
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

def check_required(v: Dict[str, Any]) -> None:
  missing = [k for k in REQUIRED if v.get(k) in (None, "")]
  if missing:
    raise SystemExit(f"[config] missing {missing}: set them in the session file or pass "
                     + " ".join(f"--{k.replace('_', '-')}" for k in missing))
  if v["kind"] not in KINDS:
    raise SystemExit(f"[config] kind {v['kind']!r} not in {KINDS}")
  for code in str(v["subject"]).split(","):
    if not re.fullmatch(r"[A-Z][0-9]{2,}", code.strip()):
      raise SystemExit(f"[config] subject {code!r}: use codes like P01 (names stay outside the data)")
  for k in ("session", "move"):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(v[k])):
      raise SystemExit(f"[config] {k} {v[k]!r}: letters, digits, _ or - only (it is part of the folder name)")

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