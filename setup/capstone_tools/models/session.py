"""
Session Family:
What a recording session file may contain, and the settings resolved for one take.
Loaded and merged by capstone_tools.session. Unknown keys are rejected: a typo would otherwise
silently fall back to a default.
"""
from __future__ import annotations

import re
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Dict, Optional, Tuple

KINDS = (
    "pilot",
    "calibration",
    "evaluation",
)

ROTATIONS = (
    "none",
    "cw",
    "ccw",
    "180"
)

SHOE_TYPES = (
    "dance",
    "sneakers",
    "barefoot"
)

FACINGS = ("F", "D", "S")            # dancer faces: front camera, diagonal (halfway), side camera
ROLES = ("calibration", "probe", "evaluation")

DEFAULT_CAMERAS = ("front", "side")

DEFAULTS: Dict[str, Any] = {
    "seconds": 60,
    "exposure_us": 5_000,
    "iso": 150,
    "focus": 116,
    "wb": 5_600,
    "kbps": 20_000,
    "root": "/data/corpus",
    "notes": "",
}

# flat values resolved for every take (these become top-level manifest fields)
KEYS = ("session",
        "kind",
        "subject",
        "move",
        "lighting",
        "orientation",
        "seconds",
        "bpm",
        "lux",
        "notes",
        "exposure_us",
        "iso",
        "focus",
        "wb",
        "kbps",
        "root")

REQUIRED = ("session", "kind", "subject", "move", "lighting", "orientation", "seconds")

SESSION_KEYS = {"session", "kind", "subject", "lighting", "lux", "cameras", "exposure_us", "iso",
                "focus", "wb", "kbps", "root", "notes", "rig", "takes"}

TAKE_KEYS = {"take", "move", "moves", "song", "bpm", "orientation", "grid_cell", "seconds",
             "outfit", "lux", "notes"}

OUTFIT_KEYS = {"top", "bottom", "shoes"}

SHOE_KEYS = {"type", "sole_color", "upper_color", "name"}


_LABEL = re.compile(r"[A-Za-z0-9_-]+")                  # becomes part of a folder name

_SUBJECT = re.compile(r"[A-Z][0-9]{2,}")                # codes only (P01); names stay outside the data

def _check_keys(cls, raw: Any, where: str) -> None:
    if not isinstance(raw, dict):
        raise SystemExit(
            f"[config] {where} must be a mapping, got {type(raw).__name__}"
        )
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise SystemExit(f"[config] unknown keys in {where}: {sorted(unknown)}")
    missing = [
        f.name for f in fields(cls)
        if f.default is MISSING and
        f.default_factory is MISSING and
        f.name not in raw 
    ]
    if missing:
        raise SystemExit(f"[config] {where} needs {missing}")
    
@dataclass(frozen=True)
class Shoes:
    type: str                                         # dance | snakers | barefoot
    sole_color: str = ""
    upper_color: str = ""
    name: Optional[str] = ""                          # optional model name
    
    @classmethod
    def from_dict(cls, raw: Any, where: str) -> Shoes:
        _check_keys(cls, raw, where)
        s = cls(**raw)
        if s.type not in SHOE_TYPES:
            raise SystemExit(
                f"[config] {where}: type {s.type!r} not in {SHOE_TYPES}"
            )
        return s
    
    
@dataclass(frozen=True)
class Outfit:
    top: str = ""
    bottom: str = ""
    shoes: Optional[Shoes] = None
    
    @classmethod
    def from_dict(cls, raw: Any, where: str) -> Outfit:
        _check_keys(cls, raw, where)
        shoes = raw.get("shoes")
        return cls(
            top=raw.get("top", ""),
            bottom=raw.get("bottom", ""),
            shoes=Shoes.from_dict(shoes, f"{where}.shoes") if shoes else None
        )
    
@dataclass(frozen=True)
class Take:
    """
    one entry under 'takes:'
    Unset values fall back to the session, then to TakeSettings.
    """
    take: int
    move: Optional[str] = None                                  # folder label, e.g. bachata_set
    moves: Tuple[str, ...] = ()                                 # moves shown, in order
    song: str = ""                                       
    bpm: Optional[int] = None
    orientation: Optional[str] = None                           # camera the dancer faces
    grid_cell: str = ""
    seconds: Optional[int] = None
    lux: Optional[float] = None
    outfit: Optional[Outfit] = None
    notes: Optional[str] = ""
    block: str = ""                                             # shot list block, e.g. 1 or A
    repeat : Optional[int] = None                               # evaluation repeat: 1 or 2
    role: str = ""                                              # calibration | probe | evaluation
    
    
    @classmethod
    def from_dict(cls, raw: Any) -> Take:
        where = f"take {raw.get('take', '?') if isinstance(raw, dict) else '?'}"
        _check_keys(cls, raw, where)
        d = dict(raw)
        if d.get("role", "") not in ("", *ROLES):
            raise SystemExit(f"[config] {where}: role {d['role']!r} not in {ROLES}")
        d["block"] = str(d.get("block", ""))
        d["moves"] = tuple(d.get("moves", ()))
        if d.get("outfit"):
            d["outfit"] = Outfit.from_dict(d["outfit"], f"{where} outfit")
        return cls(**d)

@dataclass(frozen=True)
class SessionConfig:
    """
    One sitting: fixed conditions plus its takes.
    Every value is optional here. Key value looks up return empty container instead of None
    because the session config is merged with defaults and take settings.
    """
    session: Optional[str] = None
    kind: Optional[str] = None
    subject: Optional[str] = None
    lighting: Optional[str] = None
    lux: Optional[float] = None
    cameras: Dict[str, str] = field(default_factory=dict)           # camera key -> rotation
    exposure_us: Optional[int] = None
    iso: Optional[int] = None
    focus: Optional[int] = None
    wb: Optional[int] = None
    kbps: Optional[int] = None
    root: Optional[str] = None
    seconds: Optional[int] = None                                   # default for every session
    bpm: Optional[int] = None                                       # the session's song tempo (use a tool to measure)
    notes: str = ""
    rig: Dict[str, Any] = field(default_factory=dict)                # free-form, copied to every manifest
    takes: Tuple[Take, ...] = ()
    
    @classmethod
    def from_dict(cls, raw: Any) -> SessionConfig:
        raw = raw or {}
        _check_keys(cls, raw, "session")
        d = dict(raw)
        if d.get("kind") not in (None, *KINDS):
            raise SystemExit(f"[config] kind {d['kind']!r} not in {KINDS}")
        d["cameras"] = dict(d.get("cameras") or {})
        for cam, rotation in d["cameras"].items():
            if rotation not in ROTATIONS:
                raise SystemExit(
                    f"[config] camera {cam}: rotation {rotation!r} not in {ROTATIONS}"
                )
        d["rig"] = dict(d.get("rig") or {})                             # returning empty dict instead of None
        d["notes"] = d.get("notes") or ""
        d["takes"] = tuple(Take.from_dict(t) for t in d.get("takes") or ())
        numbers = [t.take for t in d["takes"]]
        if len(numbers) != len(set(numbers)):
            raise SystemExit(
                f"[config] duplicate take numbers: {sorted(numbers)}"
            )
        return cls(**d)
    
    def find_take(self, number:int) -> Optional[Take]:
        return next(
            (t for t in self.takes if t.take == number), None
        )
    
@dataclass(frozen=True)
class TakeSettings:
    """
    Flat settings for one take after merging; they drive the pipeline and lead the manifest.
    """
    session: str
    kind: str
    subject: str
    move: str
    lighting: str
    orientation: str
    take: int
    seconds: int = 60
    bpm: Optional[int] = None
    lux: Optional[float] = None
    notes: str = ""
    exposure_us: int = 5_000
    iso: int = 150
    focus: int = 116                # check camera capabilities from vendor: dai.Device.getConnectedCameraFeatures()
    wb: int = 5_600
    kbps: int = 20_000
    root: str = "/data/corpus"
    
    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise SystemExit(
                f"[config] kind {self.kind!r} not in {KINDS}"
            )
        for code in str(self.subject).split(","):
            if not _SUBJECT.fullmatch(code.strip()):
                raise SystemExit(
                    f"[config] subject {code!r}: use codes like P01 (names stay outside the data)"
                )
        for name in ("session", "move"):
            if not _LABEL.fullmatch(str(getattr(self, name))):
                raise SystemExit(
                    f"[config] {name} {getattr(self, name)!r}: letters, digits, _ or - only"
                )
        if self.kind in ("calibration", "evaluation") and self.orientation not in FACINGS:
            raise SystemExit(
                f"[config] orientation {self.orientation!r} not in {FACINGS} (direction the dancer is facing)"
            )
    
    