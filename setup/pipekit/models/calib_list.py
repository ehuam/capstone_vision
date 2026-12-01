"""
Frame list: which recorded frames feed the calibration and probe sets of one session.
Chosen once (calib-select) and shared by every model's sets (calib-build), so differences
between models come from preprocessing only.

    ARTIFACT_ROOT/calib_lists/<list_key>/list.json        (marker, written last, atomically)
    ARTIFACT_ROOT/calib_lists/<list_key>/contact_*.png    (contact sheets from calib-build)

Select configuration: one YAML per session (config/calib_select_<session>.yaml).
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

LIST_SCHEMA = 1
LIST_DIR = "calib_lists"
LIST_FILE = "list.json"
ROLES = ("calibration", "probe")
FPS = 30


def _from_dict(cls, raw: Any, where: str) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping, got {type(raw).__name__}")
    names = {f.name for f in fields(cls)}
    if unknown := set(raw) - names:
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}")
    missing = [f.name for f in fields(cls)
               if f.default is MISSING and f.default_factory is MISSING and f.name not in raw]
    if missing:
        raise ValueError(f"{where} needs {missing}")
    return dict(raw)


@dataclass(frozen=True)
class DetectorConfig:
    """
    Any Ultralytics YOLOv8 ONNX (pose or detect, static 1x3xNxN input). Channel 4 of the output is
    the person score in both: pose = 4 box + 1 person + 51 keypoints, detect = 4 box + 80 classes.
    """
    onnx: str                               # absolute, or relative to MODEL_CACHE (ws.env)
    input: int = 640
    conf: float = 0.5                       # person score threshold
    iou: float = 0.45                       # NMS
    min_box_h: float = 0.25                 # person box height / upright frame height

    @classmethod
    def from_dict(cls, raw: Any) -> DetectorConfig:
        return cls(**_from_dict(cls, raw, "detector"))


@dataclass(frozen=True)
class SelectConfig:
    takes: str                              # takes list: one take folder name per line
    corpus: str                             # folder that holds the take folders
    detector: DetectorConfig
    cameras: Tuple[str, ...] = ("front", "side")
    calibration: int = 1024                 # frames in the calibration set
    probe: int = 32                         # frames in the probe set
    trim_s: float = 0.0                     # skip at the start of every take
    step: int = 5                           # candidate every Nth frame
    motion_lag: int = 3                     # motion = mean |gray[i + lag] - gray[i]|
    motion_frac: float = 0.75               # share of each cell taken from above-median motion
    headroom: float = 2.0                   # candidates run through the detector per frame needed
    allow_degraded: bool = False

    @classmethod
    def from_dict(cls, raw: Any) -> SelectConfig:
        d = _from_dict(cls, raw, "select config")
        d["detector"] = DetectorConfig.from_dict(d["detector"])
        d["cameras"] = tuple(d.get("cameras", cls.cameras))
        c = cls(**d)
        if not 0.0 <= c.motion_frac <= 1.0:
            raise ValueError(f"motion_frac {c.motion_frac} not in [0, 1]")
        if c.step < 1 or c.motion_lag < 1 or c.headroom < 1.0:
            raise ValueError("step and motion_lag must be >= 1, headroom >= 1.0")
        return c

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cameras"] = list(self.cameras)
        return d


@dataclass(frozen=True)
class FrameRef:
    """
    One selected frame. (session, take, camera, frame) is unique and is what CalibSet.refs()
    reads; frame = decoded frame number = rgb.csv idx.
    """
    role: str
    session: str
    take: str                               # take folder name
    take_no: int
    move: str
    orientation: str
    manifest_sha256: str
    camera: str
    rotation: str
    frame: int
    seq: int
    ts_host: float
    motion: float
    box: Tuple[float, float, float, float]  # person box, upright frame pixels (x1, y1, x2, y2)
    det_score: float

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["box"] = list(self.box)
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> FrameRef:
        d = _from_dict(cls, raw, "frame ref")
        d["box"] = tuple(d["box"])
        return cls(**d)


@dataclass(frozen=True)
class FrameList:
    schema: int
    list_key: str
    source: str                             # session, e.g. calib_01
    params: Dict[str, Any]                  # SelectConfig + detector sha256 (part of the key)
    items: List[Dict[str, Any]]             # FrameRef dicts, calibration first, then probe
    shortfall: Dict[str, int]               # cell -> frames missing from its quota (moved to others)
    env: Dict[str, Any]                     # library versions (not part of the key)
    created_on: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> FrameList:
        return cls(**_from_dict(cls, raw, "frame list"))

    def refs(self, role: Optional[str] = None) -> List[FrameRef]:
        return [FrameRef.from_dict(i) for i in self.items if role is None or i["role"] == role]