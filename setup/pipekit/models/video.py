"""
Video family: the render spec, the clip and reference contracts, their records and telemetry
(plan: claude/video_workflow_plan_2026-12-08.org).

    VideoSpec     pipekit/config/videos/<name>.yaml: take, camera, configurations, detector, render options
    ClipParams    one clip: take x camera x model input (the probe set's preprocessing, so clips equal deployment)
    RefParams     one FP32 reference: clip x source ONNX
    BoxesRecord   ARTIFACT_ROOT/boxes/<key>/boxes.json: the FP32 detector on every frame of a take and camera
    RefRecord     ARTIFACT_ROOT/refs/<model>/<key>/ref.json (+ keypoints.npz)
The clip itself is a CalibSet with role clip (ARTIFACT_ROOT/clips/<set_key>/, calib.json last).
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .stage import Telemetry

BOXES_SCHEMA = 1
REF_RECORD_SCHEMA = 1
PREP_KINDS = ("yolo_letterbox", "topdown_crop")


def _strict(cls, raw: Any, where: str) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping, got {type(raw).__name__}")
    if unknown := set(raw) - {f.name for f in fields(cls)}:
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}")
    missing = [f.name for f in fields(cls)
               if f.default is MISSING and f.default_factory is MISSING and f.name not in raw]
    if missing:
        raise ValueError(f"{where} needs {missing}")
    return dict(raw)


# ---------------------------------------------------------------- spec

@dataclass(frozen=True)
class VideoConfig:
    compile: str                        # compile record key (16 hex)
    label: str

    @classmethod
    def from_dict(cls, raw: Any) -> VideoConfig:
        d = _strict(cls, raw, "configs entry")
        return cls(str(d["compile"]), str(d["label"]))


@dataclass(frozen=True)
class VideoSpec:
    name: str
    corpus: str                         # folder holding the take folders
    take: str                           # take folder name
    camera: str
    models_config: str                  # optimize YAML with the models: entries (ONNX, adapter, normalization)
    detector: Dict[str, Any]            # DetectorConfig fields (calib-select's detector, for consistency)
    platform: str                       # bench platform the chip keypoints come from (target name)
    configs: Tuple[VideoConfig, ...]
    range: Any = "all"                  # "all" or {start_s, end_s} from the first frame
    render: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Any) -> VideoSpec:
        d = _strict(cls, raw, "video spec")
        d["configs"] = tuple(VideoConfig.from_dict(c) for c in d["configs"] or [])
        if not d["configs"]:
            raise ValueError("video spec: configs is empty")
        rng = d.get("range", "all")
        if rng != "all" and not (isinstance(rng, dict) and set(rng) == {"start_s", "end_s"}
                                 and float(rng["start_s"]) < float(rng["end_s"])):
            raise ValueError(f"video spec: range must be 'all' or {{start_s, end_s}}, got {rng!r}")
        d["detector"] = dict(d["detector"])
        d["render"] = dict(d.get("render") or {})
        return cls(**d)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["configs"] = [asdict(c) for c in self.configs]
        return d


def load_spec(path: Path) -> VideoSpec:
    import yaml
    return VideoSpec.from_dict(yaml.safe_load(Path(path).read_text()) or {})


# ---------------------------------------------------------------- clip

@dataclass(frozen=True)
class ClipParams:
    corpus: str
    take: str
    camera: str
    prep: str                           # yolo_letterbox | topdown_crop
    size: Tuple[int, int]               # (H, W)
    detector: Dict[str, Any]            # DetectorConfig fields; onnx relative to MODEL_CACHE or absolute
    detector_sha256: str                # expected; resolve fails if the file differs
    pad: int = 114                      # letterbox pad value
    padding: float = 1.25               # crop box padding
    range_s: Optional[Tuple[float, float]] = None   # None = the whole take

    @classmethod
    def from_params(cls, raw: Dict[str, Any]) -> ClipParams:
        d = _strict(cls, raw, "clip params")
        d["size"] = tuple(int(v) for v in d["size"])
        d["range_s"] = None if d.get("range_s") is None else tuple(float(v) for v in d["range_s"])
        p = cls(**d)
        if p.prep not in PREP_KINDS:
            raise ValueError(f"prep {p.prep!r} not in {PREP_KINDS}")
        return p

    def to_params(self) -> Dict[str, Any]:
        d = asdict(self)
        d["size"] = list(self.size)
        d["range_s"] = None if self.range_s is None else list(self.range_s)
        return d


@dataclass(frozen=True)
class ClipInputs:
    params: ClipParams
    take_dir: Path
    session: str
    manifest_sha256: str
    rotation: str
    source_wh: Tuple[int, int]          # upright frame (W, H)
    rows: Dict[int, Dict[str, str]]     # rgb.csv by idx
    frames: List[int]                   # decoded frame numbers in the clip, ascending
    detector_path: Path


@dataclass(frozen=True)
class ClipBoxes:
    inputs: ClipInputs
    boxes_key: str
    boxes_dir: Path
    boxes: Dict[int, Dict[str, Any]]    # frame -> {box, det_score, source, people}


# ---------------------------------------------------------------- reference

@dataclass(frozen=True)
class RefParams:
    clip_set: str
    model_name: str
    onnx: str                           # relative to MODEL_CACHE or absolute
    onnx_sha256: str
    adapter: str                        # yolov8_pose | simcc
    layout: str
    colour: str
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    conf: float = 0.5                   # yolov8_pose person score
    iou: float = 0.45

    @classmethod
    def from_params(cls, raw: Dict[str, Any]) -> RefParams:
        d = _strict(cls, raw, "ref params")
        d["mean"], d["std"] = tuple(float(v) for v in d["mean"]), tuple(float(v) for v in d["std"])
        return cls(**d)

    def to_params(self) -> Dict[str, Any]:
        d = asdict(self)
        d["mean"], d["std"] = list(self.mean), list(self.std)
        return d


@dataclass(frozen=True)
class RefInputs:
    params: RefParams
    clip_dir: Path
    clip: Dict[str, Any]                # calib.json of the clip
    onnx_path: Path


@dataclass(frozen=True)
class RefRun:
    inputs: RefInputs
    keypoints: Path                     # work-dir npz
    summary: Dict[str, Any]


@dataclass(frozen=True)
class RefRecord:
    schema: int
    record_key: str
    contract_key: str
    model_name: str
    clip_set: str
    clip_frames_sha256: str
    take: str
    camera: str
    onnx_sha256: str
    adapter: str
    layout: str
    colour: str
    normalization: Dict[str, Any]
    decode: Dict[str, Any]              # conf / iou (yolov8_pose)
    frames: int
    summary: Dict[str, Any]             # people counts, inference time
    tools: Dict[str, Any]
    inputs: Dict[str, Any]              # what record_key was computed from
    files: Dict[str, Any]
    created_on: Dict[str, Any]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> RefRecord:
        if not isinstance(d, dict):
            raise ValueError(f"ref.json: expected a JSON object, got {type(d).__name__}")
        got = d.get("schema")
        if type(got) is not int or got != REF_RECORD_SCHEMA:
            raise ValueError(f"ref.json: schema {got!r}, expected {REF_RECORD_SCHEMA}")
        if unknown := sorted(set(d) - {f.name for f in fields(cls)}):
            raise ValueError(f"ref.json: unknown keys {unknown}")
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        if missing := sorted(required - set(d)):
            raise ValueError(f"ref.json: missing keys {missing}")
        return cls(**d)


# ---------------------------------------------------------------- telemetry

@dataclass
class ClipResolveTelemetry(Telemetry):
    take: str = ""
    frames: int = 0
    rotation: str = ""
    seconds: float = 0.0


@dataclass
class ClipDetectTelemetry(Telemetry):
    boxes_key: str = ""
    reused: bool = False
    detected: int = 0
    carried: int = 0
    several: int = 0                    # frames with more than one person above min height
    seconds: float = 0.0


@dataclass
class ClipBuildTelemetry(Telemetry):
    set_key: str = ""
    created: bool = False
    shape: List[int] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class RefResolveTelemetry(Telemetry):
    clip_frames: int = 0
    seconds: float = 0.0


@dataclass
class RefRunTelemetry(Telemetry):
    frames: int = 0
    no_person: int = 0
    several: int = 0
    infer_ms_p50: Optional[float] = None
    seconds: float = 0.0


@dataclass
class RefRecordTelemetry(Telemetry):
    record_key: str = ""
    record_path: str = ""


# ---------------------------------------------------------------- render

RENDER_RECORD_SCHEMA = 1


@dataclass(frozen=True)
class RenderPanel:
    compile: str
    label: str
    model_name: str
    layout: str
    clip_set: str
    ref_key: str                        # refs/<model>/<ref_key>/
    bench_key: str                      # bench/<model>/<bench_key>/ (mode clip)


@dataclass(frozen=True)
class RenderParams:
    spec: Dict[str, Any]                # the VideoSpec as written (render options included)
    panels: Tuple[RenderPanel, ...]     # resolved records, in the spec's order

    @classmethod
    def from_params(cls, raw: Dict[str, Any]) -> RenderParams:
        d = _strict(cls, raw, "render params")
        return cls(dict(d["spec"]), tuple(RenderPanel(**p) for p in d["panels"]))

    def to_params(self) -> Dict[str, Any]:
        return {"spec": self.spec, "panels": [asdict(p) for p in self.panels]}


@dataclass(frozen=True)
class RenderInputs:
    params: RenderParams
    spec: VideoSpec
    take_dir: Path
    manifest: Dict[str, Any]
    clips: Dict[str, Dict[str, Any]]    # clip set -> calib.json
    fp32: List[Dict[str, Any]]          # per panel: ref keypoints.npz arrays
    int8: List[Dict[str, Any]]          # per panel: bench keypoints_clip.npz + timings arrays
    git_commit: Optional[str]


@dataclass(frozen=True)
class RenderRun:
    inputs: RenderInputs
    video: Path
    stills: List[Path]
    panels: List[Dict[str, Any]]        # per panel summary
    seconds: float


@dataclass
class RenderResolveTelemetry(Telemetry):
    panels: int = 0
    frames: int = 0
    seconds: float = 0.0


@dataclass
class RenderDrawTelemetry(Telemetry):
    frames: int = 0
    encoder: str = ""
    video_bytes: int = 0
    seconds: float = 0.0


@dataclass
class RenderRecordTelemetry(Telemetry):
    record_key: str = ""
    record_path: str = ""
