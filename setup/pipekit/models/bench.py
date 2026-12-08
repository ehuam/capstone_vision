"""
Bench family: contract params, stage-to-stage data, telemetry and the record (bench.json).
bench.json is written last and atomically by RecordBench; a dir without it is incomplete.

One contract per compile record x platform x mode set (the platform is the target's name). The record key adds
what is only known on the edge: module serial, HailoRT version, environment ID (D10).
Mode clip (video plan V14): every frame of a clip set once, one frame in flight, T1 only; its keypoints for the
render. A clip contract still names the model's probe set (small), but runs only the clip.
"""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from .files import FileFact
from .stage import Telemetry

BENCH_RECORD_SCHEMA = 1
MODES = ("single", "pipelined", "paced")            # the default mode set (probe frames)
CLIP_MODE = "clip"
ALL_MODES = MODES + (CLIP_MODE,)
DECODERS = ("simcc", "yolov8_pose")


@dataclass(frozen=True)
class BenchParams:
    model_name: str
    compile_key: str                    # compiled/<model>/<compile_key>/
    probe_set: str                      # probe/<set_key>/ (frames.npy, calib.json)
    platform: str                       # target name: edgesim | upboard
    decoder: str                        # simcc | yolov8_pose
    modes: tuple = MODES
    single_frames: int = 500            # single: frames per window
    window_s: float = 15.0              # pipelined, paced: seconds per window
    warmup_s: float = 3.0               # per mode, discarded
    paced_fps: float = 30.0
    depth: int = 4                      # pipelined: frames in flight
    cooldown_s: float = 120.0           # before the idle reading (the sweep's 120 s)
    idle_s: float = 20.0                # idle chip power, no network loaded
    power_mode: str = "performance"
    sampling_period_us: int = 1100
    averaging: int = 256
    tail_threads: int = 0               # ONNX Runtime intra-op threads for the tail; 0 = its default
    clip_set: Optional[str] = None      # clips/<set_key>/ for mode clip; absent from the params when None

    @classmethod
    def from_params(cls, raw: Dict[str, Any]) -> BenchParams:
        names = {f.name for f in fields(cls)}
        if unknown := set(raw) - names:
            raise ValueError(f"unknown bench params: {sorted(unknown)}")
        kw = dict(raw)
        if "modes" in kw:
            kw["modes"] = tuple(str(m) for m in kw["modes"])
        p = cls(**kw)
        if not p.modes or set(p.modes) - set(ALL_MODES):
            raise ValueError(f"modes {list(p.modes)} must be a non-empty subset of {list(ALL_MODES)}")
        if (CLIP_MODE in p.modes) != (p.clip_set is not None):
            raise ValueError("mode clip and clip_set go together")
        if p.decoder not in DECODERS:
            raise ValueError(f"decoder {p.decoder!r} not in {DECODERS}")
        for k in ("single_frames", "depth"):
            if int(getattr(p, k)) < 1:
                raise ValueError(f"{k} must be >= 1")
        for k in ("window_s", "paced_fps"):
            if float(getattr(p, k)) <= 0:
                raise ValueError(f"{k} must be > 0")
        return p

    def to_params(self) -> Dict[str, Any]:
        """canonical params: this dict is hashed into the contract key"""
        d = asdict(self)
        d["modes"] = list(self.modes)
        if self.clip_set is None:
            del d["clip_set"]               # absent: probe-set contracts keep their keys
        return d


@dataclass(frozen=True)
class BenchInputs:
    params: BenchParams
    compile: Dict[str, Any]             # compile.json as read
    split: Dict[str, Any]               # split.json as read
    hef: FileFact
    tail: FileFact
    frames: Path                        # probe/<set>/frames.npy (re-hashed)
    probe: Dict[str, Any]               # probe/<set>/calib.json as read
    cuts: Dict[str, List[int]]          # split cut tensors: name -> shape (the tail's inputs)
    identity: Dict[str, Any]            # pipekit.edge.identity.collect + sensors
    parse_hef: Path                     # hailortcli parse-hef output
    contexts: Optional[int]             # from parse-hef: the truth (C10)
    notes: List[str] = field(default_factory=list)
    clip_frames: Optional[Path] = None  # clips/<set>/frames.npy (re-hashed) for mode clip
    clip: Optional[Dict[str, Any]] = None   # its calib.json


@dataclass(frozen=True)
class BenchRun:
    inputs: BenchInputs
    cooldown: Dict[str, Any]
    idle: Dict[str, Any]
    chip: Dict[str, Any]                # HailoChip.describe()
    windows: List[Dict[str, Any]]       # one summary per measured window (mode x level)
    files: Dict[str, Path]              # name -> file in the work dir (npz, parse_hef.txt, run_windows.json)


@dataclass(frozen=True)
class BenchRecord:
    schema: int
    record_key: str
    contract_key: str
    model_name: str
    compile_key: str
    optimize_key: str
    opt_level: int
    ratio_requested: float
    platform: str
    module_serial: Optional[str]
    environment_id: Optional[str]
    hailort_version: Optional[str]
    probe_set: str
    decoder: str
    params: Dict[str, Any]
    contexts: Optional[int]             # parse-hef
    contexts_record: Optional[int]      # compile.json (cross-check)
    hef: Dict[str, Any]                 # {path, sha256, bytes}
    tail: Dict[str, Any]
    chip: Dict[str, Any]
    cooldown: Dict[str, Any]
    idle: Dict[str, Any]
    windows: List[Dict[str, Any]]
    identity: Dict[str, Any]
    notes: List[str]
    inputs: Dict[str, Any]              # what record_key was computed from
    files: Dict[str, Any]               # name -> {sha256, bytes}
    created_on: Dict[str, Any]
    tag: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> BenchRecord:
        if not isinstance(d, dict):
            raise ValueError(f"bench.json: expected a JSON object, got {type(d).__name__}")
        got = d.get("schema")
        if type(got) is not int or got != BENCH_RECORD_SCHEMA:
            raise ValueError(f"bench.json: schema {got!r}, expected {BENCH_RECORD_SCHEMA}")
        if unknown := sorted(set(d) - {f.name for f in fields(cls)}):
            raise ValueError(f"bench.json: unknown keys {unknown}")
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        if missing := sorted(required - set(d)):
            raise ValueError(f"bench.json: missing keys {missing}")
        return cls(**d)


@dataclass
class BenchResolveTelemetry(Telemetry):
    hef_sha256: str = ""
    contexts: Optional[int] = None
    contexts_record: Optional[int] = None
    module_serial: Optional[str] = None
    environment_id: Optional[str] = None
    seconds: float = 0.0


@dataclass
class BenchRunTelemetry(Telemetry):
    utc_start: str = ""
    utc_end: str = ""
    windows_done: int = 0
    current: str = ""                   # mode / level running when a failure happened
    idle_w: Optional[float] = None
    seconds: float = 0.0


@dataclass
class BenchRecordTelemetry(Telemetry):
    record_key: str = ""
    record_path: str = ""
