"""
Keypoint-evaluation family: the result of comparing one optimize record's keypoints with FP32.

Written today by capstone_tools.kpt_probe (a one-off screen, not stored under ARTIFACT_ROOT); the
same shape is meant to become the record of the HEF evaluation stage on VM 103, so the schema is
defined once, here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional, Tuple

KPT_PROBE_SCHEMA = 1
STATUSES = ("ok", "gate_failed", "error", "skipped")      # skipped: synthetic sets (nothing to compare)


@dataclass(frozen=True)
class Gate:
    """The candidate's FP path must equal FP32, or the comparison is not trustworthy (layout, inputs)."""
    native_vs_fp_rel: float          # max |native - fp32| / max |fp32| at the cut, worst cut tensor
    native_error_px_max: float       # keypoint error of native vs FP32 (expected about 0)
    threshold_rel: float
    passed: bool


@dataclass(frozen=True)
class ErrorStats:
    """Keypoint error of the quantized output against FP32: model-input pixels (error_px), or
    percent of the FP32 person's box height (error_pct_box, YOLO)."""
    median: float
    p90: float
    max: float
    groups: Dict[str, float]         # median per keypoint group (body, ankles, feet, ...)


@dataclass(frozen=True)
class ScoreStats:
    """Mean keypoint score (SimCC: min of the x and y peaks)."""
    fp32_mean: float
    native_mean: float
    quant_mean: float


@dataclass(frozen=True)
class DetectionStats:
    """YOLO only: finding the person. Keypoint errors use the frames where both found one."""
    frames: int                                  # probe frames decoded
    fp32_found: int                              # frames where FP32 found a person (the reference)
    quant_found: int                             # of those, frames where the quantized output found one too
    misses: int                                  # fp32_found - quant_found
    box_iou_median: Optional[float] = None       # top person, quantized vs FP32, paired frames
    person_score_fp32_mean: Optional[float] = None
    person_score_quant_mean: Optional[float] = None


@dataclass(frozen=True)
class KptProbeResult:
    schema: int
    status: str                      # ok | gate_failed | error | skipped
    record_dir: str
    tag: str = ""                    # human-readable name of the experiment (e.g. "E2 dw16"), from the record's optimize.json (the optimize YAML's overrides: tag:), else from a --tags file for records made before tags existed.
    record_key: Optional[str] = None
    model_name: Optional[str] = None
    split_key: Optional[str] = None
    probe_set: Optional[str] = None
    opt_level: Optional[int] = None
    ratio_requested: Optional[float] = None  # 4-bit weight ratio asked for (the grid's second axis)
    ratio_achieved: Optional[float] = None   # what DFC assigned (whole layers, e.g. 0.31 for 0.3)
    synthetic: Optional[bool] = None         # calibration / probe sets of random frames
    script_extra: Tuple[str, ...] = ()   # model-script lines beyond the pipekit base script
    layout: Optional[str] = None
    n_frames: Optional[int] = None
    gate: Optional[Gate] = None
    row_cosine_median: Dict[str, float] = field(default_factory=dict)   # per cut tensor, quant vs FP32
    error_px: Optional[ErrorStats] = None
    error_pct_box: Optional[ErrorStats] = None   # YOLO: the same errors as % of the FP32 box height
    score: Optional[ScoreStats] = None
    detection: Optional[DetectionStats] = None   # YOLO only
    message: str = ""
    tool: Dict[str, Any] = field(default_factory=dict)                  # name, version, created_on, host

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"status {self.status!r} not in {STATUSES}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["script_extra"] = list(self.script_extra)
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> KptProbeResult:
        if raw.get("schema") != KPT_PROBE_SCHEMA:
            raise ValueError(f"kpt probe schema {raw.get('schema')} != {KPT_PROBE_SCHEMA}")
        if unknown := set(raw) - {f.name for f in fields(cls)}:
            raise ValueError(f"kpt probe result: unknown keys {sorted(unknown)}")
        d = dict(raw)
        d["script_extra"] = tuple(d.get("script_extra") or ())
        for name, sub in (("gate", Gate), ("error_px", ErrorStats), ("error_pct_box", ErrorStats),
                          ("score", ScoreStats), ("detection", DetectionStats)):
            if d.get(name) is not None:
                d[name] = sub(**d[name])
        return cls(**d)
