"""
Calib-set family:
one calibration or probe set (calib.json)
Written by pipekit.workflows.calib.store.write_set
calib.json is the marker, written last.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

CALIB_SCHEMA = 1
ROLE_DIRS = {"calibration": "calib", "probe": "probe", "clip": "clips"} # role -> dir under ARTIFACT_ROOT
SYNTHETIC = "synthetic" # value of 'source' for random sets (they are stored in ARTIFACT_ROOT like real ones)

@dataclass(frozen=True)
class CalibSet:
    schema: int
    set_key: str
    role: str                                       # hash of role, source, frames_sha256, preprocessing, items
    source: str                                     # calibration | probe
    frames_sha256: str                              # sha256 of frames.npy (the file, as stored)
    shape: list                                     # [N, H, W, C]
    dtype: str                                      # always uint8; the work converts to float32
    preprocessing: dict                             # {"kind": letterbox | crop | none, "size": [H,W], ...}
    items: list = field(default_factory=list)       # [{session, take, camera, frame}]; empty if synthetic
    seed: Optional[int] = None                      # synthetic only (information; frames_256 is the identity)
    created_on: dict = field(default_factory=dict)
    
    @property
    def synthetic(self) -> bool:
        return self.source == SYNTHETIC
    
    @property
    def hwc(self) -> tuple[int, int, int]:
        h, w, c = self.shape[1:]
        return int(h), int(w), int(c)
    
    def refs(self) -> set[tuple]:
        """
        frame identities, for the calib/probe disjointness check
        """
        return {(i["session"], i["take"], i["camera"], int(i["frame"])) for i in self.items}
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> CalibSet:
        if d.get("schema") != CALIB_SCHEMA:
            raise ValueError(f"calib.json schema {d.get('schema')} != {CALIB_SCHEMA}")
        return cls(**d)
