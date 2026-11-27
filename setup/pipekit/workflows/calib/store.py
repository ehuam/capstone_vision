"""
Calibration / probe sets on disk:
    ARTIFACT_ROOT/{calib|probe}/<set_key>/frames.npy
    ARTIFACT_ROOT/{calib|probe}/<set_key>/calib.json        (marker, written last, atomically)
Content-addressed: the same frames and metadata give the same set_key on every host.    
"""
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Iterable, Optional

from pipekit.core.hashing import sha256_file, sha256_json
from pipekit.models.calib import CALIB_SCHEMA, ROLE_DIRS, CalibSet
from pipekit.models.contract import HostInfo

MARKER = "calib.json"
FRAMES = "frames.npy"

def set_dir(root:Path, role: str, set_key: str) -> Path:
    return root / ROLE_DIRS[role] / set_key

def load_set(d: Path) -> CalibSet:
    marker = d / MARKER
    if not marker.exists():
        raise FileNotFoundError(f"incomplete or missing set (no {MARKER}): {d}")
    return CalibSet.from_dict(json.loads(marker.read_text()))


def verify_set(d: Path) -> CalibSet:
    """
    load and re-hash frames.npy: raises on mismatch
    """
    rec = load_set(d)
    got = sha256_file(d / FRAMES)
    if got != rec.frames_sha256:
        raise ValueError(f"{d / FRAMES }: sha256 {got} != recorded {rec.frames_sha256}")
    return rec


def write_set(
        root:Path,
        role:str,
        frames,                         # numpy uint8 N x H x W x 3
        source: str,
        preprocessing: dict,
        items: Iterable[dict] = (),
        seed: Optional[int] = None,
) -> tuple[CalibSet, Path, bool]:
    """
    Write a new calibration or probe set to disk.
    Returns (record, dir, created).
    An existing complete set with the same key is reused
    """       
    import numpy as np
    if role not in ROLE_DIRS:
        raise ValueError(f"role must be one of {sorted(ROLE_DIRS)}, got {role!r}")
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"frames must be uint8 N x H x W x 3, got {frames.dtype} {frames.shape}")
    items = [ dict(i) for i in items ]
    if items and len(items) != len(frames):
        raise ValueError(f"{len(items)} items for {len(frames)} frames")
    
    parent = root / ROLE_DIRS[role]
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    try:
        np.save(staging /FRAMES, frames, allow_pickle=False)
        frames_sha = sha256_file(staging / FRAMES)
        key = sha256_json({
            "role": role,
            "source": source,
            "frames_sha256": frames_sha,
            "preprocessing": preprocessing,
            "items": items,
        })[:16]
        dest = parent / key
        if (dest / MARKER).exists():
            existing = load_set(dest)
            if existing.frames_sha256 != frames_sha:
                raise RuntimeError(f"{dest} exists with different frames (sha {existing.frames_sha256}")
            return existing, dest, False
        shutil.rmtree(dest, ignore_errors=True)             # an earlier attempt without its marker
        os.rename(staging, dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)           # no-op after the rename
        
    rec = CalibSet(
        schema=CALIB_SCHEMA,
        set_key=key,
        role=role,
        source=source,
        frames_sha256=frames_sha,
        shape=list(frames.shape),
        dtype="uint8",
        preprocessing=preprocessing,
        items=items,
        seed=seed,
        created_on=vars(HostInfo.current()),
    )
    
    tmp = dest / (MARKER + ".tmp")
    tmp.write_text(json.dumps(rec.to_dict(), indent=2))
    os.replace(tmp, dest/MARKER)
    return rec, dest, True
        
        
    