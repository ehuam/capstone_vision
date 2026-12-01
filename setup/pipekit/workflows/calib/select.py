"""
calib-select: choose the calibration and probe frames of one session.

Per (take, camera) "cell":
  1. motion score for every frame (8x-shrunk gray, |gray[i + lag] - gray[i]|)
  2. candidates every `step` frames after `trim_s`; split at the cell's median motion
  3. evenly spaced tries from each half (quota x headroom), run through the FP32 detector;
     a try is accepted with exactly one person whose box is at least `min_box_h` of the frame
  4. quotas: equal per cell; a cell short of accepted frames passes its deficit to the others
  5. pick evenly spaced: motion_frac of the quota from the high half, the rest from the low half
Deterministic: no random seed; the same takes, config and detector give the same list.
"""
import json
import math
import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipekit.core.hashing import sha256_file, sha256_json
from pipekit.core.logging_config import get_logger
from pipekit.models.calib_list import (FPS, LIST_DIR, LIST_FILE, LIST_SCHEMA, ROLES, FrameList,
                                       FrameRef, SelectConfig)
from pipekit.models.contract import HostInfo

from .decode import iter_frames, read_rgb_csv, upright_size
from .detect import Box, PersonDetector

logger = get_logger(None, __name__)

MOTION_SHRINK = 8


@dataclass
class Cell:
    role: str
    take_dir: Path
    manifest: dict
    manifest_sha256: str
    camera: str
    rotation: str
    n_frames: int
    high: List[int] = field(default_factory=list)          # accepted, above-median motion
    low: List[int] = field(default_factory=list)           # accepted, at or below the median
    motion: Optional[np.ndarray] = None
    boxes: Dict[int, Box] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.take_dir.name}/{self.camera}"

    @property
    def accepted(self) -> int:
        return len(self.high) + len(self.low)


# ---------------------------------------------------------------- takes

def load_takes(cfg: SelectConfig) -> List[Tuple[Path, dict, str]]:
    """
    (take dir, manifest, manifest sha256) for every line of the takes list, checked
    """
    corpus = Path(cfg.corpus)
    names = [l.strip() for l in Path(cfg.takes).read_text().splitlines() if l.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"{cfg.takes}: a take folder is listed twice")
    out, seen = [], {}
    for name in names:
        d = corpus / name
        mpath = d / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"{d}: no manifest.json (incomplete take)")
        m = json.loads(mpath.read_text())
        role = (m.get("take_entry") or {}).get("role")
        problems = []
        if m.get("kind") != "calibration":
            problems.append(f"kind {m.get('kind')!r} (only calibration sessions feed sets)")
        if m.get("status") != "ok" and not (cfg.allow_degraded and m.get("status") == "degraded"):
            problems.append(f"status {m.get('status')!r}")
        if role not in ROLES:
            problems.append(f"take_entry.role {role!r} not in {ROLES}")
        for c in cfg.cameras:
            s = (m.get("summary") or {}).get(c)
            if not s or s.get("error"):
                problems.append(f"camera {c}: missing or failed")
        if problems:
            raise ValueError(f"{name}: " + "; ".join(problems))
        key = (m["session"], m["take"])
        if key in seen:
            raise ValueError(f"{name}: take {m['take']} already listed as {seen[key]}")
        seen[key] = name
        out.append((d, m, sha256_file(mpath)))
    sessions = {m["session"] for _, m, _ in out}
    if len(sessions) != 1:
        raise ValueError(f"takes list mixes sessions {sorted(sessions)}")
    return out


# ---------------------------------------------------------------- motion and picking

def motion_scores(path: Path, rotation: str, lag: int) -> np.ndarray:
    """
    per frame: mean |gray[i + lag] - gray[i]| on 8x-shrunk frames; NaN for the last `lag` frames
    """
    g = np.stack([f for _, f in iter_frames(path, rotation, shrink=MOTION_SHRINK, gray=True)])
    m = np.full(len(g), np.nan, np.float32)
    if len(g) > lag:
        m[:-lag] = np.abs(g[lag:].astype(np.int16) - g[:-lag].astype(np.int16)).mean((1, 2))
    return m


def pick_even(xs: Sequence[int], k: int) -> List[int]:
    """
    k items evenly spread over xs (all of xs when k >= len)
    """
    xs = list(xs)
    if k <= 0:
        return []
    if k >= len(xs):
        return xs
    return [xs[i] for i in np.linspace(0, len(xs) - 1, k).round().astype(int)]


def split_quota(n: int, k: int) -> List[int]:
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def rebalance(quota: List[int], capacity: List[int]) -> List[int]:
    """
    move each cell's deficit (quota above what it accepted) to cells with spare frames, one at
    a time, cell order. Raises when the cells together cannot fill the set.
    """
    q = [min(a, c) for a, c in zip(quota, capacity)]
    deficit = sum(quota) - sum(q)
    while deficit:
        spare = [i for i in range(len(q)) if q[i] < capacity[i]]
        if not spare:
            raise RuntimeError(f"{deficit} frame(s) short: lower step, raise headroom, or check "
                               f"the detector (accepted per cell: {capacity})")
        for i in spare:
            if deficit == 0:
                break
            q[i] += 1
            deficit -= 1
    return q


# ---------------------------------------------------------------- per cell

def scan_cell(cell: Cell, cfg: SelectConfig, quota: int, detector: PersonDetector) -> None:
    rgb = cell.take_dir / cell.camera / "rgb.h265"
    cell.motion = m = motion_scores(rgb, cell.rotation, cfg.motion_lag)
    if len(m) != cell.n_frames:
        raise ValueError(f"{cell.name}: decoded {len(m)} frames, manifest rgb_frames {cell.n_frames}")
    start = round(cfg.trim_s * FPS)
    cands = [i for i in range(start, len(m), cfg.step) if not np.isnan(m[i])]
    if not cands:
        raise ValueError(f"{cell.name}: no candidates after trim_s={cfg.trim_s}")
    med = float(np.median(m[cands]))
    hi = [i for i in cands if m[i] > med]
    lo = [i for i in cands if m[i] <= med]
    k_hi = round(quota * cfg.motion_frac)
    tries_hi = pick_even(hi, math.ceil(k_hi * cfg.headroom))
    tries_lo = pick_even(lo, math.ceil((quota - k_hi) * cfg.headroom))
    tries = set(tries_hi) | set(tries_lo)

    min_h = cfg.detector.min_box_h * upright_size(cell.rotation)[1]
    last = max(tries)
    for idx, frame in iter_frames(rgb, cell.rotation):
        if idx > last:
            break
        if idx not in tries:
            continue
        found = detector(frame)
        if len(found) == 1 and found[0][3] - found[0][1] >= min_h:
            cell.boxes[idx] = found[0]
    cell.high = [i for i in tries_hi if i in cell.boxes]
    cell.low = [i for i in tries_lo if i in cell.boxes]
    logger.info(f"[SELECT] {cell.role:<11} {cell.name}: motion median {med:.2f}, "
                f"tried {len(tries)}, accepted {cell.accepted} (high {len(cell.high)}, low {len(cell.low)})")


def pick_cell(cell: Cell, k: int, motion_frac: float) -> List[int]:
    k_hi = min(round(k * motion_frac), len(cell.high))
    k_lo = min(k - k_hi, len(cell.low))
    k_hi = min(k - k_lo, len(cell.high))              # a short half is made up from the other
    return sorted(pick_even(cell.high, k_hi) + pick_even(cell.low, k_lo))


def refs_for(cell: Cell, picked: List[int]) -> List[FrameRef]:
    csv_rows = read_rgb_csv(cell.take_dir / cell.camera / "rgb.csv")
    m = cell.manifest
    out = []
    for idx in picked:
        seq, ts_host = csv_rows[idx]
        b = cell.boxes[idx]
        out.append(FrameRef(
            role=cell.role, session=m["session"], take=cell.take_dir.name, take_no=int(m["take"]),
            move=m["move"], orientation=m["orientation"], manifest_sha256=cell.manifest_sha256,
            camera=cell.camera, rotation=cell.rotation, frame=idx, seq=seq, ts_host=ts_host,
            motion=round(float(cell.motion[idx]), 4), box=tuple(round(v, 2) for v in b[:4]),
            det_score=round(b[4], 4)))
    return out


# ---------------------------------------------------------------- whole session

def select(cfg: SelectConfig) -> Tuple[str, Dict[str, object], List[FrameRef], Dict[str, int]]:
    """
    returns (source session, params, refs (calibration first), shortfall per cell)
    """
    takes = load_takes(cfg)
    detector = PersonDetector(cfg.detector)
    refs: List[FrameRef] = []
    shortfall: Dict[str, int] = {}
    for role, n in (("calibration", cfg.calibration), ("probe", cfg.probe)):
        cells = [Cell(role, d, m, sha, c, m["rotation"][c], int(m["summary"][c]["rgb_frames"]))
                 for d, m, sha in takes if m["take_entry"]["role"] == role for c in cfg.cameras]
        if not cells:
            raise ValueError(f"no {role} takes in {cfg.takes}")
        quota = split_quota(n, len(cells))
        for cell, q in zip(cells, quota):
            scan_cell(cell, cfg, q, detector)
        final = rebalance(quota, [c.accepted for c in cells])
        for cell, q, f in zip(cells, quota, final):
            if f < q:
                shortfall[f"{role}:{cell.name}"] = q - f
            refs += refs_for(cell, pick_cell(cell, f, cfg.motion_frac))
        logger.info(f"[SELECT] {role}: {sum(final)} frames from {len(cells)} cells")
    params = {**cfg.to_dict(), "detector_sha256": sha256_file(Path(cfg.detector.onnx))}
    return takes[0][1]["session"], params, refs, shortfall


# ---------------------------------------------------------------- store

def list_dir(root: Path, key: str) -> Path:
    return root / LIST_DIR / key


def load_list(root: Path, key: str) -> FrameList:
    p = list_dir(root, key) / LIST_FILE
    if not p.exists():
        raise FileNotFoundError(f"no frame list {key} ({p})")
    return FrameList.from_dict(json.loads(p.read_text()))


def write_list(root: Path, source: str, params: dict, refs: List[FrameRef],
               shortfall: Dict[str, int], env: dict) -> Tuple[FrameList, Path, bool]:
    items = [r.to_dict() for r in refs]
    key = sha256_json({"schema": LIST_SCHEMA, "source": source, "params": params, "items": items})[:16]
    dest = list_dir(root, key)
    if (dest / LIST_FILE).exists():
        return load_list(root, key), dest, False
    rec = FrameList(schema=LIST_SCHEMA, list_key=key, source=source, params=params, items=items,
                    shortfall=shortfall, env=env, created_on=vars(HostInfo.current()))
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    try:
        (staging / LIST_FILE).write_text(json.dumps(rec.to_dict(), indent=2))
        shutil.rmtree(dest, ignore_errors=True)
        os.rename(staging, dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return rec, dest, True