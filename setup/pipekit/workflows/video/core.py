"""
Pure helpers of the video workflows (no decoding, no ONNX): frame ranges, person picking and carried boxes,
clip lookup, and the reference loop over a clip. The stages wrap these; the tests drive them directly.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pipekit.eval.frame_map import to_frame

Box = Tuple[float, float, float, float, float]            # x1, y1, x2, y2, score (upright frame px)


def read_rows(path: Path) -> Dict[int, Dict[str, str]]:
    """rgb.csv -> idx -> the whole row (idx, seq, ts_host, ts_dev, bytes, frame_type)"""
    with open(path, newline="") as f:
        return {int(r["idx"]): dict(r) for r in csv.DictReader(f)}


def select_frames(rows: Mapping[int, Mapping[str, str]], range_s: Optional[Sequence[float]]) -> List[int]:
    """every decoded frame, or those whose ts_dev from the first frame lies in [start, end] seconds"""
    idx = sorted(rows)
    if range_s is None:
        return idx
    t0 = float(rows[idx[0]]["ts_dev"])
    start, end = float(range_s[0]), float(range_s[1])
    out = [i for i in idx if start <= float(rows[i]["ts_dev"]) - t0 <= end]
    if not out:
        raise ValueError(f"no frames in range {list(range_s)} s")
    return out


def pick_person(found: Sequence[Box], min_h: float) -> Tuple[Optional[Box], int]:
    """the highest-scoring person at least min_h tall; and how many were that tall"""
    tall = [b for b in found if b[3] - b[1] >= min_h]
    return (max(tall, key=lambda b: b[4]) if tall else None), len(tall)


def carry_boxes(frames: Sequence[int], picked: Mapping[int, Optional[Box]],
                people: Mapping[int, int]) -> Dict[int, Dict[str, Any]]:
    """
    frame -> {box, det_score, source, people}: a frame without a person keeps the previous box (carried); frames
    before the first detection take the first one (carried_back). No detection at all is an error.
    """
    first = next((f for f in frames if picked.get(f) is not None), None)
    if first is None:
        raise RuntimeError("the detector found no person in any frame of the clip")
    out, last = {}, picked[first]
    for f in frames:
        b = picked.get(f)
        if b is not None:
            last, source = b, "detector"
        else:
            source = "carried" if f > first else "carried_back"
        out[f] = {"box": [round(float(v), 2) for v in last[:4]],
                  "det_score": round(float(b[4]), 4) if b is not None else None,
                  "source": source, "people": int(people.get(f, 0))}
    return out


def find_clip(root: Path, take: str, camera: str, prep: str, size: Sequence[int],
              range_s: Optional[Sequence[float]] = None, extra: Optional[Mapping[str, Any]] = None) -> str:
    """the one complete clip set of this take, camera and preprocessing (extra: pad_value / padding / detector)"""
    want = {"kind": prep, "size": [int(v) for v in size], "take": take, "camera": camera,
            "range_s": None if range_s is None else [float(v) for v in range_s], **dict(extra or {})}
    hits = []
    for marker in sorted((Path(root) / "clips").glob("*/calib.json")):
        d = json.loads(marker.read_text())
        pre = d.get("preprocessing") or {}
        if all(pre.get(k) == v for k, v in want.items()):
            hits.append(d["set_key"])
    if not hits:
        raise FileNotFoundError(f"no clip for {want}: run clip-plan and pipekit run first")
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} clips match {want}: {hits}")
    return hits[0]


def run_reference(model: Callable, frames, items: Sequence[Mapping], preprocessing: Mapping, k: int,
                  clock: Callable[[], float]) -> Dict[str, np.ndarray]:
    """
    The FP32 model on every clip frame. model(frame) -> people (pipekit.inference Person, best first).
    Returns the arrays of keypoints.npz: keypoints in model and frame pixels, people per frame, the person box
    (YOLO; NaN for crops) in both, inference ms.
    """
    n = len(frames)
    kp = np.full((n, k, 3), np.nan, np.float32)
    box = np.full((n, 4), np.nan, np.float32)
    people = np.zeros(n, np.int64)
    ms = np.zeros(n, np.float64)
    for i in range(n):
        t0 = clock()
        found = model(np.asarray(frames[i]))
        ms[i] = (clock() - t0) * 1000.0
        people[i] = len(found)
        if found:
            top = found[0]
            if top.keypoints.shape[0] != k:
                raise ValueError(f"frame {i}: {top.keypoints.shape[0]} keypoints, layout has {k}")
            kp[i] = top.keypoints
            if top.box is not None:
                box[i] = top.box
    kp_frame = to_frame(kp[..., :2], preprocessing, items)
    corners = to_frame(box.reshape(n, 2, 2), preprocessing, items).reshape(n, 4)
    return {"item": np.arange(n, dtype=np.int64), "frame": np.asarray([int(it["frame"]) for it in items], np.int64),
            "kp_model": kp, "kp_frame": kp_frame.astype(np.float32), "score": kp[..., 2],
            "people": people, "box_model": box, "box_frame": corners.astype(np.float32), "infer_ms": ms}
