"""
calib-build: decode the frames of a frame list, preprocess them for one model input, and write
the calibration and probe sets with store.write_set (content-addressed).
"""
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from pipekit.core.logging_config import get_logger
from pipekit.models.calib_list import ROLES, FrameList, FrameRef

from .decode import iter_frames
from .prep import PREPS, contact_sheet, letterbox, topdown_crop
from .select import list_dir
from .store import write_set

logger = get_logger(None, __name__)


def preprocessing_record(fl: FrameList, prep: str, h: int, w: int, pad: int, padding: float) -> dict:
    """
    everything that decides the pixels; part of each set's key
    """
    d = {"kind": prep, "size": [h, w], "layout": "NHWC", "color": "RGB", "dtype": "uint8",
         "rotation": "per item (manifest)", "list_key": fl.list_key,
         "interp": "linear", "opencv": cv2.__version__}
    if prep == "yolo_letterbox":
        d.update(pad_value=pad, centered=True)
    else:
        d.update(padding=padding, border_value=0, aspect_fix=True,
                 box_source="frame list (FP32 detector)",
                 detector_sha256=fl.params.get("detector_sha256"))
    return d


def build_frames(fl: FrameList, refs: List[FrameRef], prep: str, h: int, w: int,
                 pad: int, padding: float) -> np.ndarray:
    corpus = Path(fl.params["corpus"])
    out = np.empty((len(refs), h, w, 3), np.uint8)
    by_stream: Dict[Tuple[str, str], List[Tuple[int, FrameRef]]] = defaultdict(list)
    for pos, r in enumerate(refs):
        by_stream[(r.take, r.camera)].append((pos, r))
    for (take, cam), entries in by_stream.items():
        want = {r.frame: (pos, r) for pos, r in entries}
        last, done = max(want), 0
        for idx, frame in iter_frames(corpus / take / cam / "rgb.h265", entries[0][1].rotation):
            if idx > last:
                break
            if idx not in want:
                continue
            pos, r = want[idx]
            if prep == "yolo_letterbox":
                out[pos] = letterbox(frame, h, w, pad)[0]
            else:
                out[pos] = topdown_crop(frame, r.box, h, w, padding)
            done += 1
        if done != len(want):
            raise RuntimeError(f"{take}/{cam}: decoded {done} of {len(want)} listed frames")
    return out


def build(root: Path, fl: FrameList, prep: str, h: int, w: int, pad: int = 114,
          padding: float = 1.25) -> Dict[str, object]:
    if prep not in PREPS:
        raise ValueError(f"prep {prep!r} not in {PREPS}")
    pre = preprocessing_record(fl, prep, h, w, pad, padding)
    result: Dict[str, object] = {"list_key": fl.list_key, "prep": prep, "size": f"{h}x{w}"}
    for role in ROLES:
        refs = fl.refs(role)
        frames = build_frames(fl, refs, prep, h, w, pad, padding)
        rec, dest, created = write_set(root, role, frames, fl.source, pre,
                                       items=[r.to_dict() for r in refs])
        sheet = list_dir(root, fl.list_key) / f"contact_{role}_{prep}_{h}x{w}.png"
        cv2.imwrite(str(sheet), contact_sheet(frames))
        logger.info(f"[BUILD] {'created' if created else 'exists'} {role} {rec.set_key} {rec.shape}")
        result[role] = {"set_key": rec.set_key, "path": str(dest), "created": created,
                        "shape": rec.shape, "contact_sheet": str(sheet)}
        del frames
    return result