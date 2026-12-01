"""
Decode a take's rgb.h265 (raw HEVC elementary stream, no B-frames, starts on an I-frame) with
ffmpeg, upright, frame by frame. Decoded frame n == rgb.csv idx n (pilot spec, indexing rules).
"""
import csv
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np

RGB_SIZE = (1280, 720)                       # sensor frame (w, h), record.py
ROTATE_VF = {"none": None, "cw": "transpose=1", "ccw": "transpose=2", "180": "hflip,vflip"}


def upright_size(rotation: str, size: Tuple[int, int] = RGB_SIZE) -> Tuple[int, int]:
    if rotation not in ROTATE_VF:
        raise ValueError(f"rotation {rotation!r} not in {sorted(ROTATE_VF)}")
    w, h = size
    return (h, w) if rotation in ("cw", "ccw") else (w, h)


def iter_frames(path: Path, rotation: str, shrink: int = 1, gray: bool = False
                ) -> Iterator[Tuple[int, np.ndarray]]:
    """
    (idx, frame) for every frame: upright, uint8 RGB (H, W, 3) or gray (H, W).
    shrink > 1: ffmpeg scales down by that factor (area filter), e.g. 8 for motion scores.
    """
    w, h = upright_size(rotation)
    if w % shrink or h % shrink:
        raise ValueError(f"shrink {shrink} does not divide {w}x{h}")
    w, h = w // shrink, h // shrink
    filters = [f for f in (ROTATE_VF[rotation],
                           f"scale={w}:{h}:flags=area" if shrink > 1 else None) if f]
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "hevc", "-i", str(path)]
    if filters:
        cmd += ["-vf", ",".join(filters)]
    cmd += ["-vsync", "passthrough", "-pix_fmt", "gray" if gray else "rgb24", "-f", "rawvideo", "-"]
    shape = (h, w) if gray else (h, w, 3)
    n = int(np.prod(shape))
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=4 * n)
        idx = 0
        try:
            while buf := p.stdout.read(n):
                if len(buf) != n:
                    raise RuntimeError(f"{path}: truncated frame {idx} ({len(buf)} of {n} bytes)")
                yield idx, np.frombuffer(buf, np.uint8).reshape(shape)
                idx += 1
        finally:
            p.stdout.close()
            rc = p.wait()
        err.seek(0)
        if rc != 0:                          # also when the consumer stopped early (SIGPIPE)
            msg = err.read().decode(errors="replace").strip()
            if msg and "Broken pipe" not in msg:
                raise RuntimeError(f"ffmpeg failed on {path}: {msg}")


def read_rgb_csv(path: Path) -> Dict[int, Tuple[int, float]]:
    """
    idx -> (seq, ts_host) from a camera's rgb.csv
    """
    with open(path, newline="") as f:
        return {int(r["idx"]): (int(r["seq"]), float(r["ts_host"])) for r in csv.DictReader(f)}
    