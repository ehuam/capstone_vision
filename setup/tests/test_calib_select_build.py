"""
calib-select and calib-build end to end on synthetic takes (no cameras, no detector model):
real HEVC elementary streams (libx265, no B-frames, 1 s GOP) + manifest.json + rgb.csv,
a stand-in detector. Run from the repo root:  python tests/test_calib_select_build.py
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipekit.models.calib_list import DetectorConfig, SelectConfig        # noqa: E402
from pipekit.workflows.calib import build as build_mod                    # noqa: E402
from pipekit.workflows.calib import select as sel                         # noqa: E402
from pipekit.workflows.calib.decode import iter_frames                    # noqa: E402
from pipekit.workflows.calib.prep import letterbox, topdown_crop          # noqa: E402

N_FRAMES = 90


def make_stream(path: Path, seed: int) -> None:
    """
    90 frames 1280x720: grey background, a bright block that moves for the first half, then stops
    """
    rng = np.random.default_rng(seed)
    frames = np.full((N_FRAMES, 720, 1280, 3), 60, np.uint8)
    for i in range(N_FRAMES):
        x = 200 + 10 * min(i, 45)
        frames[i, 200:500, x:x + 120] = (220, 180, 140)
        frames[i] = np.clip(frames[i].astype(int) + rng.integers(-2, 3, frames[i].shape), 0, 255)
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
         "-r", "30", "-i", "-", "-c:v", "libx265", "-x265-params", "bframes=0:keyint=30:log-level=error",
         "-f", "hevc", str(path)], input=frames.tobytes(), capture_output=True)
    assert p.returncode == 0, p.stderr.decode()


def make_take(corpus: Path, take: int, move: str, role: str, orientation: str) -> str:
    name = f"calib_99_T{take:02d}_{move}_20261201T000000Z"
    d = corpus / name
    summary = {}
    for k, cam in enumerate(("front", "side")):
        (d / cam).mkdir(parents=True)
        make_stream(d / cam / "rgb.h265", take * 10 + k)
        with open(d / cam / "rgb.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "seq", "ts_host", "ts_dev", "bytes", "frame_type"])
            for i in range(N_FRAMES):
                w.writerow([i, i + 6, 100 + i / 30, 50 + i / 30, 1000, "I" if i % 30 == 0 else "P"])
        summary[cam] = {"rgb_frames": N_FRAMES, "error": None}
    (d / "manifest.json").write_text(json.dumps({
        "session": "calib_99", "kind": "calibration", "take": take, "move": move,
        "orientation": orientation, "status": "ok", "rotation": {"front": "cw", "side": "cw"},
        "take_entry": {"take": take, "role": role}, "summary": summary}))
    return name


class FakeDetector:
    """one person box in the upright frame, like the real detector's output"""
    def __init__(self, cfg):
        self.calls = 0

    def __call__(self, rgb):
        self.calls += 1
        h, w = rgb.shape[:2]
        return [(0.2 * w, 0.1 * h, 0.8 * w, 0.9 * h, 0.9)]


def test_prep() -> None:
    up = np.zeros((1280, 720, 3), np.uint8)
    img, s, (px, py) = letterbox(up, 640, 640)
    assert img.shape == (640, 640, 3) and s == 0.5 and (px, py) == (140, 0)
    assert (img[:, :140] == 114).all() and (img[:, 500:] == 114).all() and (img[:, 140:500] == 0).all()
    up[400:800, 300:400] = 255                                  # white block, box (300,400)-(400,800)
    crop = topdown_crop(up, (300, 400, 400, 800), 256, 192)
    assert crop.shape == (256, 192, 3)
    # box 100x400, padding 1.25 -> 125x500, aspect 0.75 -> 375x500: block spans 100/375 of the width
    cols = np.where(crop[128, :, 0] > 128)[0]
    assert abs(len(cols) - 192 * 100 / 375) <= 2, len(cols)
    rows = np.where(crop[:, 96, 0] > 128)[0]
    assert abs(len(rows) - 256 * 400 / 500) <= 2, len(rows)
    print("prep ok")


def main() -> None:
    test_prep()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        corpus, root = tmp / "corpus", tmp / "artifacts"
        names = [make_take(corpus, 1, "basic", "calibration", "F"),
                 make_take(corpus, 2, "turns", "calibration", "D"),
                 make_take(corpus, 3, "turns", "probe", "D")]
        (tmp / "takes.txt").write_text("\n".join(names) + "\n")
        onnx = tmp / "fake.onnx"
        onnx.write_bytes(b"not a model")

        n = sum(1 for _ in iter_frames(corpus / names[0] / "front" / "rgb.h265", "cw", shrink=8, gray=True))
        assert n == N_FRAMES, n
        f0 = next(iter_frames(corpus / names[0] / "front" / "rgb.h265", "cw"))[1]
        assert f0.shape == (1280, 720, 3), f0.shape
        print("decode ok: 90 frames, upright 720x1280")

        sel.PersonDetector = FakeDetector
        cfg = SelectConfig(takes=str(tmp / "takes.txt"), corpus=str(corpus),
                           detector=DetectorConfig(onnx=str(onnx)), calibration=40, probe=8,
                           step=2, headroom=1.5)
        source, params, refs, shortfall = sel.select(cfg)
        cal = [r for r in refs if r.role == "calibration"]
        prb = [r for r in refs if r.role == "probe"]
        assert source == "calib_99" and len(cal) == 40 and len(prb) == 8, (len(cal), len(prb))
        assert {r.take for r in prb} == {names[2]} and names[2] not in {r.take for r in cal}
        keys = [(r.take, r.camera, r.frame) for r in refs]
        assert len(keys) == len(set(keys))
        hi = [r for r in cal if r.motion > 1.0]
        assert 0.6 <= len(hi) / len(cal) <= 0.9, len(hi)                # ~75 % moving frames
        print(f"select ok: {len(cal)} calibration ({len(hi)} high motion), {len(prb)} probe, shortfall {shortfall}")

        rec, dest, created = sel.write_list(root, source, params, refs, shortfall, {})
        rec2, _, created2 = sel.write_list(root, source, params, refs, shortfall, {})
        assert created and not created2 and rec2.list_key == rec.list_key
        fl = sel.load_list(root, rec.list_key)
        print(f"list ok: {fl.list_key}, rewrite reuses it")

        for prep, h, w in (("yolo_letterbox", 640, 640), ("topdown_crop", 256, 192)):
            r1 = build_mod.build(root, fl, prep, h, w)
            r2 = build_mod.build(root, fl, prep, h, w)
            assert r1["calibration"]["shape"] == [40, h, w, 3] and r1["probe"]["shape"] == [8, h, w, 3]
            assert r1["calibration"]["created"] and not r2["calibration"]["created"]
            assert r1["calibration"]["set_key"] == r2["calibration"]["set_key"]
            assert Path(r1["calibration"]["contact_sheet"]).exists()
            frames = np.load(Path(r1["calibration"]["path"]) / "frames.npy")
            if prep == "yolo_letterbox":
                assert (frames[:, :, :140] == 114).all()
            print(f"build ok: {prep} {h}x{w} calib {r1['calibration']['set_key']} "
                  f"probe {r1['probe']['set_key']}, rebuild same keys")

        # wrong kind is refused
        m = json.loads((corpus / names[0] / "manifest.json").read_text())
        m["kind"] = "evaluation"
        (corpus / names[0] / "manifest.json").write_text(json.dumps(m))
        try:
            sel.load_takes(cfg)
            raise AssertionError("evaluation take accepted")
        except ValueError as e:
            assert "kind" in str(e)
        print("refusal ok: evaluation take rejected")
    print("all passed")


if __name__ == "__main__":
    main()