"""
Video workflows without decoding or ONNX: frame_map against the real prep functions, frame ranges, person picking
and carried boxes, the spec, clip lookup, the reference loop with a fake model, and the plans on a small world.

Run from setup/:  python -m pytest tests/test_video_clip_ref.py -q
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipekit.eval.frame_map import crop_params, letterbox_params, to_frame
from pipekit.models.video import ClipParams, RefParams, VideoSpec
from pipekit.workflows.video.core import carry_boxes, find_clip, pick_person, run_reference, select_frames

W, H = 720, 1280                     # upright frame


def _dot_frame(x, y):
    f = np.zeros((H, W, 3), np.uint8)
    f[y - 10:y + 11, x - 10:x + 11] = 255             # big enough to survive the crop's 0.23x scale
    return f


def _centre(img):
    ys, xs = np.nonzero(img[..., 0] > 200)            # dot 255; letterbox pad is 114, background 0
    return np.array([xs.mean(), ys.mean()])


def test_letterbox_round_trip():
    prep = pytest.importorskip("pipekit.workflows.calib.prep")
    out, s, (px, py) = prep.letterbox(_dot_frame(300, 900), 640, 640)
    assert (s, px, py) == letterbox_params((W, H), (640, 640))
    back = to_frame(_centre(out)[None, None], {"kind": "yolo_letterbox", "size": [640, 640], "source_size": [W, H]}, [{}])
    assert back[0, 0] == pytest.approx([300, 900], abs=1.0)


def test_crop_round_trip():
    prep = pytest.importorskip("pipekit.workflows.calib.prep")
    box = [200.0, 300.0, 520.0, 1200.0]
    out = prep.topdown_crop(_dot_frame(400, 1000), box, 256, 192, 1.25)
    s, tx, ty = crop_params(box, (256, 192), 1.25)
    assert _centre(out) == pytest.approx(np.array([400, 1000]) * s + [tx, ty], abs=1.0)
    back = to_frame(_centre(out)[None, None], {"kind": "topdown_crop", "size": [256, 192], "padding": 1.25},
                    [{"box": box}])
    assert back[0, 0] == pytest.approx([400, 1000], abs=4.0)       # 1 crop px = 4.4 frame px


def test_to_frame_keeps_nan_and_refuses_unknown():
    xy = np.full((1, 2, 2), np.nan)
    assert np.isnan(to_frame(xy, {"kind": "yolo_letterbox", "size": [640, 640], "source_size": [W, H]}, [{}])).all()
    with pytest.raises(ValueError, match="kind"):
        to_frame(xy, {"kind": "none", "size": [1, 1]}, [{}])


def test_select_frames():
    rows = {i: {"ts_dev": str(10.0 + i / 30)} for i in range(90)}
    assert select_frames(rows, None) == list(range(90))
    assert select_frames(rows, (1.0, 2.0)) == list(range(30, 61))
    with pytest.raises(ValueError):
        select_frames(rows, (5.0, 6.0))


def test_pick_and_carry():
    b, n = pick_person([(0, 0, 10, 100, 0.9), (0, 0, 10, 500, 0.6), (0, 0, 10, 400, 0.8)], 300)
    assert b == (0, 0, 10, 400, 0.8) and n == 2
    assert pick_person([(0, 0, 10, 100, 0.9)], 300) == (None, 0)
    out = carry_boxes([0, 1, 2, 3], {0: None, 1: (1, 2, 3, 4, 0.9), 2: None, 3: (5, 6, 7, 8, 0.8)}, {1: 1, 3: 2})
    assert [out[f]["source"] for f in range(4)] == ["carried_back", "detector", "carried", "detector"]
    assert out[0]["box"] == [1, 2, 3, 4] and out[2]["box"] == [1, 2, 3, 4] and out[2]["det_score"] is None
    assert out[3]["people"] == 2
    with pytest.raises(RuntimeError):
        carry_boxes([0, 1], {0: None, 1: None}, {})


def test_spec_and_params():
    raw = {"name": "t", "corpus": "/c", "take": "T", "camera": "front", "models_config": "m.yaml",
           "detector": {"onnx": "d.onnx"}, "platform": "edgesim", "configs": [{"compile": "k", "label": "L"}]}
    s = VideoSpec.from_dict(raw)
    assert s.range == "all" and s.configs[0].label == "L"
    with pytest.raises(ValueError, match="unknown"):
        VideoSpec.from_dict({**raw, "colour": 1})
    with pytest.raises(ValueError, match="range"):
        VideoSpec.from_dict({**raw, "range": {"start_s": 5, "end_s": 1}})
    p = ClipParams.from_params({"corpus": "/c", "take": "T", "camera": "front", "prep": "topdown_crop",
                                "size": [256, 192], "detector": {}, "detector_sha256": "x"})
    assert ClipParams.from_params(p.to_params()) == p
    with pytest.raises(ValueError, match="prep"):
        ClipParams.from_params({**p.to_params(), "prep": "none"})


def _clip(root: Path, key: str, pre: dict):
    d = root / "clips" / key
    d.mkdir(parents=True)
    (d / "calib.json").write_text(json.dumps({"set_key": key, "preprocessing": pre}))


def test_find_clip(tmp_path):
    base = {"take": "T", "camera": "front", "range_s": None}
    _clip(tmp_path, "c1", {**base, "kind": "topdown_crop", "size": [256, 192], "padding": 1.25, "detector_sha256": "d"})
    _clip(tmp_path, "c2", {**base, "kind": "yolo_letterbox", "size": [640, 640], "pad_value": 114})
    assert find_clip(tmp_path, "T", "front", "yolo_letterbox", (640, 640), None, {"pad_value": 114}) == "c2"
    assert find_clip(tmp_path, "T", "front", "topdown_crop", (256, 192), None,
                     {"padding": 1.25, "detector_sha256": "d"}) == "c1"
    with pytest.raises(FileNotFoundError):
        find_clip(tmp_path, "T", "side", "yolo_letterbox", (640, 640))


def test_run_reference_with_fake_model():
    def model(frame):
        if frame[0, 0, 0] == 1:
            return []
        kp = np.tile(np.array([[100.0, 200.0, 0.9]], np.float32), (17, 1))
        return [SimpleNamespace(keypoints=kp, score=0.9, box=(140.0, 160.0, 500.0, 480.0)),
                SimpleNamespace(keypoints=kp * 0, score=0.5, box=None)]
    frames = np.zeros((3, 640, 640, 3), np.uint8)
    frames[1, 0, 0, 0] = 1
    pre = {"kind": "yolo_letterbox", "size": [640, 640], "source_size": [W, H]}
    t = iter(range(100))
    arr = run_reference(model, frames, [{"frame": 10}, {"frame": 11}, {"frame": 12}], pre, 17, lambda: next(t) / 1000)
    assert arr["people"].tolist() == [2, 0, 2] and np.isnan(arr["kp_model"][1]).all()
    s, px, py = letterbox_params((W, H), (640, 640))
    assert arr["kp_frame"][0, 0] == pytest.approx([(100 - px) / s, (200 - py) / s])
    assert arr["box_frame"][0] == pytest.approx([(140 - px) / s, (160 - py) / s, (500 - px) / s, (480 - py) / s])
    assert arr["frame"].tolist() == [10, 11, 12] and arr["infer_ms"].tolist() == [1.0, 1.0, 1.0]


def test_plans(tmp_path, monkeypatch):
    from pipekit.workflows.video import plan, stages
    cache = tmp_path / "models"
    cache.mkdir()
    for f in ("det.onnx", "rtm.onnx", "yolo.onnx"):
        (cache / f).write_bytes(f.encode())
    root = tmp_path / "data"
    for key, model in (("K1", "rtm"), ("K2", "rtm"), ("K3", "yolo")):
        d = root / "compiled" / model / key
        d.mkdir(parents=True)
        (d / "compile.json").write_text(json.dumps({"model_name": model}))
    for ps, pre in (("PR", {"kind": "topdown_crop", "size": [256, 192], "padding": 1.25}),
                    ("PY", {"kind": "yolo_letterbox", "size": [640, 640], "pad_value": 114})):
        (root / "probe" / ps).mkdir(parents=True)
        (root / "probe" / ps / "calib.json").write_text(json.dumps({"preprocessing": pre}))
    models = {"rtm": {"probe_set": "PR", "onnx": "rtm.onnx", "adapter": "simcc", "layout": "halpe26", "colour": "rgb",
                      "normalization": {"mean": [1, 2, 3], "std": [4, 5, 6]}},
              "yolo": {"probe_set": "PY", "onnx": "yolo.onnx", "adapter": "yolov8_pose", "layout": "coco17",
                       "normalization": {"mean": [0, 0, 0], "std": [255, 255, 255]}}}
    spec = VideoSpec.from_dict({"name": "t", "corpus": "/c", "take": "T", "camera": "front", "models_config": "m",
                                "detector": {"onnx": "det.onnx"}, "platform": "edgesim",
                                "configs": [{"compile": k, "label": k} for k in ("K1", "K2", "K3")]})
    clips = plan.ClipScheduler(spec, root, cache, models).contracts()
    assert sorted(c.params["prep"] for c in clips) == ["topdown_crop", "yolo_letterbox"]      # K1, K2 share one
    with pytest.raises(FileNotFoundError):
        plan.RefScheduler(spec, root, cache, models).contracts()
    det_sha = next(c.params["detector_sha256"] for c in clips)
    _clip(root, "CR", {"take": "T", "camera": "front", "range_s": None, "kind": "topdown_crop", "size": [256, 192],
                       "padding": 1.25, "detector_sha256": det_sha})
    _clip(root, "CY", {"take": "T", "camera": "front", "range_s": None, "kind": "yolo_letterbox", "size": [640, 640],
                       "pad_value": 114})
    refs = plan.RefScheduler(spec, root, cache, models).contracts()
    assert {c.params["model_name"]: c.params["clip_set"] for c in refs} == {"rtm": "CR", "yolo": "CY"}
    r = RefParams.from_params(refs[0].params)
    assert RefParams.from_params(r.to_params()) == r
