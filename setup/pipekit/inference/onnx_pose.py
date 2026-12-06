"""
FP32 ONNX pose models behind one interface: frame in (uint8 RGB, already at the model's input
size, as a calibration set or the deployment preprocessing makes it), people out.

    YoloV8PoseModel   one-stage, letterboxed frame -> people (box, score, 17 keypoints)
    SimCCModel        top-down, person crop -> one person (keypoints from SimCC x/y bins)
    simcc_decode      the SimCC decode alone, for outputs that did not come from a full ONNX run
                      (a split's tail on DFC outputs; later HEF outputs)
    yolo_pose_decode  the YOLOv8-pose decode alone (threshold, NMS), for the same reason

Normalization is the model entry's mean / std: (pixel - mean) / std, the same as the DFC model
script, so FP32 here and the optimized HAR see the same numbers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from pipekit.models.inference import LAYOUT_SIZE, ModelSpec


@dataclass
class Person:
    keypoints: np.ndarray                          # (K, 3): x, y (input pixels), score
    score: float                                   # person score (YOLO) or mean keypoint score
    box: Optional[Tuple[float, float, float, float]] = None   # input pixels (YOLO only)


class PoseModel:
    def __init__(self, spec: ModelSpec, session=None):
        if session is None:
            import onnxruntime as ort
            session = ort.InferenceSession(str(spec.onnx), providers=["CPUExecutionProvider"])
        self.spec, self.sess = spec, session
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.input_hw = (h, w) if isinstance(h, int) and isinstance(w, int) else None
        self._mean = np.array(spec.mean, np.float32)
        self._std = np.array(spec.std, np.float32)

    def tensor(self, rgb: np.ndarray) -> np.ndarray:
        if self.input_hw is not None and tuple(rgb.shape[:2]) != self.input_hw:
            raise ValueError(f"{self.spec.name}: frame {rgb.shape[:2]} != model input {self.input_hw}")
        x = (rgb.astype(np.float32) - self._mean) / self._std
        return x.transpose(2, 0, 1)[None]

    def __call__(self, rgb: np.ndarray) -> List[Person]:
        raise NotImplementedError


class YoloV8PoseModel(PoseModel):
    """
    output (1, 56, A) or (1, A, 56): cx, cy, w, h, person score, 17 x (x, y, score)
    """
    def __init__(self, spec: ModelSpec, session=None, conf: float = 0.5, iou: float = 0.45):
        super().__init__(spec, session)
        self.conf, self.iou = conf, iou

    def __call__(self, rgb: np.ndarray) -> List[Person]:
        out = self.sess.run(None, {self.input_name: self.tensor(rgb)})[0][0]
        try:
            return yolo_pose_decode(out, self.conf, self.iou)
        except ValueError as e:
            raise ValueError(f"{self.spec.name}: {e}") from None


class SimCCModel(PoseModel):
    """
    outputs simcc_x (1, K, W * r), simcc_y (1, K, H * r); position = argmax / r,
    score = min(max_x, max_y) per keypoint (as mmpose's get_simcc_maximum)
    """
    def __call__(self, rgb: np.ndarray) -> List[Person]:
        sx, sy = self.sess.run(None, {self.input_name: self.tensor(rgb)})[:2]
        sx, sy = sx[0], sy[0]
        k = LAYOUT_SIZE[self.spec.layout]
        if sx.shape[0] != k:
            raise ValueError(f"{self.spec.name}: {sx.shape[0]} keypoints, layout {self.spec.layout} has {k}")
        kpts = simcc_decode(sx, sy, rgb.shape[:2])
        return [Person(kpts, float(kpts[:,2].mean()))]


def load_model(spec: ModelSpec, session=None) -> PoseModel:
    if spec.adapter == "yolov8_pose":
        return YoloV8PoseModel(spec, session)
    if spec.adapter == "simcc":
        return SimCCModel(spec, session)
    raise ValueError(f"no adapter {spec.adapter!r}")

def simcc_decode(sx: np.ndarray, sy: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """
    SimCC bins -> keypoints. sx (..., K, W * r), sy (..., K, H * r), hw = model input (H, W).
    Returns (..., K, 3): x, y in input pixels, score = min(max_x, max_y) (mmpose get_simcc_maximum).
    Leading axes are free, so one call decodes a batch (kpt_probe) or one person (SimCCModel).
    """
    h, w = hw
    if sx.shape[:-1] != sy.shape[:-1]:
        raise ValueError(f"simcc_x {sx.shape} and simcc_y {sy.shape} disagree before the bin axis")
    rx, ry = sx.shape[-1] / w, sy.shape[-1] / h        # bins per pixel (2.0 for RTMPose / RTMW)
    x, y = sx.argmax(-1) / rx, sy.argmax(-1) / ry
    s = np.minimum(sx.max(-1), sy.max(-1))
    return np.stack([x, y, s], -1).astype(np.float32)


def yolo_pose_decode(out: np.ndarray, conf: float = 0.5, iou: float = 0.45) -> List[Person]:
    """
    YOLOv8-pose output of one frame -> people, highest person score first.
    out (56, A) or (A, 56): cx, cy, w, h, person score, 17 x (x, y, score), in input pixels.
    Person score >= conf, then NMS at iou (cv2.dnn.NMSBoxes). Used by YoloV8PoseModel (full ONNX)
    and by kpt_probe (a split's tail on DFC outputs; later HEF outputs), so both decode alike.
    """
    import cv2
    out = np.asarray(out)
    if out.ndim != 2:
        raise ValueError(f"output {out.shape}: expected 2-D (56, A) or (A, 56)")
    if out.shape[0] != 56 and out.shape[1] == 56:
        out = out.T                                    # (A, 56) -> (56, A)
    if out.shape[0] != 56:
        raise ValueError(f"output {out.shape} has no axis of 56 channels (pose expects 56)")
    score = out[4]
    keep = np.where(score >= conf)[0]
    if keep.size == 0:
        return []
    cx, cy, w, h = out[0, keep], out[1, keep], out[2, keep], out[3, keep]
    xywh = np.stack([cx - w / 2, cy - h / 2, w, h], 1)
    idx = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), score[keep].tolist(), conf, iou)).reshape(-1)
    people = []
    for i in idx:
        a = keep[i]
        x1, y1, bw, bh = xywh[i]
        kpts = out[5:, a].reshape(17, 3).astype(np.float32)
        people.append(Person(kpts, float(score[a]), (float(x1), float(y1), float(x1 + bw), float(y1 + bh))))
    return sorted(people, key=lambda p: -p.score)
