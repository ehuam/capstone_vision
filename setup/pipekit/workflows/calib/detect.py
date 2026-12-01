"""
FP32 person detector for frame selection and top-down crop boxes: any Ultralytics YOLOv8 ONNX
(pose or detect) on the CPU. Same letterbox as the YOLO sets.
"""
from typing import List, Tuple

import cv2
import numpy as np

from pipekit.models.calib_list import DetectorConfig

from .prep import letterbox

Box = Tuple[float, float, float, float, float]         # x1, y1, x2, y2, score (upright frame px)


class PersonDetector:
    def __init__(self, cfg: DetectorConfig):
        import onnxruntime as ort
        self.cfg = cfg
        self.sess = ort.InferenceSession(cfg.onnx, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape                                  # [1, 3, H, W]
        if len(shape) != 4 or any(isinstance(d, int) and d != cfg.input for d in shape[2:]):
            raise ValueError(f"{cfg.onnx}: input {shape}, expected [1, 3, {cfg.input}, {cfg.input}]")

    def __call__(self, rgb: np.ndarray) -> List[Box]:
        n = self.cfg.input
        img, s, (px, py) = letterbox(rgb, n, n)
        x = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.sess.run(None, {self.input_name: x})[0][0]
        if out.shape[0] > out.shape[1]:                    # (anchors, channels) exports
            out = out.T
        if out.shape[0] < 5:
            raise ValueError(f"unexpected detector output {out.shape}")
        cx, cy, w, h, score = out[:5]
        keep = score >= self.cfg.conf
        if not keep.any():
            return []
        cx, cy, w, h, score = cx[keep], cy[keep], w[keep], h[keep], score[keep]
        xywh = np.stack([cx - w / 2, cy - h / 2, w, h], 1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), score.tolist(), self.cfg.conf, self.cfg.iou)
        boxes = []
        for i in np.asarray(idx).reshape(-1):
            x1, y1, bw, bh = xywh[i]
            boxes.append((float((x1 - px) / s), float((y1 - py) / s),
                          float((x1 + bw - px) / s), float((y1 + bh - py) / s), float(score[i])))
        return boxes