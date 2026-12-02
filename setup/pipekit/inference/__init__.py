"""
FP32 inference on the CPU (onnxruntime). Shared by calib-check and, later, the FP32 evaluation
reference and the CPU baseline. Needs numpy, opencv and onnxruntime: import it only from
commands that run in a capture-side environment.
"""
from .onnx_pose import Person, PoseModel, SimCCModel, YoloV8PoseModel, load_model, simcc_decode

__all__ = ["Person", "PoseModel", "SimCCModel", "YoloV8PoseModel", "load_model"]
