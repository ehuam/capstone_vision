"""
Evaluation family: fidelity metrics over arrays. numpy only (no ONNX, no DFC, no records), so the
same functions serve the emulator screen on the workstation (capstone_tools.kpt_probe) and, later,
the HEF evaluation stage on VM 103.
"""
from .metrics import group_medians, keypoint_error, rel_max_abs, row_cosine, summarize

__all__ = ["group_medians", "keypoint_error", "rel_max_abs", "row_cosine", "summarize"]