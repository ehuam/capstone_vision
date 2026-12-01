"""
calib-synthetic: random uint8 frames in the real set format (mechanics tests only).
The real builders (YOLO letterbox, RTMPose crops) go in this package after calib_01.
calib-select:    frame list of a recorded calibration session (frames + detector boxes).
calib-build:     calibration and probe sets of a frame list for one model input.
"""
import argparse, json
from pathlib import Path
from typing import Optional

from pipekit.core.cli import Command
from pipekit.core.logging_config import get_logger
from pipekit.core.settings import load_settings
from pipekit.models.calib import ROLE_DIRS, SYNTHETIC
from pipekit.models.calib_list import SelectConfig

from .store import write_set

logger = get_logger(None, __name__)

class CalibSyntheticCommand(Command):
    name = "calib-synthetic"
    help = "write a random uinit 8 calibration or probe set (mechanics tests only)"
    
    def add_arguments(self, parser: argparse.ArgumentParser) -> None: # no --ledger
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--role", choices=sorted(ROLE_DIRS), required=True)
        parser.add_argument("--n", type=int, required=True)
        parser.add_argument("--shape", required=True, help="H,W,C, e.g. 640, 640,3")
        parser.add_argument("--seed", type=int, default=0)
        
    
    def run(self, args: argparse.Namespace) -> int:
        import numpy as np
        settings = load_settings(args.env)
        h, w, c = (int(v) for v in args.shape.split(","))
        frames = np.random.default_rng(args.seed).integers(0,256, (args.n, h, w, c), dtype=np.uint8)
        rec, dest, created = write_set(
            settings.artifact_root, args.role, frames, SYNTHETIC,
            {"kind": "none", "size": [h,w]}, seed=args.seed
        )
        logger.info(f"[CALIB] {'created' if created else 'exists'} {rec.role} {rec.set_key} {rec.shape}")
        print(json.dumps({
            "set_key": rec.set_key,
            "path": str(dest),
            "created": created,
            "role": rec.role,
            "shape": rec.shape,
        }, indent=2))
        return 0
    
        
def load_select_config(path: Path, model_cache: Path, detector_onnx: Optional[str] = None) -> SelectConfig:
    """
    YAML -> SelectConfig. --detector beats detector.onnx; a relative path is under MODEL_CACHE.
    """
    import yaml
    raw = yaml.safe_load(path.read_text()) or {}
    det = raw.setdefault("detector", {})
    if detector_onnx:
        det["onnx"] = detector_onnx
    if det.get("onnx") and not Path(det["onnx"]).is_absolute():
        det["onnx"] = str(Path(model_cache) / det["onnx"])
    cfg = SelectConfig.from_dict(raw)
    if not Path(cfg.detector.onnx).is_file():
        raise FileNotFoundError(f"detector ONNX not found: {cfg.detector.onnx}")
    return cfg


def _env_versions() -> dict:
    import subprocess
    import cv2
    import numpy as np
    import onnxruntime
    ff = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    return {"opencv": cv2.__version__, "numpy": np.__version__,
            "onnxruntime": onnxruntime.__version__, "ffmpeg": ff}


class CalibSelectCommand(Command):
    name = "calib-select"
    help = "choose the calibration and probe frames of one recorded session (frame list)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--config", type=Path, required=True,
                            help="select config YAML, e.g. config/calib_select_calib01.yaml")
        parser.add_argument("--detector", help="detector ONNX, absolute or under MODEL_CACHE "
                                               "(overrides detector.onnx in the config)")

    def run(self, args: argparse.Namespace) -> int:
        from .select import select, write_list              # cv2 / onnxruntime: capture-side envs only
        settings = load_settings(args.env)
        cfg = load_select_config(args.config, settings.model_cache, args.detector)
        source, params, refs, shortfall = select(cfg)
        rec, dest, created = write_list(settings.artifact_root, source, params, refs, shortfall,
                                        _env_versions())
        counts = {r: sum(1 for i in rec.items if i["role"] == r) for r in ROLE_DIRS}
        logger.info(f"[SELECT] {'created' if created else 'exists'} frame list {rec.list_key} {counts}")
        print(json.dumps({"list_key": rec.list_key, "path": str(dest), "created": created,
                          "counts": counts, "shortfall": rec.shortfall}, indent=2))
        return 0


class CalibBuildCommand(Command):
    name = "calib-build"
    help = "build the calibration and probe sets of a frame list for one model input"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--list", required=True, help="frame list key (from calib-select)")
        parser.add_argument("--prep", choices=("yolo_letterbox", "topdown_crop"), required=True)
        parser.add_argument("--size", required=True, help="HxW, e.g. 640x640, 256x192, 384x288")
        parser.add_argument("--pad", type=int, default=114, help="letterbox pad value (yolo)")
        parser.add_argument("--padding", type=float, default=1.25, help="box padding (topdown)")

    def run(self, args: argparse.Namespace) -> int:
        from .build import build                             # cv2: capture-side envs only
        from .select import load_list
        settings = load_settings(args.env)
        h, w = (int(v) for v in args.size.lower().split("x"))
        fl = load_list(settings.artifact_root, args.list)
        print(json.dumps(build(settings.artifact_root, fl, args.prep, h, w, args.pad, args.padding),
                         indent=2))
        return 0