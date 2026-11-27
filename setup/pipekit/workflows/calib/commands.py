"""
calib-synthetic: random uint8 frames in the real set format (mechanics tests only).
The real builders (YOLO letterbox, RTMPose crops) go in this package after calib_01.
"""
import argparse, json
from pathlib import Path

from pipekit.core.cli import Command
from pipekit.core.logging_config import get_logger
from pipekit.core.settings import load_settings
from pipekit.models.calib import ROLE_DIRS, SYNTHETIC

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