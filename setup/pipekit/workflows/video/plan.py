"""
Video plans (VM 102), from one spec (pipekit/config/videos/<name>.yaml):

    python -m pipekit clip-plan --ledger L --env pipekit/envs/ws.env --spec pipekit/config/videos/turns_demo.yaml
    python -m pipekit run       --ledger L --env pipekit/envs/ws.env --work-root /data/work/video
    python -m pipekit ref-plan  --ledger L --env pipekit/envs/ws.env --spec ...
    python -m pipekit run       ...
    (chip keypoints: bench-plan --spec on the edge ledger, bundle, VM 103, ingest)
    python -m pipekit render-plan --ledger L --env pipekit/envs/ws.env --spec ...
    python -m pipekit run       ...

clip-plan: one clip per model input the spec's configurations need. The input's preprocessing is read from the
model's probe set (calib.json), so a clip is built exactly as the frames the model was calibrated and probed on.
ref-plan: one FP32 reference per model, on the clip of its input (looked up by take, camera and preprocessing;
run clip-plan's contracts first).
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from pipekit.core.cli import PlanCommand
from pipekit.core.hashing import sha256_file
from pipekit.core.logging_config import get_logger
from pipekit.core.scheduler import Scheduler
from pipekit.core.settings import load_settings
from pipekit.models.contract import Contract
from pipekit.models.requirements import Requirements
from pipekit.models.video import ClipParams, RefParams, RenderPanel, RenderParams, VideoSpec, load_spec

from . import stages  # noqa: F401  registers the clip_* and ref_* stages
from . import stages_render  # noqa: F401  registers the render_* stages
from .core import find_clip

logger = get_logger(None, __name__)

CLIP_STAGES = ("clip_resolve", "clip_detect", "clip_build")
REF_STAGES = ("ref_resolve", "ref_run", "ref_record")
RENDER_STAGES = ("render_resolve", "render_draw", "render_record")
CLIP_REQUIRES = Requirements(cpus=2, mem_gb=8.0, disk_gb=5.0)
RENDER_REQUIRES = Requirements(cpus=2, mem_gb=4.0, disk_gb=2.0)
REF_REQUIRES = Requirements(cpus=2, mem_gb=4.0)


def model_of(root: Path, compile_key: str) -> str:
    found = sorted(Path(root).glob(f"compiled/*/{compile_key}/compile.json"))
    if len(found) != 1:
        raise ValueError(f"compile {compile_key}: {len(found)} records under {root}/compiled")
    return json.loads(found[0].read_text())["model_name"]


def model_input(root: Path, entry: dict) -> Tuple[str, Tuple[int, int], dict]:
    """(prep, (H, W), extra preprocessing fields) from the model's probe set: the clip equals the probe frames"""
    pre = json.loads((Path(root) / "probe" / str(entry["probe_set"]) / "calib.json").read_text())["preprocessing"]
    kind, size = pre["kind"], tuple(int(v) for v in pre["size"])
    extra = {"pad_value": pre.get("pad_value", 114)} if kind == "yolo_letterbox" else {"padding": pre.get("padding", 1.25)}
    return kind, size, extra


def _range(spec: VideoSpec):
    return None if spec.range == "all" else [float(spec.range["start_s"]), float(spec.range["end_s"])]


class ClipScheduler(Scheduler):
    def __init__(self, spec: VideoSpec, root: Path, model_cache: Path, models: Dict[str, dict]):
        self.spec, self.root, self.cache, self.models = spec, Path(root), Path(model_cache), models

    def contracts(self) -> List[Contract]:
        s = self.spec
        det = stages.model_path(str(s.detector["onnx"]), self.cache)
        det_sha = sha256_file(det)
        seen, out = set(), []
        for c in s.configs:
            model = model_of(self.root, c.compile)
            if model not in self.models:
                raise ValueError(f"{model} (compile {c.compile}) not under models: in {s.models_config}")
            kind, size, extra = model_input(self.root, self.models[model])
            key = (kind, size, tuple(sorted(extra.items())))
            if key in seen:
                continue
            seen.add(key)
            p = ClipParams(corpus=s.corpus, take=s.take, camera=s.camera, prep=kind, size=size,
                           detector=dict(s.detector), detector_sha256=det_sha,
                           pad=int(extra.get("pad_value", 114)), padding=float(extra.get("padding", 1.25)),
                           range_s=None if _range(s) is None else tuple(_range(s)))
            out.append(Contract("clip", CLIP_STAGES, p.to_params(),
                                f"{s.take}_{s.camera}_{kind}_{size[0]}x{size[1]}_clip", CLIP_REQUIRES, s.name))
        return out


class RefScheduler(Scheduler):
    def __init__(self, spec: VideoSpec, root: Path, model_cache: Path, models: Dict[str, dict]):
        self.spec, self.root, self.cache, self.models = spec, Path(root), Path(model_cache), models

    def contracts(self) -> List[Contract]:
        s = self.spec
        det_sha = sha256_file(stages.model_path(str(s.detector["onnx"]), self.cache))
        out, seen = [], set()
        for c in s.configs:
            model = model_of(self.root, c.compile)
            if model in seen:
                continue
            seen.add(model)
            entry = self.models[model]
            kind, size, extra = model_input(self.root, entry)
            if kind == "topdown_crop":
                extra = {**extra, "detector_sha256": det_sha}
            clip = find_clip(self.root, s.take, s.camera, kind, size, _range(s), extra)
            onnx = stages.model_path(str(entry["onnx"]), self.cache)
            p = RefParams(clip_set=clip, model_name=model, onnx=str(entry["onnx"]), onnx_sha256=sha256_file(onnx),
                          adapter=str(entry["adapter"]), layout=str(entry["layout"]),
                          colour=str(entry.get("colour", "rgb")).lower(),
                          mean=tuple(float(v) for v in entry["normalization"]["mean"]),
                          std=tuple(float(v) for v in entry["normalization"]["std"]))
            out.append(Contract("ref", REF_STAGES, p.to_params(), f"{model}_{clip[:8]}_ref", REF_REQUIRES, s.name))
        return out


def _newest(markers, utc) -> Path:
    found = sorted(markers, key=utc)
    if not found:
        raise FileNotFoundError("no record")
    return found[-1]


class RenderScheduler(Scheduler):
    """one render per spec: every record it draws is resolved here, so the contract (and the render key) changes
    when any of them does"""

    def __init__(self, spec: VideoSpec, root: Path, model_cache: Path, models: Dict[str, dict]):
        self.spec, self.root, self.cache, self.models = spec, Path(root), Path(model_cache), models

    def contracts(self) -> List[Contract]:
        s, root = self.spec, self.root
        det_sha = sha256_file(stages.model_path(str(s.detector["onnx"]), self.cache))
        rng = _range(s)
        panels = []
        for c in s.configs:
            model = model_of(root, c.compile)
            entry = self.models[model]
            kind, size, extra = model_input(root, entry)
            if kind == "topdown_crop":
                extra = {**extra, "detector_sha256": det_sha}
            clip = find_clip(root, s.take, s.camera, kind, size, rng, extra)
            refs = [f for f in root.glob(f"refs/{model}/*/ref.json") if json.loads(f.read_text())["clip_set"] == clip]
            if not refs:
                raise FileNotFoundError(f"no FP32 reference of {model} on clip {clip}: run ref-plan first")
            ref = _newest(refs, lambda f: f.stat().st_mtime)
            benches = []
            for f in root.glob(f"bench/{model}/*/bench.json"):
                b = json.loads(f.read_text())
                if (b["compile_key"] == c.compile and b["params"].get("clip_set") == clip
                        and b["platform"] == s.platform):
                    benches.append((b["created_on"].get("utc") or "", f))
            if not benches:
                raise FileNotFoundError(f"no chip keypoints of {c.compile} on clip {clip} ({s.platform}): "
                                        f"bench-plan --spec, bundle, VM 103, ingest first")
            bench = sorted(benches)[-1][1]
            panels.append(RenderPanel(compile=c.compile, label=c.label, model_name=model, layout=str(entry["layout"]),
                                      clip_set=clip, ref_key=ref.parent.name, bench_key=bench.parent.name))
        p = RenderParams(s.to_dict(), tuple(panels))
        return [Contract("render", RENDER_STAGES, p.to_params(), f"{s.name}_render", RENDER_REQUIRES, s.name)]


def _load(args) -> Tuple[VideoSpec, Path, Path, Dict[str, dict]]:
    import yaml
    spec = load_spec(args.spec)
    settings = load_settings(args.env)
    models = (yaml.safe_load(Path(spec.models_config).read_text()) or {}).get("models") or {}
    return spec, settings.artifact_root, settings.model_cache, models


class ClipPlanCommand(PlanCommand):
    name = "clip-plan"
    help = "plan the clips a video spec needs (one per model input; FP32 detector boxes for crops)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--spec", type=Path, required=True, help="pipekit/config/videos/<name>.yaml")

    def scheduler(self, args: argparse.Namespace) -> Scheduler:
        return ClipScheduler(*_load(args))


class RefPlanCommand(PlanCommand):
    name = "ref-plan"
    help = "plan the FP32 references a video spec needs (one per model, on its clip)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--spec", type=Path, required=True)

    def scheduler(self, args: argparse.Namespace) -> Scheduler:
        return RefScheduler(*_load(args))


class RenderPlanCommand(PlanCommand):
    name = "render-plan"
    help = "plan the video of a spec (records resolved now: clips, FP32 references, chip keypoints)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--env", type=Path, required=True)
        parser.add_argument("--spec", type=Path, required=True)

    def scheduler(self, args: argparse.Namespace) -> Scheduler:
        return RenderScheduler(*_load(args))
