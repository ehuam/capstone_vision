"""
calib-check: run one FP32 model over one calibration or probe set and judge the set.

    yolov8_pose  letterboxed sets: frames with exactly one person
    simcc        crop sets: body score (unless the model's rule is off), feet against body,
                 scores with channels as stored and swapped (information; warning if swapped wins)
    any set      colour order: the model's declared order equals the set's recorded one;
                 per-channel pixel mean and std (for the "close to evaluation footage" check)
"""
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from pipekit.core.hashing import sha256_file
from pipekit.models.calib import CalibSet
from pipekit.models.calib_check import CHECK_SCHEMA, CheckRecord, CheckRules
from pipekit.models.contract import HostInfo
from pipekit.models.inference import LAYOUTS, ModelSpec
from pipekit.inference import PoseModel, YoloV8PoseModel

from .store import FRAMES


def pixel_stats(frames: np.ndarray) -> Dict[str, List[float]]:
    f = frames.reshape(-1, 3).astype(np.float64)
    return {"mean": [round(v, 2) for v in f.mean(0)], "std": [round(v, 2) for v in f.std(0)]}


def check_yolo(model: YoloV8PoseModel, frames: np.ndarray, rules: CheckRules
               ) -> Tuple[Dict, Dict[str, bool], List[str]]:
    model.conf = rules.person_conf
    counts, person, kpt = [], [], []
    for f in frames:
        people = model(f)
        counts.append(len(people))
        if people:
            person.append(people[0].score)
            kpt.append(float(people[0].keypoints[:, 2].mean()))
    counts = np.array(counts)
    one = float((counts == 1).mean())
    results = {"frames_one_person": int((counts == 1).sum()), "frames_none": int((counts == 0).sum()),
               "frames_several": int((counts > 1).sum()), "one_person_frac": round(one, 4),
               "mean_person_score": round(float(np.mean(person)), 4) if person else None,
               "mean_keypoint_score": round(float(np.mean(kpt)), 4) if kpt else None}
    return results, {"one_person": one >= rules.min_one_person_frac}, []


def _group_scores(model: PoseModel, frames: np.ndarray) -> Dict[str, float]:
    scores = np.stack([model(f)[0].keypoints[:, 2] for f in frames])          # (N, K)
    return {g: round(float(scores[:, list(ix)].mean()), 4)
            for g, ix in LAYOUTS[model.spec.layout].items()}


def check_simcc(model: PoseModel, frames: np.ndarray, rules: CheckRules
                ) -> Tuple[Dict, Dict[str, bool], List[str]]:
    stored = _group_scores(model, frames)
    swapped = _group_scores(model, frames[..., ::-1])
    margin = round(stored["body"] - swapped["body"], 4)
    results = {"stored_order": stored, "swapped_order": swapped, "order_margin": margin}
    checks = {}
    if rules.min_body_score is not None:
        checks["body_score"] = stored["body"] >= rules.min_body_score
    warnings = []
    if margin < 0:
        warnings.append(f"channels swapped score higher than as stored (body {swapped['body']} > {stored['body']})")
    if "feet" in stored:
        ratio = round(stored["feet"] / stored["body"], 4) if stored["body"] > 0 else 0.0
        results["feet_body_ratio"] = ratio
        if ratio < rules.feet_ratio_warn:
            warnings.append(f"feet / body score {ratio} < {rules.feet_ratio_warn}")
    return results, checks, warnings


def run_check(spec: ModelSpec, cs: CalibSet, set_dir: Path, rules: CheckRules,
              model: PoseModel, env: Dict[str, str]) -> CheckRecord:
    frames = np.load(set_dir / FRAMES)
    if spec.adapter == "yolov8_pose":
        results, checks, warnings = check_yolo(model, frames, rules)
    else:
        results, checks, warnings = check_simcc(model, frames, rules)
    set_colour = str(cs.preprocessing.get("color", "")).lower()
    results["colour"] = {"model": spec.colour, "set": set_colour or None}
    checks["colour_order"] = set_colour == spec.colour        
    results["pixels"] = pixel_stats(frames)
    return CheckRecord(
        schema=CHECK_SCHEMA, set_key=cs.set_key, role=cs.role, frames_sha256=cs.frames_sha256,
        frames=int(frames.shape[0]), model_name=spec.name, onnx_sha256=sha256_file(spec.onnx),
        adapter=spec.adapter, layout=spec.layout,
        normalization={"mean": list(spec.mean), "std": list(spec.std)},
        rules=asdict(rules),
        results=results, checks=checks, warnings=warnings, passed=all(checks.values()),
        env=env, created_on=vars(HostInfo.current()))
