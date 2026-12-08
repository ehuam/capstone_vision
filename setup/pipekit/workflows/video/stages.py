"""
Video workflows on VM 102 (plan: claude/video_workflow_plan_2026-12-08.org, section 4).

clip   RESOLVE -> DETECT -> BUILD
  RESOLVE  the take's manifest, rotation and rgb.csv; the frames in range; the detector ONNX (sha256 checked)
  DETECT   the FP32 person detector on every frame (calib-select's detector and rule: the highest-scoring person
           at least min_box_h tall); a frame without one keeps the previous box. Written once per take, camera,
           detector and range as boxes/<key>/boxes.json, shared by every clip of that take
  BUILD    decode again, preprocess exactly as the probe sets (letterbox or crop from the boxes), write the clip
           with store.write_set (role clip; calib.json last); outputs: the clip and the boxes record

ref    RESOLVE -> RUN -> RECORD
  RESOLVE  the clip (frames re-hashed) and the source ONNX (sha256 checked)
  RUN      the FP32 model on every clip frame (pipekit.inference, as calib-check); keypoints in model and frame px
  RECORD   refs/<model>/<key>/keypoints.npz and ref.json last; outputs.json
"""
import json
import os
import time
from pathlib import Path

import numpy as np

from pipekit.core.hashing import file_fact, sha256_file, sha256_json
from pipekit.core.outputs import place, write_outputs
from pipekit.core.stage import Stage
from pipekit.models.contract import Contract, HostInfo
from pipekit.models.stage import StageContext
from pipekit.models.video import (
    BOXES_SCHEMA,
    REF_RECORD_SCHEMA,
    ClipBoxes,
    ClipBuildTelemetry,
    ClipDetectTelemetry,
    ClipInputs,
    ClipParams,
    ClipResolveTelemetry,
    RefInputs,
    RefParams,
    RefRecord,
    RefRecordTelemetry,
    RefResolveTelemetry,
    RefRun,
    RefRunTelemetry,
)

from .core import carry_boxes, pick_person, read_rows, run_reference, select_frames


def model_path(p: str, model_cache: Path) -> Path:
    q = Path(os.path.expanduser(p))
    return q if q.is_absolute() else Path(model_cache) / q


# ---------------------------------------------------------------- clip

class ResolveClip(Stage):
    name = "clip_resolve"
    telemetry_type = ClipResolveTelemetry

    def run(self, ctx: StageContext, data: Contract) -> ClipInputs:
        from pipekit.workflows.calib.decode import upright_size

        t0, tel, p = time.monotonic(), self.telemetry, ClipParams.from_params(data.params)
        take_dir = Path(p.corpus) / p.take
        mpath = take_dir / "manifest.json"
        m = json.loads(mpath.read_text())
        s = (m.get("summary") or {}).get(p.camera) or {}
        if not s or s.get("error"):
            raise ValueError(f"{p.take}: camera {p.camera} missing or failed in the manifest")
        rotation = m["rotation"][p.camera]
        rows = read_rows(take_dir / p.camera / "rgb.csv")
        if len(rows) != int(s["rgb_frames"]):
            raise ValueError(f"{p.take}/{p.camera}: rgb.csv has {len(rows)} rows, manifest {s['rgb_frames']}")
        det = model_path(p.detector["onnx"], ctx.settings.model_cache)
        if sha256_file(det) != p.detector_sha256:
            raise ValueError(f"{det}: sha256 differs from the contract's detector_sha256")
        frames = select_frames(rows, p.range_s)
        tel.take, tel.frames, tel.rotation = p.take, len(frames), rotation
        tel.seconds = round(time.monotonic() - t0, 2)
        return ClipInputs(p, take_dir, m["session"], sha256_file(mpath), rotation, upright_size(rotation),
                          rows, frames, det)


class DetectClip(Stage):
    name = "clip_detect"
    telemetry_type = ClipDetectTelemetry

    def run(self, ctx: StageContext, data: ClipInputs) -> ClipBoxes:
        from pipekit.models.calib_list import DetectorConfig

        t0, tel, p = time.monotonic(), self.telemetry, data.params
        cfg = DetectorConfig.from_dict({**p.detector, "onnx": str(data.detector_path)})
        key_inputs = {"manifest_sha256": data.manifest_sha256, "take": p.take, "camera": p.camera,
                      "detector_sha256": p.detector_sha256,
                      "detector": {k: v for k, v in p.detector.items() if k != "onnx"},
                      "frames": [data.frames[0], data.frames[-1], len(data.frames)]}
        key = sha256_json(key_inputs)[:16]
        bdir = ctx.settings.artifact_root / "boxes" / key
        marker = bdir / "boxes.json"
        tel.boxes_key = key
        if marker.is_file():
            rec = json.loads(marker.read_text())
            boxes = {int(b["frame"]): {k: v for k, v in b.items() if k != "frame"} for b in rec["frames"]}
            tel.reused = True
        else:
            from pipekit.workflows.calib.decode import iter_frames
            from pipekit.workflows.calib.detect import PersonDetector

            detector, want, last = PersonDetector(cfg), set(data.frames), data.frames[-1]
            min_h = cfg.min_box_h * data.source_wh[1]
            picked, people = {}, {}
            for idx, frame in iter_frames(data.take_dir / p.camera / "rgb.h265", data.rotation):
                if idx > last:
                    break
                if idx in want:
                    picked[idx], people[idx] = pick_person(detector(frame), min_h)
            if len(picked) != len(want):
                raise RuntimeError(f"decoded {len(picked)} of {len(want)} clip frames")
            boxes = carry_boxes(data.frames, picked, people)
            bdir.mkdir(parents=True, exist_ok=True)
            counts = {s: sum(1 for b in boxes.values() if b["source"] == s) for s in ("detector", "carried", "carried_back")}
            rec = {"schema": BOXES_SCHEMA, "boxes_key": key, "inputs": key_inputs, "session": data.session,
                   "counts": counts, "several": sum(1 for b in boxes.values() if b["people"] > 1),
                   "frames": [{"frame": f, **boxes[f]} for f in data.frames],
                   "created_on": vars(HostInfo.current())}
            tmp = bdir / "boxes.json.tmp"
            tmp.write_text(json.dumps(rec, indent=1))
            os.replace(tmp, marker)
        tel.detected = sum(1 for b in boxes.values() if b["source"] == "detector")
        tel.carried = len(boxes) - tel.detected
        tel.several = sum(1 for b in boxes.values() if b["people"] > 1)
        tel.seconds = round(time.monotonic() - t0, 2)
        return ClipBoxes(data, key, bdir, boxes)


class BuildClip(Stage):
    name = "clip_build"
    telemetry_type = ClipBuildTelemetry

    def run(self, ctx: StageContext, data: ClipBoxes) -> dict:
        import cv2
        from pipekit.workflows.calib.decode import iter_frames
        from pipekit.workflows.calib.prep import letterbox, topdown_crop
        from pipekit.workflows.calib.store import write_set

        t0, tel = time.monotonic(), self.telemetry
        inp, p = data.inputs, data.inputs.params
        h, w = p.size
        pre = {"kind": p.prep, "size": [h, w], "layout": "NHWC", "color": "RGB", "dtype": "uint8",
               "rotation": inp.rotation, "source_size": list(inp.source_wh), "interp": "linear",
               "opencv": cv2.__version__, "take": p.take, "camera": p.camera,
               "range_s": None if p.range_s is None else list(p.range_s)}
        if p.prep == "yolo_letterbox":
            pre.update(pad_value=p.pad, centered=True)
        else:
            pre.update(padding=p.padding, border_value=0, aspect_fix=True, box_source=f"boxes/{data.boxes_key}",
                       detector_sha256=p.detector_sha256)
        pos = {f: i for i, f in enumerate(inp.frames)}
        frames = np.empty((len(inp.frames), h, w, 3), np.uint8)
        done, last = 0, inp.frames[-1]
        for idx, frame in iter_frames(inp.take_dir / p.camera / "rgb.h265", inp.rotation):
            if idx > last:
                break
            if idx not in pos:
                continue
            if p.prep == "yolo_letterbox":
                frames[pos[idx]] = letterbox(frame, h, w, p.pad)[0]
            else:
                frames[pos[idx]] = topdown_crop(frame, data.boxes[idx]["box"], h, w, p.padding)
            done += 1
        if done != len(inp.frames):
            raise RuntimeError(f"decoded {done} of {len(inp.frames)} clip frames")
        items = []
        for f in inp.frames:
            r, b = inp.rows[f], data.boxes[f]
            items.append({"session": inp.session, "take": p.take, "camera": p.camera, "frame": f,
                          "seq": int(r["seq"]), "ts_host": float(r["ts_host"]), "ts_dev": float(r["ts_dev"]),
                          "box": b["box"], "det_score": b["det_score"], "box_source": b["source"],
                          "people": b["people"]})
        rec, dest, created = write_set(ctx.settings.artifact_root, "clip", frames, inp.session, pre, items)
        del frames
        write_outputs(ctx, dest, data.boxes_dir)
        tel.set_key, tel.created, tel.shape = rec.set_key, created, list(rec.shape)
        tel.seconds = round(time.monotonic() - t0, 2)
        return rec.to_dict()


# ---------------------------------------------------------------- reference

class ResolveRef(Stage):
    name = "ref_resolve"
    telemetry_type = RefResolveTelemetry

    def run(self, ctx: StageContext, data: Contract) -> RefInputs:
        from pipekit.workflows.calib.store import set_dir, verify_set

        t0, tel, p = time.monotonic(), self.telemetry, RefParams.from_params(data.params)
        d = set_dir(ctx.settings.artifact_root, "clip", p.clip_set)
        clip = verify_set(d)                                            # re-hashes frames.npy
        onnx = model_path(p.onnx, ctx.settings.model_cache)
        if sha256_file(onnx) != p.onnx_sha256:
            raise ValueError(f"{onnx}: sha256 differs from the contract's onnx_sha256")
        tel.clip_frames = int(clip.shape[0])
        tel.seconds = round(time.monotonic() - t0, 2)
        return RefInputs(p, d, clip.to_dict(), onnx)


class RunRef(Stage):
    name = "ref_run"
    telemetry_type = RefRunTelemetry

    def run(self, ctx: StageContext, data: RefInputs) -> RefRun:
        from pipekit.inference.onnx_pose import YoloV8PoseModel, load_model
        from pipekit.models.inference import LAYOUT_SIZE, ModelSpec

        t0, tel, p = time.monotonic(), self.telemetry, data.params
        spec = ModelSpec(name=p.model_name, onnx=data.onnx_path, adapter=p.adapter, layout=p.layout,
                         colour=p.colour, mean=p.mean, std=p.std)
        model = YoloV8PoseModel(spec, conf=p.conf, iou=p.iou) if p.adapter == "yolov8_pose" else load_model(spec)
        frames = np.load(data.clip_dir / "frames.npy", mmap_mode="r")
        arrays = run_reference(model, frames, data.clip["items"], data.clip["preprocessing"],
                               LAYOUT_SIZE[p.layout], time.perf_counter)
        out = ctx.work_dir / "keypoints.npz"
        np.savez(out, **arrays)
        ms = arrays["infer_ms"]
        summary = {"frames": int(len(ms)), "no_person": int((arrays["people"] == 0).sum()),
                   "several": int((arrays["people"] > 1).sum()),
                   "infer_ms": {"p50": round(float(np.percentile(ms, 50)), 3),
                                "p95": round(float(np.percentile(ms, 95)), 3),
                                "mean": round(float(ms.mean()), 3)}}
        tel.frames, tel.no_person, tel.several = summary["frames"], summary["no_person"], summary["several"]
        tel.infer_ms_p50 = summary["infer_ms"]["p50"]
        tel.seconds = round(time.monotonic() - t0, 2)
        return RefRun(data, out, summary)


class RecordRef(Stage):
    name = "ref_record"
    telemetry_type = RefRecordTelemetry

    def run(self, ctx: StageContext, data: RefRun) -> RefRecord:
        import cv2
        import onnxruntime

        inp, root = data.inputs, ctx.settings.artifact_root
        p, clip = inp.params, inp.clip
        key_inputs = {"clip_set": p.clip_set, "clip_frames_sha256": clip["frames_sha256"],
                      "onnx_sha256": p.onnx_sha256, "adapter": p.adapter, "layout": p.layout, "colour": p.colour,
                      "mean": list(p.mean), "std": list(p.std), "conf": p.conf, "iou": p.iou}
        kp = file_fact(data.keypoints)
        pre = clip["preprocessing"]
        record = RefRecord(
            schema=REF_RECORD_SCHEMA, record_key=sha256_json(key_inputs)[:16], contract_key=ctx.contract.key,
            model_name=p.model_name, clip_set=p.clip_set, clip_frames_sha256=clip["frames_sha256"],
            take=pre.get("take"), camera=pre.get("camera"), onnx_sha256=p.onnx_sha256, adapter=p.adapter,
            layout=p.layout, colour=p.colour, normalization={"mean": list(p.mean), "std": list(p.std)},
            decode={"conf": p.conf, "iou": p.iou}, frames=data.summary["frames"], summary=data.summary,
            tools={"onnxruntime": onnxruntime.__version__, "numpy": np.__version__, "opencv": cv2.__version__},
            inputs=key_inputs, files={"keypoints.npz": {"sha256": kp.sha256, "bytes": kp.bytes}},
            created_on={"host": vars(ctx.host), "bundle_id": os.environ.get("PIPEKIT_BUNDLE_ID")})
        dest = root / "refs" / p.model_name / record.record_key
        dest.mkdir(parents=True, exist_ok=True)
        marker = dest / "ref.json"
        marker.unlink(missing_ok=True)
        place(data.keypoints, dest / "keypoints.npz")
        tmp = dest / "ref.json.tmp"
        tmp.write_text(json.dumps(record.to_dict(), indent=2, default=str))
        os.replace(tmp, marker)
        write_outputs(ctx, dest)
        self.telemetry.record_key, self.telemetry.record_path = record.record_key, str(marker)
        return record
