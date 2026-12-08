"""
render workflow (VM 102): RESOLVE -> DRAW -> RECORD   (plan: claude/video_workflow_plan_2026-12-08.org, section 5)

RESOLVE  the spec's records: clips, FP32 references, chip keypoints (bench mode clip); files checked against their
         records' sha256; the take's manifest (header)
DRAW     decode the take upright; per frame: header, three panels (INT8 over FP32 on one fixed crop of the take),
         live metrics, the trace-joint graphs with a cursor, footer; piped into ffmpeg; stills as PNG
RECORD   renders/<name>/<key>/ video.mp4, stills/, render.json last (every summary number shown); outputs.json
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from pipekit.core.hashing import file_fact, sha256_file, sha256_json
from pipekit.core.outputs import place, write_outputs
from pipekit.core.stage import Stage
from pipekit.eval.frame_map import to_frame
from pipekit.models.contract import Contract
from pipekit.models.stage import StageContext
from pipekit.models.video import (
    RENDER_RECORD_SCHEMA,
    RenderDrawTelemetry,
    RenderInputs,
    RenderParams,
    RenderRecordTelemetry,
    RenderResolveTelemetry,
    RenderRun,
    VideoSpec,
)

from . import render as R

DEFAULTS = {"trace_joints": ["right_ankle"], "jitter_window_s": 1.0, "size": [1920, 1080], "encoder": "libx264",
            "crf": 18, "stills_s": [], "still_pct_box": 0.5, "spike_pct_box": 1.0, "still_trim_s": 1.5}


def _git_commit():
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _checked_npz(d: Path, name: str, record: dict) -> dict:
    f = d / name
    want = (record.get("files") or {}).get(name, {}).get("sha256")
    if want is None or sha256_file(f) != want:
        raise ValueError(f"{f}: sha256 differs from its record (or is not listed)")
    with np.load(f, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class ResolveRender(Stage):
    name = "render_resolve"
    telemetry_type = RenderResolveTelemetry

    def run(self, ctx: StageContext, data: Contract) -> RenderInputs:
        t0, tel = time.monotonic(), self.telemetry
        p = RenderParams.from_params(data.params)
        spec = VideoSpec.from_dict(p.spec)
        root = ctx.settings.artifact_root
        take_dir = Path(spec.corpus) / spec.take
        manifest = json.loads((take_dir / "manifest.json").read_text())
        clips, fp32, int8, frames = {}, [], [], None
        for pan in p.panels:
            if pan.clip_set not in clips:
                clips[pan.clip_set] = json.loads((root / "clips" / pan.clip_set / "calib.json").read_text())
            clip = clips[pan.clip_set]
            fr = [int(it["frame"]) for it in clip["items"]]
            if frames is None:
                frames = fr
            elif fr != frames:
                raise ValueError(f"clip {pan.clip_set} covers other frames than the first panel's clip")
            rdir = root / "refs" / pan.model_name / pan.ref_key
            ref = json.loads((rdir / "ref.json").read_text())
            if ref["clip_set"] != pan.clip_set:
                raise ValueError(f"ref {pan.ref_key} is on clip {ref['clip_set']}, not {pan.clip_set}")
            fp32.append(_checked_npz(rdir, "keypoints.npz", ref))
            bdir = root / "bench" / pan.model_name / pan.bench_key
            bench = json.loads((bdir / "bench.json").read_text())
            if bench["params"].get("clip_set") != pan.clip_set:
                raise ValueError(f"bench {pan.bench_key} is not a clip record of {pan.clip_set}")
            q = _checked_npz(bdir, "keypoints_clip.npz", bench)
            q.update({f"t_{k}": v for k, v in _checked_npz(bdir, "timings_single_clip.npz", bench).items()})
            q["record"] = {k: bench[k] for k in ("platform", "module_serial", "hailort_version", "environment_id")}
            int8.append(q)
        tel.panels, tel.frames = len(p.panels), len(frames)
        tel.seconds = round(time.monotonic() - t0, 2)
        return RenderInputs(p, spec, take_dir, manifest, clips, fp32, int8, _git_commit())


class DrawRender(Stage):
    name = "render_draw"
    telemetry_type = RenderDrawTelemetry

    def run(self, ctx: StageContext, data: RenderInputs) -> RenderRun:
        import cv2
        from pipekit.workflows.calib.decode import iter_frames

        t0, tel = time.monotonic(), self.telemetry
        spec, p = data.spec, data.params
        opt = {**DEFAULTS, **spec.render}
        joint = R.JOINTS[opt["trace_joints"][0]]
        window = max(2, int(round(float(opt["jitter_window_s"]) * 30)))
        clip0 = data.clips[p.panels[0].clip_set]
        items0 = clip0["items"]
        frames = [int(it["frame"]) for it in items0]
        box_h = np.array([it["box"][3] - it["box"][1] for it in items0], float)
        rotation = clip0["preprocessing"]["rotation"]
        lay = R.Layout(opt["size"], len(p.panels), R.crop_region([it["box"] for it in items0],
                                                                 clip0["preprocessing"]["source_size"]))
        series, summaries, backs = [], [], []
        for i, pan in enumerate(p.panels):
            clip = data.clips[pan.clip_set]
            fp = data.fp32[i]["kp_frame"].astype(np.float64)
            q = to_frame(data.int8[i]["keypoints"][..., :2], clip["preprocessing"], clip["items"])
            s = R.summarize(q, fp, box_h, joint, window, float(opt["still_pct_box"]), float(opt["spike_pct_box"]),
                            int(round(float(opt["still_trim_s"]) * 30)))
            chip_ms = (data.int8[i]["t_t_decode"] - data.int8[i]["t_t_send"]) / 1e6
            s["chip_ms"], s["fp"], s["q"] = chip_ms, fp, q
            s0 = int(s["still_from"])
            back, xs = R.trace_background(lay, i, s["joint_fp32_y"], s["joint_int8_y"], s0, s["spike"],
                                          f"{opt['trace_joints'][0]} height: FP32 white, INT8 orange, spikes red")
            series.append(s)
            backs.append((back, xs))
            summaries.append({
                "compile": pan.compile, "label": pan.label, "model_name": pan.model_name,
                "error_px": R.stats(s["err_px"]), "error_pct_box": R.stats(s["err_pct"]),
                "error_px_still": R.stats(s["err_px"][s0:]),
                "still_from_frame": s0, "still_seconds": round((len(fp) - s0) / 30.0, 2),
                "still_jitter_px": {"fp32": round(R.still_jitter(fp[:, joint], s0), 3),
                                    "int8": round(R.still_jitter(q[:, joint], s0), 3)},
                "spikes": int(s["spike"].sum()), "chip_ms": R.stats(chip_ms),
                "no_person": {"fp32": int((data.fp32[i]["people"] == 0).sum()),
                              "int8": int((data.int8[i]["people"] == 0).sum())}})

        m, rec0 = data.manifest, data.int8[0]["record"]
        head1 = (f"{m.get('session')} | take {m.get('take')} {m.get('move')} | {spec.camera} camera | "
                 f"facing {m.get('orientation')}")
        head2 = (f"INT8 on Hailo-8, {rec0['platform']} (VM 103 edge proxy), module {rec0['module_serial']} | "
                 f"FP32: ONNX Runtime on VM 102 | white = FP32, orange = INT8")
        foot = (f"spec {spec.name} | clips {', '.join(k[:8] for k in data.clips)} | refs "
                f"{', '.join(x.ref_key[:8] for x in p.panels)} | bench {', '.join(x.bench_key[:8] for x in p.panels)}"
                f" | git {(data.git_commit or 'unknown')[:8]} | render {R.RENDER_VERSION}")

        out = ctx.work_dir / "render"
        (out / "stills").mkdir(parents=True, exist_ok=True)
        video = out / "video.mp4"
        enc = str(opt["encoder"])
        q_args = ["-crf", str(opt["crf"]), "-preset", "medium"] if enc == "libx264" else ["-cq", str(opt["crf"]), "-preset", "p5"]
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{lay.w}x{lay.h}",
               "-r", "30", "-i", "-", "-c:v", enc, *q_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        still_frames = {int(round(float(t) * 30)) for t in opt["stills_s"]}
        s0 = int(series[0]["still_from"])
        if s0 < len(frames):
            still_frames.add(s0 + (len(frames) - s0) // 2)               # one frame in the middle of the end still
        pos = {f: i for i, f in enumerate(frames)}
        x0, y0, x1, y1 = lay.crop
        stills, n = [], 0
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for idx, rgb in iter_frames(data.take_dir / spec.camera / "rgb.h265", rotation):
                if idx not in pos:
                    if idx > frames[-1]:
                        break
                    continue
                i = pos[idx]
                img = cv2.resize(cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2BGR),
                                 (lay.iw, lay.ih), interpolation=cv2.INTER_AREA)
                c = np.zeros((lay.h, lay.w, 3), np.uint8)
                R.text(c, head1 + f" | {i / 30.0:6.2f} s | frame {i + 1}/{len(frames)}", 14, 28, 0.7)
                R.text(c, head2, 14, 56, 0.55, (190, 190, 190))
                for k, (pan, s) in enumerate(zip(p.panels, series)):
                    px = k * lay.pw
                    c[lay.iy:lay.iy + lay.ih, px + lay.ix:px + lay.ix + lay.iw] = img
                    kk = s["fp"].shape[1]
                    R.draw_skeleton(c, lay.to_canvas(s["fp"][i], k), R.FP32_BGR, 3, kk)
                    R.draw_skeleton(c, lay.to_canvas(s["q"][i], k), R.INT8_BGR, 2, kk)
                    people = None
                    if pan.layout == "coco17":
                        people = (int(data.fp32[k]["people"][i]), int(data.int8[k]["people"][i]))
                    lines = R.per_frame_lines(pan.label, s["err_px"][i], s["err_pct"][i], s["jit_fp32"][i],
                                              s["jit_int8"][i], s["chip_ms"][i] if i < len(s["chip_ms"]) else np.nan, people)
                    for j, line in enumerate(lines):
                        R.text(c, line, px + 14, lay.header + 24 + j * 24, 0.62 if j == 0 else 0.52,
                               (255, 255, 255) if j == 0 else (220, 220, 220), 2 if j == 0 else 1)
                    back, xs = backs[k]
                    strip = back.copy()
                    cx = int(xs[i])
                    cv2.line(strip, (cx, 18), (cx, lay.strip - 2), R.CURSOR_BGR, 1)
                    c[lay.sy:lay.sy + lay.strip, px:px + lay.pw] = strip
                R.text(c, foot, 14, lay.h - 12, 0.45, (160, 160, 160))
                proc.stdin.write(c.tobytes())
                if i in still_frames:
                    f = out / "stills" / f"frame_{i:05d}.png"
                    cv2.imwrite(str(f), c)
                    stills.append(f)
                n += 1
        finally:
            proc.stdin.close()
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg rc={rc}: {proc.stderr.read().decode(errors='replace')[-500:]}")
        if n != len(frames):
            raise RuntimeError(f"rendered {n} of {len(frames)} frames")
        tel.frames, tel.encoder, tel.video_bytes = n, enc, video.stat().st_size
        tel.seconds = round(time.monotonic() - t0, 2)
        return RenderRun(data, video, stills, summaries, tel.seconds)


class RecordRender(Stage):
    name = "render_record"
    telemetry_type = RenderRecordTelemetry

    def run(self, ctx: StageContext, data: RenderRun) -> dict:
        p, spec, root = data.inputs.params, data.inputs.spec, ctx.settings.artifact_root
        key = sha256_json({"params": p.to_params(), "render_version": R.RENDER_VERSION})[:16]
        dest = root / "renders" / spec.name / key
        (dest / "stills").mkdir(parents=True, exist_ok=True)
        marker = dest / "render.json"
        marker.unlink(missing_ok=True)
        place(data.video, dest / "video.mp4")
        files = {"video.mp4": file_fact(dest / "video.mp4")}
        for s in data.stills:
            place(s, dest / "stills" / s.name)
            files[f"stills/{s.name}"] = file_fact(dest / "stills" / s.name)
        record = {
            "schema": RENDER_RECORD_SCHEMA, "record_key": key, "contract_key": ctx.contract.key,
            "render_version": R.RENDER_VERSION, "spec": p.spec, "panels_in": [vars(x) for x in p.panels],
            "panels": data.panels, "take": spec.take, "camera": spec.camera, "git_commit": data.inputs.git_commit,
            "seconds": data.seconds, "files": {n: {"sha256": f.sha256, "bytes": f.bytes} for n, f in files.items()},
            "created_on": {"host": vars(ctx.host)}}
        tmp = dest / "render.json.tmp"
        tmp.write_text(json.dumps(record, indent=2, default=str))
        os.replace(tmp, marker)
        write_outputs(ctx, dest)
        self.telemetry.record_key, self.telemetry.record_path = key, str(marker)
        return record
