"""
kpt_probe: keypoint screen of DFC optimize records against FP32. One-off utility: it reads pipekit
records, splits and probe sets and writes nothing under ARTIFACT_ROOT.

For each optimize record (SimCC models: RTMPose, RTMW):
    FP32    probe frames -> split backbone.onnx -> cut tensors -> tail.onnx -> SimCC decode
    DFC     probe_outputs.npz native_i / quant_i -> cut layout -> tail.onnx -> SimCC decode
    gate    native vs FP32 at the cut (relative max abs); a failure means the comparison is wrong
            (layout, frames, normalization), not that quantization is bad
    metrics quantized vs FP32: keypoint error in pixels (median, p90, max, per group),
            mean score, row cosine at the cut

The frames go in exactly as the record's DFC run saw them (no colour swap: colour order is
calib-check's job), normalized with the record's own mean / std. Results go to a sink
(capstone_tools.sinks): a table, JSON lines or one JSON document.

Run from setup/ (torch-cuda: numpy, onnxruntime, yaml):
    python -m capstone_tools.kpt_probe --env pipekit/envs/ws.env \\
        --config pipekit/config/optimize_calib01.yaml [--tags TAGS.yaml] RECORD_DIR [RECORD_DIR ...]

Tag: the experiment's human name (e.g. "E2 dw16"), from the record's optimize.json (the
optimize YAML's overrides: tag:), else from a --tags file for records made before tags existed.

Exit status: 0 when every record is ok, 1 when any gate failed or any record could not be checked.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import socket
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pipekit.eval.metrics import group_medians, keypoint_error, rel_max_abs, row_cosine, summarize
from pipekit.models.inference import LAYOUTS, ModelSpec
from pipekit.models.kpt_eval import KPT_PROBE_SCHEMA, ErrorStats, Gate, KptProbeResult, ScoreStats

from capstone_tools.sinks import Column, make_sink

TOOL_NAME, TOOL_VERSION = "kpt_probe", "0.2.0"
GATE_REL = 1e-3          # native vs FP32 at the cut; float16 storage of the DFC outputs gives ~3e-4
BASE_SCRIPT = ("normalization", "model_optimization_flavor", "model_optimization_config")
SessionFactory = Callable[[Path], Any]


# ---------------------------------------------------------------- pure parts (tested without ONNX)

def script_extra(alls_text: str) -> Tuple[str, ...]:
    """Model-script lines beyond pipekit's base script (the experiment's script_extra)."""
    out = []
    for line in alls_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^(?:\w+\s*=\s*)?(\w+)\s*\(", line)
        if m and m.group(1) in BASE_SCRIPT:
            continue
        out.append(line)
    return tuple(out)


def dfc_to_cut(arr: np.ndarray, cut_shape: Sequence[int]) -> np.ndarray:
    """
    DFC output -> the split's cut tensor layout. cut_shape is the backbone ONNX output shape
    [1, R, C]. DFC stores it as (N, 1, C, R): the last two axes transposed (proven against
    onnxruntime, session_log_2026-12-01_06 section 2.5). (N, R, C) is accepted as is.
    """
    want = tuple(int(v) for v in cut_shape[1:])
    if len(want) != 2:
        raise ValueError(f"cut shape {list(cut_shape)}: expected [1, R, C]")
    if arr.ndim == 3 and arr.shape[1:] == want:
        return arr
    if arr.ndim == 4 and arr.shape[1] == 1 and arr.shape[2:] == want[::-1]:
        return arr[:, 0].transpose(0, 2, 1)
    raise ValueError(f"DFC output {arr.shape} does not fit cut {list(cut_shape)} as (N,1,C,R) or (N,R,C)")


def match_outputs(dfc: Mapping[str, np.ndarray], cuts: Mapping[str, Sequence[int]]) -> Dict[str, np.ndarray]:
    """
    Pair each DFC output with the one cut tensor its shape fits (RTMW has two, of different
    sizes). Refuses ambiguous or incomplete pairings rather than guess.
    """
    out: Dict[str, np.ndarray] = {}
    for key, arr in dfc.items():
        fits = []
        for name, shape in cuts.items():
            try:
                fits.append((name, dfc_to_cut(arr, shape)))
            except ValueError:
                pass
        shapes = {n: list(s) for n, s in cuts.items()}
        if not fits:
            raise ValueError(f"DFC output {key} {arr.shape} does not fit any cut tensor {shapes} "
                             f"as (N,1,C,R) or (N,R,C)")
        if len(fits) > 1:
            raise ValueError(f"DFC output {key} {arr.shape} is ambiguous: fits {[n for n, _ in fits]}")
        name, cut = fits[0]
        if name in out:
            raise ValueError(f"two DFC outputs fit cut tensor {name!r}")
        out[name] = cut
    if missing := set(cuts) - set(out):
        raise ValueError(f"no DFC output for cut tensors {sorted(missing)}")
    return out


def evaluate(fp_cut: Mapping[str, np.ndarray], native_cut: Mapping[str, np.ndarray],
             quant_cut: Mapping[str, np.ndarray], fp_kpts: np.ndarray, native_kpts: np.ndarray,
             quant_kpts: np.ndarray, groups: Mapping[str, Sequence[int]], gate_rel: float = GATE_REL):
    """-> (Gate, row cosine medians per cut, ErrorStats, ScoreStats). Keypoints (N, K, 3)."""
    rel = max(rel_max_abs(native_cut[n], fp_cut[n]) for n in fp_cut)
    native_px = float(keypoint_error(native_kpts, fp_kpts).max())
    gate = Gate(native_vs_fp_rel=float(rel), native_error_px_max=native_px,
                threshold_rel=float(gate_rel), passed=bool(rel <= gate_rel))
    cos = {n: float(np.median(row_cosine(quant_cut[n], fp_cut[n]))) for n in fp_cut}
    err = keypoint_error(quant_kpts, fp_kpts)
    errors = ErrorStats(**summarize(err), groups=group_medians(err, groups))
    score = ScoreStats(fp32_mean=float(fp_kpts[..., 2].mean()), native_mean=float(native_kpts[..., 2].mean()),
                       quant_mean=float(quant_kpts[..., 2].mean()))
    return gate, cos, errors, score


# ---------------------------------------------------------------- ONNX runs (per frame: batch 1)

def ort_session(path: Path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run_backbone(sess, frames: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> Dict[str, np.ndarray]:
    """uint8 (N, H, W, 3) -> {cut name: (N, R, C)}; normalization as the DFC model script's."""
    inp = sess.get_inputs()[0]
    h, w = inp.shape[2], inp.shape[3]
    if isinstance(h, int) and isinstance(w, int) and tuple(frames.shape[1:3]) != (h, w):
        raise ValueError(f"probe frames {frames.shape[1:3]} != backbone input {(h, w)}")
    names = [o.name for o in sess.get_outputs()]
    m, s = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    outs: Dict[str, List[np.ndarray]] = {n: [] for n in names}
    for f in frames:
        x = ((f.astype(np.float32) - m) / s).transpose(2, 0, 1)[None]
        for n, y in zip(names, sess.run(None, {inp.name: x})):
            outs[n].append(y[0])
    return {n: np.stack(v) for n, v in outs.items()}


def run_tail(sess, cuts: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """{cut name: (N, R, C)} -> simcc_x (N, K, Wr), simcc_y (N, K, Hr)."""
    in_names = [i.name for i in sess.get_inputs()]
    if set(in_names) != set(cuts):
        raise ValueError(f"tail inputs {in_names} != cut tensors {sorted(cuts)}")
    out_names = [o.name for o in sess.get_outputs()]
    pick = [out_names.index("simcc_x"), out_names.index("simcc_y")] \
        if {"simcc_x", "simcc_y"} <= set(out_names) else [0, 1]
    n = len(next(iter(cuts.values())))
    xs, ys = [], []
    for i in range(n):
        res = sess.run(None, {k: np.ascontiguousarray(cuts[k][i:i + 1], np.float32) for k in in_names})
        xs.append(res[pick[0]][0])
        ys.append(res[pick[1]][0])
    return np.stack(xs), np.stack(ys)


# ---------------------------------------------------------------- one record

def _tool_info() -> Dict[str, Any]:
    return {"name": TOOL_NAME, "version": TOOL_VERSION, "host": socket.gethostname(),
            "created_on": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}


def load_tags(path: Optional[Path]) -> Dict[str, str]:
    """--tags file: YAML mapping record_key -> tag, for records made before optimize.json had a tag."""
    if path is None:
        return {}
    import yaml
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping record_key -> tag")
    return {str(k): str(v) for k, v in raw.items()}


def resolve_tag(opt: Mapping[str, Any], tags: Mapping[str, str]) -> Tuple[str, str]:
    """-> (tag, note). The record's own tag wins over the --tags file; a disagreement is noted."""
    own, given = str(opt.get("tag") or ""), tags.get(str(opt.get("record_key")), "")
    if own and given and own != given:
        return own, f"tag {own!r} from optimize.json; --tags file says {given!r}"
    return own or given, ""


def identity(record_dir: Path, opt: Optional[Mapping[str, Any]] = None,
             tags: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The fields that name a record, from its optimize.json (best effort: missing keys -> None)."""
    record_dir = Path(record_dir)
    if opt is None:
        opt = json.loads((record_dir / "optimize.json").read_text())
    alls = record_dir / "model_script.alls"
    tag, _ = resolve_tag(opt, tags or {})
    return dict(schema=KPT_PROBE_SCHEMA, record_dir=str(record_dir), tag=tag, record_key=opt.get("record_key"),
                model_name=opt.get("model_name"), split_key=(opt.get("inputs") or {}).get("split_key"),
                probe_set=opt.get("probe_set"), opt_level=opt.get("opt_level"),
                script_extra=script_extra(alls.read_text()) if alls.exists() else ())


def probe_record(record_dir: Path, root: Path, models: Mapping[str, Any], model_cache: Path,
                 gate_rel: float = GATE_REL, session: SessionFactory = ort_session,
                 tags: Optional[Mapping[str, str]] = None) -> KptProbeResult:
    from pipekit.inference.onnx_pose import simcc_decode
    from pipekit.workflows.calib.store import FRAMES, set_dir, verify_set

    record_dir = Path(record_dir)
    opt = json.loads((record_dir / "optimize.json").read_text())
    base = identity(record_dir, opt, tags)
    _, tag_note = resolve_tag(opt, tags or {})
    model, split_key, probe = base["model_name"], base["split_key"], base["probe_set"]
    if not (model and split_key and probe):
        raise ValueError("optimize.json lacks model_name, inputs.split_key or probe_set")

    if model not in models:
        raise ValueError(f"{model} not under models: in the config")
    spec = ModelSpec.from_entry(model, models[model], model_cache)
    base["layout"] = spec.layout
    if spec.adapter != "simcc":
        raise ValueError(f"adapter {spec.adapter!r}: kpt_probe handles simcc only (YOLO decode not built)")

    split = root / "splits" / model / split_key
    for f in ("backbone.onnx", "tail.onnx"):
        if not (split / f).is_file():
            raise FileNotFoundError(f"{split / f} missing")
    pdir = set_dir(root, "probe", probe)
    cs = verify_set(pdir)                                  # re-hashes frames.npy
    if (want := opt.get("inputs", {}).get("probe_frames_sha256")) and want != cs.frames_sha256:
        raise ValueError(f"probe set {probe}: frames sha {cs.frames_sha256[:16]} != record's {want[:16]}")

    npz = np.load(record_dir / "probe_outputs.npz")
    native = {k: npz[k] for k in sorted(npz.files) if k.startswith("native_")}
    quant = {k: npz[k] for k in sorted(npz.files) if k.startswith("quant_")}
    if not native or sorted(k[7:] for k in native) != sorted(k[6:] for k in quant):
        raise ValueError(f"probe_outputs.npz: native_/quant_ arrays do not pair up ({npz.files})")
    n = len(next(iter(native.values())))
    frames = np.load(pdir / FRAMES)[:n]
    if len(frames) != n:
        raise ValueError(f"probe set has {len(frames)} frames, DFC outputs {n}")

    bb, tail = session(split / "backbone.onnx"), session(split / "tail.onnx")
    cuts = {o.name: o.shape for o in bb.get_outputs()}
    norm = opt["normalization"]
    fp_cut = run_backbone(bb, frames, norm["mean"], norm["std"])
    native_cut, quant_cut = match_outputs(native, cuts), match_outputs(quant, cuts)

    hw = tuple(frames.shape[1:3])
    kp = {name: simcc_decode(*run_tail(tail, c), hw)
          for name, c in (("fp", fp_cut), ("native", native_cut), ("quant", quant_cut))}
    groups = LAYOUTS[spec.layout]
    gate, cos, errors, score = evaluate(fp_cut, native_cut, quant_cut, kp["fp"], kp["native"],
                                        kp["quant"], groups, gate_rel)
    return KptProbeResult(**base, status="ok" if gate.passed else "gate_failed", n_frames=n, gate=gate,
                          row_cosine_median=cos, error_px=errors, score=score,
                          message="; ".join(m for m in (
                              "" if gate.passed else "native differs from FP32: metrics not trustworthy",
                              tag_note) if m),
                          tool=_tool_info())


def probe_or_error(record_dir: Path, *args, **kwargs) -> KptProbeResult:
    """probe_record, with any failure turned into an error result so the other records still run."""
    try:
        return probe_record(record_dir, *args, **kwargs)
    except Exception as e:                                  # reported in the result, not raised
        try:
            base = identity(record_dir, tags=kwargs.get("tags"))
        except Exception:
            base = dict(schema=KPT_PROBE_SCHEMA, record_dir=str(record_dir))
        return KptProbeResult(**base, status="error", message=f"{type(e).__name__}: {e}", tool=_tool_info())


# ---------------------------------------------------------------- command line

def _f2(v: float) -> str:
    return f"{v:.2f}"


def _last_cell(d: Mapping[str, Any]) -> str:
    """the experiment's extra script lines; the message instead when the record is not ok"""
    if d.get("status") != "ok":
        return d.get("message") or ""
    extra = d.get("script_extra") or []
    text = " | ".join(extra) if extra else "(base)"
    return f"{text}  [{d['message']}]" if d.get("message") else text


COLUMNS = [
    Column("tag", "tag", 18, align="<"),
    Column("record", "record_key", 16, align="<"),
    Column("model", "model_name", 18, align="<"),
    Column("L", "opt_level", 2),
    Column("status", "status", 11, align="<"),
    Column("gate_rel", "gate.native_vs_fp_rel", 8, "{:.1e}"),
    Column("cos", "row_cosine_median", 5, lambda d: f"{min(d.values()):.2f}" if d else "-"),
    Column("px_med", "error_px.median", 7, _f2),
    Column("px_p90", "error_px.p90", 7, _f2),
    Column("body", "error_px.groups.body", 7, _f2),
    Column("ankles", "error_px.groups.ankles", 7, _f2),
    Column("feet", "error_px.groups.feet", 7, _f2),
    Column("sc_fp", "score.fp32_mean", 6, _f2),
    Column("sc_q", "score.quant_mean", 6, _f2),
    Column("script_extra / message", ".", 60, lambda d: _last_cell(d), "<"),
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m capstone_tools.kpt_probe",
                                description="keypoint screen of DFC optimize records against FP32 (read-only)")
    p.add_argument("records", nargs="+", type=Path, help="optimize record directories")
    p.add_argument("--env", type=Path, required=True, help="pipekit env file (ARTIFACT_ROOT, model cache)")
    p.add_argument("--config", type=Path, required=True, help="optimize YAML with the models: entries")
    p.add_argument("--out", choices=("table", "jsonl", "json"), default="table")
    p.add_argument("--out-path", type=Path, help="file for jsonl / json (jsonl without it: stdout)")
    p.add_argument("--also", choices=("table",), help="also print the table (with a file output)")
    p.add_argument("--gate-rel", type=float, default=GATE_REL, help=f"native vs FP32 limit (default {GATE_REL})")
    p.add_argument("--tags", type=Path, help="YAML record_key -> tag, for records without a tag in optimize.json")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    import yaml
    from pipekit.core.settings import load_settings

    args = build_parser().parse_args(argv)
    settings = load_settings(args.env)
    root = Path(settings.artifact_root)
    model_cache = Path(getattr(settings, "model_cache", "."))
    models = (yaml.safe_load(args.config.read_text()) or {}).get("models") or {}
    tags = load_tags(args.tags)
    try:
        sink = make_sink(args.out, args.out_path, COLUMNS, also_table=args.also == "table")
    except ValueError as e:
        raise SystemExit(f"[kpt_probe] {e}")
    header = {"tool": _tool_info(), "config": str(args.config), "env": str(args.env),
              "artifact_root": str(root), "gate_rel": args.gate_rel, "tags": str(args.tags) if args.tags else None,
              "records": [str(r) for r in args.records]}
    counts = {s: 0 for s in ("ok", "gate_failed", "error")}
    sink.open(header)
    try:
        for rec in args.records:
            res = probe_or_error(rec, root, models, model_cache, args.gate_rel, tags=tags)
            counts[res.status] += 1
            sink.write(res)
            if res.status == "error" and args.out != "table" and args.also != "table":
                print(f"[kpt_probe] {rec}: {res.message}", file=sys.stderr)
    finally:
        sink.close()
    print(f"[kpt_probe] ok {counts['ok']}, gate_failed {counts['gate_failed']}, error {counts['error']}",
          file=sys.stderr)
    return 0 if counts["gate_failed"] == counts["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
