"""
chip_read: read a chip_pilot.sh output folder and summarize each HEF. One-off utility (VM 102); it reads the
copied results and the hef_index JSONL and writes nothing under ARTIFACT_ROOT.

Per HEF folder (<UTC>_<label>/):
    identity    HEF sha256 (inputs.sha256) joined to the index: model, level, ratio, compile and optimize keys
    contexts    from parse-hef, checked against the index (compile.json)
    speed       FPS (benchmark streaming), hw_only FPS, chip latency, overall latency (run); mean over repeats
                and the repeat spread (max - min) / mean in %
    power       average power per repeat (benchmark and run), idle power before the HEF, temperature at the
                start (warm-up) and during the runs (run's average and maximum)
    derived     FPS x chip latency (about 1: frames do not overlap on the chip); energy per frame, total
                and above idle (mJ)
    steps       every step's exit code (steps.tsv); a non-zero code is reported
Drift HEFs (labels ending _drift<k>) are summarized again together: their FPS across the run, and power
against temperature (least squares, W per C), which says how much heat alone moves power.

Run from setup/ (torch-cuda):
    python -m capstone_tools.chip_read RUN_DIR --index ~/dfc-test/hef_index.jsonl \\
        [--out jsonl --out-path RUN_DIR/summary.jsonl --also table]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Mapping, Optional, Sequence

from capstone_tools.sinks import Column, make_sink

TOOL_NAME, TOOL_VERSION = "chip_read", "0.1.0"
SPREAD_FLAG_PCT = 1.0            # FPS repeat spread above this is noted (pilot: about 0.2 %)


def _num(v: Any) -> Optional[float]:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def read_csv_row(path: Path) -> Dict[str, Optional[float]]:
    """hailortcli --csv: a header and one row per network; the first data row, numeric where possible."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: no data row")
    return {k: (_num(v) if k not in ("net_name", "status_description") else v) for k, v in rows[0].items()}


def parse_contexts(text: str) -> Optional[int]:
    """parse-hef: 'Multi Context - Number of contexts: 3'; a single-context HEF -> 1."""
    if m := re.search(r"Number of contexts:\s*(\d+)", text):
        return int(m.group(1))
    if re.search(r"Single Context", text, re.I):
        return 1
    return None


def parse_idle(text: str) -> Optional[float]:
    m = re.search(r"Average value \(W\):\s*([0-9.]+)", text)
    return float(m.group(1)) if m else None


def _stats(vals: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    v = [x for x in vals if x is not None]
    if not v:
        return {"mean": None, "spread_pct": None}
    m = mean(v)
    return {"mean": m, "spread_pct": (max(v) - min(v)) / m * 100 if m else None}


def read_hef_dir(d: Path, index: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    label = d.name.split("_", 1)[1] if "_" in d.name else d.name
    sha_line = (d / "inputs.sha256").read_text().split("\n")[0].split()
    hef_sha = sha_line[0] if sha_line else None
    ix = index.get(hef_sha or "", {})
    steps = []
    if (d / "steps.tsv").exists():
        with open(d / "steps.tsv", newline="") as f:
            steps = list(csv.DictReader(f, delimiter="\t"))
    failed = [s["step"] for s in steps if s.get("rc") not in ("0", 0)]
    ctx = parse_contexts((d / "parse_hef.txt").read_text()) if (d / "parse_hef.txt").exists() else None
    idle = parse_idle((d / "idle_power.txt").read_text()) if (d / "idle_power.txt").exists() else None
    warm = read_csv_row(d / "warmup.csv") if (d / "warmup.csv").exists() else {}
    bench = [read_csv_row(p) for p in sorted(d.glob("benchmark_*.csv"))]
    run = [read_csv_row(p) for p in sorted(d.glob("run_*.csv"))]

    fps = _stats([b.get("fps") for b in bench])
    hw_fps = _stats([b.get("hw_only_fps") for b in bench])
    lat = _stats([r.get("hw_latency") for r in run] or [b.get("hw_latency") for b in bench])
    overall = _stats([r.get("overall_latency") for r in run])
    p_bench = _stats([b.get("average_power") for b in bench])
    p_run = _stats([r.get("average_power") for r in run])
    t_run = _stats([r.get("average_temp") for r in run])
    t_max = max([r["max_temp"] for r in run if r.get("max_temp") is not None], default=None)
    notes = []
    if failed:
        notes.append(f"steps failed: {failed}")
    if ix and ctx is not None and ix.get("contexts") is not None and ctx != ix["contexts"]:
        notes.append(f"contexts: HEF {ctx}, record {ix['contexts']}")
    if not ix:
        notes.append("HEF not in the index")
    if fps["spread_pct"] is not None and fps["spread_pct"] > SPREAD_FLAG_PCT:
        notes.append(f"FPS spread {fps['spread_pct']:.2f} %")
    f, w = fps["mean"], p_bench["mean"]
    return dict(
        label=label, dir=d.name, hef_sha256=hef_sha, drift=bool(re.search(r"_drift\d+$", label)),
        model_name=ix.get("model_name"), opt_level=ix.get("opt_level"), ratio_requested=ix.get("ratio_requested"),
        compile_key=ix.get("compile_key"), optimize_key=ix.get("optimize_key"), tag=ix.get("tag"),
        contexts=ctx, contexts_record=ix.get("contexts"), reps=len(bench),
        fps=f, fps_spread_pct=fps["spread_pct"], hw_only_fps=hw_fps["mean"],
        hw_latency_ms=lat["mean"], overall_latency_ms=overall["mean"],
        fps_x_latency=(f * lat["mean"] / 1000) if f and lat["mean"] else None,
        power_w=w, power_spread_pct=p_bench["spread_pct"], power_run_w=p_run["mean"], idle_w=idle,
        temp_start_c=warm.get("average_temp") or warm.get("min_temp"), temp_c=t_run["mean"], temp_max_c=t_max,
        mj_per_frame=(w / f * 1000) if f and w else None,
        mj_above_idle=((w - idle) / f * 1000) if f and w and idle is not None else None,
        steps_failed=failed, notes="; ".join(notes))


def drift_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """FPS of the drift HEF across the run, and power against temperature (W per C, least squares)."""
    d = [r for r in rows if r.get("drift") and r.get("fps")]
    if not d:
        return {}
    fps = [r["fps"] for r in d]
    out = {"n": len(d), "fps_min": min(fps), "fps_max": max(fps),
           "fps_spread_pct": (max(fps) - min(fps)) / mean(fps) * 100}
    pts = [(r["temp_c"], r["power_w"]) for r in d if r.get("temp_c") is not None and r.get("power_w") is not None]
    if len(pts) >= 2 and len({t for t, _ in pts}) > 1:
        tm, pm = mean(t for t, _ in pts), mean(p for _, p in pts)
        out["w_per_c"] = sum((t - tm) * (p - pm) for t, p in pts) / sum((t - tm) ** 2 for t, _ in pts)
        out["temp_range_c"] = (min(t for t, _ in pts), max(t for t, _ in pts))
    return out


def load_index(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return {r["hef_sha256"]: r for r in rows if r.get("hef_sha256")}


def read_run(run_dir: Path, index: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    dirs = sorted(p for p in Path(run_dir).iterdir() if p.is_dir() and (p / "inputs.sha256").exists())
    return [read_hef_dir(d, index) for d in dirs]


def _f(fmt):
    return lambda v: fmt.format(v)


COLUMNS = [
    Column("label", "label", 34, align="<"),
    Column("ctx", "contexts", 3),
    Column("fps", "fps", 7, _f("{:.2f}")),
    Column("spr%", "fps_spread_pct", 5, _f("{:.2f}")),
    Column("lat_ms", "hw_latency_ms", 6, _f("{:.2f}")),
    Column("all_ms", "overall_latency_ms", 6, _f("{:.2f}")),
    Column("fpsxl", "fps_x_latency", 5, _f("{:.2f}")),
    Column("W", "power_w", 5, _f("{:.2f}")),
    Column("idleW", "idle_w", 5, _f("{:.3f}")),
    Column("t0_C", "temp_start_c", 5, _f("{:.1f}")),
    Column("t_C", "temp_c", 5, _f("{:.1f}")),
    Column("mJ/f", "mj_per_frame", 6, _f("{:.1f}")),
    Column("mJ>idle", "mj_above_idle", 7, _f("{:.1f}")),
    Column("notes", "notes", 40, align="<"),
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m capstone_tools.chip_read",
                                description="summarize a chip_pilot.sh output folder (read-only)")
    p.add_argument("run_dir", type=Path, help="chip_pilot.sh OUTDIR (copied back to VM 102)")
    p.add_argument("--index", type=Path, required=True, help="hef_index JSONL")
    p.add_argument("--out", choices=("table", "jsonl", "json"), default="table")
    p.add_argument("--out-path", type=Path)
    p.add_argument("--also", choices=("table",))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rows = read_run(args.run_dir, load_index(args.index))
    try:
        sink = make_sink(args.out, args.out_path, COLUMNS, also_table=args.also == "table")
    except ValueError as e:
        raise SystemExit(f"[chip_read] {e}")
    sink.open({"tool": {"name": TOOL_NAME, "version": TOOL_VERSION}, "run_dir": str(args.run_dir)})
    try:
        for r in rows:
            sink.write(r)
    finally:
        sink.close()
    if ds := drift_summary(rows):
        msg = (f"[chip_read] drift HEF: {ds['n']} runs, FPS {ds['fps_min']:.2f}-{ds['fps_max']:.2f} "
               f"(spread {ds['fps_spread_pct']:.2f} %)")
        if "w_per_c" in ds:
            msg += f"; power vs temperature {ds['w_per_c'] * 1000:.1f} mW per C over {ds['temp_range_c'][0]:.0f}-{ds['temp_range_c'][1]:.0f} C"
        print(msg, file=sys.stderr)
    bad = [r for r in rows if r["steps_failed"] or "contexts:" in r["notes"] or "not in the index" in r["notes"]]
    print(f"[chip_read] {len(rows)} HEF folder(s), {len(bad)} with problems", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
