"""
hef_index: the list of compiled HEFs to benchmark, with what each one is. One-off utility: it reads
pipekit compile and optimize records and writes nothing under ARTIFACT_ROOT.

One row per compile record (synthetic calibration skipped unless --include-synthetic):
    compile key, model, optimization level, 4-bit ratio (requested, achieved), tag, contexts,
    optimize key, probe set, HEF path (relative to ARTIFACT_ROOT), HEF sha256 and size
The HEF is re-hashed against compile.json (--no-verify skips it). The tag comes from compile.json unless
it is empty or the literal "None" (the 2026-12-02 compile-plan bug); then from the optimize record.
The output is the join key between edge measurements (by HEF sha256 or compile key) and the keypoint
grid (by optimize key).

--run-list FILE writes the list chip_pilot.sh reads (one HEF per line: label, HEF path, input .bin, paths
as on the edge host): the listed HEFs in a random order (--seed, recorded in the file's first line), with a
drift HEF (--drift, a compile-key prefix) at the start, after every --drift-every HEFs, and at the end.
Power rises with chip temperature, so the order must not line up with a model or a level.

--export-probe DIR also writes each probe set the listed HEFs need as raw uint8 frames (N x H x W x 3,
what hailortcli --input-files reads): DIR/<probe_set>.bin, plus DIR/SHA256SUMS.

Run from setup/ (torch-cuda):
    python -m capstone_tools.hef_index --env pipekit/envs/ws.env [--model yolov8m_pose_640 ...] \\
        [--out jsonl --out-path ~/dfc-test/hef_index.jsonl --also table] [--export-probe ~/dfc-test/probe_bin]
        [--run-list ~/dfc-test/sweep/list.txt --seed 1 --drift cc446bea --drift-every 12]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from capstone_tools.sinks import Column, make_sink

TOOL_NAME, TOOL_VERSION = "hef_index", "0.2.0"
NO_TAG = ("", "None")                    # compile.json tags that mean "not set" (12-02 bug wrote "None")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def hef_entry(files: Dict[str, Any]) -> tuple:
    """compile.json files -> (name, facts) of the one .hef; refuses none or several."""
    hefs = [(n, f) for n, f in (files or {}).items() if n.endswith(".hef")]
    if len(hefs) != 1:
        raise ValueError(f"expected one .hef in files, found {[n for n, _ in hefs]}")
    return hefs[0]


def index_record(compile_json: Path, root: Path, verify: bool = True) -> Dict[str, Any]:
    """One compile record -> one index row (raises on a missing or changed HEF)."""
    rec = json.loads(compile_json.read_text())
    d = compile_json.parent
    name, facts = hef_entry(rec.get("files"))
    hef = d / name
    if not hef.is_file():
        raise FileNotFoundError(f"{hef} missing")
    if verify and sha256_file(hef) != facts.get("sha256"):
        raise ValueError(f"{hef}: sha256 differs from compile.json")
    model = rec.get("model_name")
    opt_key = rec.get("optimize_key") or (rec.get("inputs") or {}).get("optimize_key")
    opt_path = root / "optimized" / str(model) / str(opt_key) / "optimize.json"
    opt = json.loads(opt_path.read_text()) if opt_path.is_file() else {}
    tag = rec.get("tag")
    tag = "" if tag in (None, *NO_TAG) else str(tag)
    if not tag:
        tag = str(opt.get("tag") or "")
    return dict(compile_key=rec.get("record_key"), model_name=model, opt_level=rec.get("opt_level"),
                ratio_requested=rec.get("ratio_requested"), ratio_achieved=rec.get("ratio_achieved"),
                tag=tag, contexts=rec.get("contexts"), optimize_key=opt_key,
                probe_set=opt.get("probe_set"), synthetic=bool(rec.get("synthetic")),
                hef=str(hef.relative_to(root)), hef_sha256=facts.get("sha256"), hef_bytes=facts.get("bytes"),
                error="")


def build_index(root: Path, models: Sequence[str] = (), include_synthetic: bool = False,
                verify: bool = True) -> List[Dict[str, Any]]:
    rows = []
    for cj in sorted((root / "compiled").glob("*/*/compile.json")):
        if models and cj.parent.parent.name not in models:
            continue
        try:
            row = index_record(cj, root, verify)
        except Exception as e:                            # reported as a row, the rest still listed
            rows.append(dict(compile_key=cj.parent.name, model_name=cj.parent.parent.name,
                             error=f"{type(e).__name__}: {e}"))
            continue
        if row["synthetic"] and not include_synthetic:
            continue
        rows.append(row)
    key = lambda r: (str(r.get("model_name")), r.get("opt_level") if r.get("opt_level") is not None else -1,
                     r.get("ratio_requested") if r.get("ratio_requested") is not None else -1, str(r.get("tag")))
    return sorted(rows, key=key)


def export_probe(root: Path, probe_sets: Iterable[str], out: Path) -> List[str]:
    """Each probe set's frames.npy as raw uint8 (N, H, W, 3) -> out/<set>.bin; SHA256SUMS rewritten."""
    import numpy as np
    from pipekit.workflows.calib.store import FRAMES, set_dir, verify_set

    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for key in sorted(set(probe_sets)):
        d = set_dir(root, "probe", key)
        verify_set(d)                                     # re-hashes frames.npy
        frames = np.load(d / FRAMES)
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"probe set {key}: frames {frames.shape} {frames.dtype}, expected uint8 (N, H, W, 3)")
        path = out / f"{key}.bin"
        frames.tofile(path)
        lines.append(f"{sha256_file(path)}  {path.name}")
        print(f"[hef_index] {path}  {frames.shape[0]} x {frames.shape[1]} x {frames.shape[2]} x 3", file=sys.stderr)
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return lines


def label(row: Dict[str, Any]) -> str:
    """e.g. yolov8m_L4_r0.6_0599291c (model without its input-size suffix, level, ratio, compile key prefix)."""
    model = str(row.get("model_name")).replace("_pose_640", "")
    return f"{model}_L{row.get('opt_level')}_r{row.get('ratio_requested')}_{str(row.get('compile_key'))[:8]}"


def run_list(rows: Sequence[Dict[str, Any]], seed: int, drift: Optional[str], drift_every: int,
             remote_data: str, remote_probe: str) -> List[str]:
    """chip_pilot.sh lines: shuffled HEFs, the drift HEF at the start, every drift_every HEFs, and at the end."""
    import random
    ok = [r for r in rows if not r.get("error")]
    order = list(ok)
    random.Random(seed).shuffle(order)

    def line(r, suffix=""):
        return f"{label(r)}{suffix} {remote_data}/{r['hef']} {remote_probe}/{r['probe_set']}.bin"

    out = [f"# hef_index {TOOL_VERSION} run list: {len(ok)} HEF(s), seed {seed}, drift {drift}, every {drift_every}"]
    if not drift:
        return out + [line(r) for r in order]
    d = [r for r in ok if str(r["compile_key"]).startswith(drift)]
    if len(d) != 1:
        raise ValueError(f"--drift {drift!r} matches {len(d)} HEF(s); give a unique compile-key prefix")
    k = 0
    out.append(line(d[0], f"_drift{k}"))
    for i, r in enumerate(order, 1):
        out.append(line(r))
        if drift_every and i % drift_every == 0 and i < len(order):
            k += 1
            out.append(line(d[0], f"_drift{k}"))
    out.append(line(d[0], f"_drift{k + 1}"))
    return out


COLUMNS = [
    Column("compile", "compile_key", 16, align="<"),
    Column("model", "model_name", 26, align="<"),
    Column("L", "opt_level", 2),
    Column("r", "ratio_requested", 4, "{:.1f}"),
    Column("ctx", "contexts", 3),
    Column("tag", "tag", 14, align="<"),
    Column("optimize", "optimize_key", 16, align="<"),
    Column("probe", "probe_set", 16, align="<"),
    Column("MB", "hef_bytes", 6, lambda v: f"{v / 1e6:.1f}"),
    Column("hef / error", ".", 70, lambda d: d.get("error") or d.get("hef") or "", "<"),
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m capstone_tools.hef_index",
                                description="list compiled HEFs with model, level, ratio, contexts (read-only)")
    p.add_argument("--env", type=Path, required=True, help="pipekit env file (ARTIFACT_ROOT)")
    p.add_argument("--model", action="append", default=[], help="model name (repeatable); default all")
    p.add_argument("--include-synthetic", action="store_true", help="also list synthetic-calibration HEFs")
    p.add_argument("--no-verify", action="store_true", help="do not re-hash the HEFs")
    p.add_argument("--out", choices=("table", "jsonl", "json"), default="table")
    p.add_argument("--out-path", type=Path, help="file for jsonl / json (jsonl without it: stdout)")
    p.add_argument("--also", choices=("table",), help="also print the table (with a file output)")
    p.add_argument("--export-probe", type=Path, metavar="DIR", help="write the needed probe sets as raw uint8 .bin")
    p.add_argument("--run-list", type=Path, metavar="FILE", help="write chip_pilot.sh's list (shuffled, drift HEFs)")
    p.add_argument("--seed", type=int, default=1, help="shuffle seed for --run-list (default 1)")
    p.add_argument("--drift", metavar="KEY", help="compile-key prefix of the drift HEF (repeated through the run)")
    p.add_argument("--drift-every", type=int, default=12, help="a drift HEF after every N HEFs (default 12)")
    p.add_argument("--remote-data", default="bench/data", help="ARTIFACT_ROOT as copied to the edge (default bench/data)")
    p.add_argument("--remote-probe", default="bench/probe_bin", help="probe .bin folder on the edge (default bench/probe_bin)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    from pipekit.core.settings import load_settings

    args = build_parser().parse_args(argv)
    root = Path(load_settings(args.env).artifact_root)
    rows = build_index(root, args.model, args.include_synthetic, not args.no_verify)
    try:
        sink = make_sink(args.out, args.out_path, COLUMNS, also_table=args.also == "table")
    except ValueError as e:
        raise SystemExit(f"[hef_index] {e}")
    sink.open({"tool": {"name": TOOL_NAME, "version": TOOL_VERSION}, "artifact_root": str(root),
               "models": args.model, "include_synthetic": args.include_synthetic, "verified": not args.no_verify})
    try:
        for r in rows:
            sink.write(r)
    finally:
        sink.close()
    errors = [r for r in rows if r.get("error")]
    print(f"[hef_index] {len(rows) - len(errors)} HEF(s), {len(errors)} error(s)", file=sys.stderr)
    if args.export_probe:
        export_probe(root, [r["probe_set"] for r in rows if r.get("probe_set")], args.export_probe)
    if args.run_list:
        lines = run_list(rows, args.seed, args.drift, args.drift_every, args.remote_data, args.remote_probe)
        args.run_list.parent.mkdir(parents=True, exist_ok=True)
        args.run_list.write_text("\n".join(lines) + "\n")
        print(f"[hef_index] {args.run_list}: {len(lines) - 1} line(s)", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
