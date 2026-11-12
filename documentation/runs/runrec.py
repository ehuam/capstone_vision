#!/usr/bin/env python3
"""runrec.py — run a command, keep everything, write record.json.

usage: runrec.py --stage compile --model yolov8s_pose --param compiler_level=max \
         --in yolov8s_pose.har --out '*.hef' --out '*_compiled.har' -- hailo compiler ...
"""
import argparse, datetime as dt, glob, hashlib, json, os, platform, socket, subprocess, sys, time, uuid
from pathlib import Path

ROOT = Path(os.environ.get("RUNS_ROOT", "/data/runs"))
SIDE_LOGS = ["hailo_sdk.client.log", "hailo_sdk.core.log", "acceleras.log", "allocator.log"]


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def describe(paths):
    return [{"path": str(Path(p).resolve()), "bytes": Path(p).stat().st_size, "sha256": sha256(p)} for p in paths]


def versions():
    out = {"python": platform.python_version()}
    for name, cmd in {"git": ["git", "rev-parse", "--short", "HEAD"],
                      "dfc": ["pip", "show", "hailo_dataflow_compiler"],
                      "hailort": ["hailortcli", "--version"]}.items():
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            txt = r.stdout.strip()
            out[name] = next((l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith("Version:")), txt[:200])
        except Exception:
            out[name] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)            # parse | optimize | compile | profile | benchmark | eval | capture
    ap.add_argument("--model", required=True)
    ap.add_argument("--param", action="append", default=[], help="k=v, repeatable")
    ap.add_argument("--in", dest="inputs", action="append", default=[])
    ap.add_argument("--out", dest="outputs", action="append", default=[], help="glob of produced files")
    ap.add_argument("--note", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        sys.exit("no command given after --")

    start = dt.datetime.now(dt.timezone.utc)
    run_id = f"{start:%Y%m%dT%H%M%SZ}_{a.stage}_{a.model}_{uuid.uuid4().hex[:6]}"
    d = ROOT / run_id
    (d / "tool").mkdir(parents=True)

    before_out = {p: os.path.getmtime(p) for g in a.outputs for p in glob.glob(g)}
    before_log = {f: os.path.getsize(f) for f in SIDE_LOGS if os.path.exists(f)}
    rec = {"schema": "runrec/v1", "run_id": run_id, "stage": a.stage, "model": a.model,
           "params": dict(kv.split("=", 1) for kv in a.param), "cmd": cmd, "cwd": os.getcwd(),
           "host": socket.gethostname(), "started_utc": start.isoformat(), "note": a.note,
           "versions": versions(), "inputs": describe(a.inputs), "status": "running"}
    (d / "record.json").write_text(json.dumps(rec, indent=2))

    t0 = time.monotonic()
    with open(d / "stdout.txt", "w") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        rc = p.wait()
    wall = time.monotonic() - t0

    for f in SIDE_LOGS:                                    # keep only what this run appended
        if os.path.exists(f):
            with open(f, "rb") as src, open(d / "tool" / f, "wb") as dst:
                src.seek(before_log.get(f, 0))
                dst.write(src.read())

    outs = [p for g in a.outputs for p in glob.glob(g) if os.path.getmtime(p) > before_out.get(p, 0)]
    rec.update(status="ok" if rc == 0 else "failed", exit_code=rc, wall_s=round(wall, 3),
               ended_utc=dt.datetime.now(dt.timezone.utc).isoformat(), outputs=describe(outs))
    (d / "record.json").write_text(json.dumps(rec, indent=2))
    (d / "DONE").touch()
    print(f"\n[runrec] {run_id}  status={rec['status']}  wall={wall:.1f}s  outputs={len(outs)}  -> {d}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
