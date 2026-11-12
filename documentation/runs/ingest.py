#!/usr/bin/env python3
"""ingest.py — load runs/<run_id>/ directories into Postgres; parse known metrics, keep the rest raw.

env: PG_DSN="host=vm104 dbname=capstone user=ingest password=…"   RUNS_ROOT=/data/runs
"""
import hashlib, json, os, re
from pathlib import Path
import psycopg

ROOT = Path(os.environ.get("RUNS_ROOT", "/data/runs"))
PARSER_VERSION = "stdout-regex/1"

DDL = """
create schema if not exists runlog;
create table if not exists runlog.runs (
  run_id text primary key, stage text, model text, status text, exit_code int,
  params jsonb, host text, started_utc timestamptz, ended_utc timestamptz, wall_s double precision,
  run_dir text, record jsonb, ingested timestamptz default now());
create table if not exists runlog.artifacts (sha256 text primary key, bytes bigint, path text);
create table if not exists runlog.run_artifacts (
  run_id text references runlog.runs, sha256 text references runlog.artifacts,
  direction text, path text, primary key (run_id, sha256, direction));
create table if not exists runlog.metrics (
  run_id text references runlog.runs, name text, value double precision, value_text text,
  unit text, source text, parser_version text, primary key (run_id, name, source));
create table if not exists runlog.raw_files (
  run_id text references runlog.runs, rel_path text, sha256 text, bytes bigint,
  parse_status text, parser_version text, primary key (run_id, rel_path));
"""

# (metric, regex, unit, cast) — first group is the value; add lines here as new tools show up
RULES = [
    ("contexts",            r"Number of Contexts\s+(\d+)",                       "count", float),
    ("throughput_fps_est",  r"Throughput\s+([\d.]+)\s*FPS",                      "fps",   float),
    ("latency_ms_est",      r"Latency\s+([\d.]+)\s*ms",                          "ms",    float),
    ("params_m",            r"Model Parameters\s+([\d.]+)\s*M",                  "M",     float),
    ("gops_per_frame",      r"Operations per Input Tensor\s+([\d.]+)\s*GOPs",    "GOPs",  float),
    ("opt_level_forced",    r"Reducing optimization level to (\d+)",             "level", float),
    ("calib_entries_used",  r"Using dataset with (\d+) entries",                 "count", float),
    ("single_context_failed", r"(Single context flow failed)",                  None,    str),
    ("hef_saved",           r"Saved HEF to: (\S+)",                              None,    str),
    ("fps_hw_only",         r"FPS\s*\(hw_only\)\s*=\s*([\d.]+)",                 "fps",   float),
    ("fps_streaming",       r"FPS\s*\(streaming\)\s*=\s*([\d.]+)",               "fps",   float),
    ("latency_hw_ms",       r"Latency\s*\(hw\)\s*=\s*([\d.]+)\s*ms",             "ms",    float),
]
ALLOC = re.compile(r"allocation time:\s*(?:(\d+)m\s*)?(\d+)s")
KERNEL_CTX = re.compile(r"Compiling kernels of \S+_context_(\d+)")


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def parse(text):
    found = {}
    for name, rx, unit, cast in RULES:
        m = re.findall(rx, text)
        if m:
            v = cast(m[-1])
            found[name] = (v if cast is float else None, v if cast is str else None, unit)
    if (m := ALLOC.findall(text)):
        mins, secs = m[-1]
        found["allocation_s"] = (int(mins or 0) * 60 + int(secs), None, "s")
    if (ctx := KERNEL_CTX.findall(text)) and "contexts" not in found:
        found["contexts_from_kernels"] = (float(max(map(int, ctx)) + 1), None, "count")
    return found


def ingest_run(cur, d):
    rec = json.loads((d / "record.json").read_text())
    cur.execute("""insert into runlog.runs (run_id, stage, model, status, exit_code, params, host,
                   started_utc, ended_utc, wall_s, run_dir, record)
                   values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   on conflict (run_id) do update set status=excluded.status, exit_code=excluded.exit_code,
                   ended_utc=excluded.ended_utc, wall_s=excluded.wall_s, record=excluded.record""",
                (rec["run_id"], rec["stage"], rec["model"], rec["status"], rec.get("exit_code"),
                 json.dumps(rec.get("params", {})), rec.get("host"), rec.get("started_utc"),
                 rec.get("ended_utc"), rec.get("wall_s"), str(d), json.dumps(rec)))
    for direction in ("inputs", "outputs"):
        for f in rec.get(direction, []):
            cur.execute("insert into runlog.artifacts values (%s,%s,%s) on conflict do nothing",
                        (f["sha256"], f["bytes"], f["path"]))
            cur.execute("insert into runlog.run_artifacts values (%s,%s,%s,%s) on conflict do nothing",
                        (rec["run_id"], f["sha256"], direction[:-1], f["path"]))

    cur.execute("delete from runlog.metrics where run_id=%s and parser_version=%s", (rec["run_id"], PARSER_VERSION))
    cur.execute("insert into runlog.metrics values (%s,'wall_s',%s,null,'s','runrec',%s) on conflict do nothing",
                (rec["run_id"], rec.get("wall_s"), PARSER_VERSION))
    for f in sorted(p for p in d.rglob("*") if p.is_file() and p.name not in ("record.json", "DONE")):
        rel = str(f.relative_to(d))
        status = "skipped"
        if f.suffix in (".txt", ".log"):
            found = parse(f.read_text(errors="replace"))
            for name, (v, vt, unit) in found.items():
                cur.execute("""insert into runlog.metrics values (%s,%s,%s,%s,%s,%s,%s)
                               on conflict (run_id, name, source) do update set value=excluded.value,
                               value_text=excluded.value_text, parser_version=excluded.parser_version""",
                            (rec["run_id"], name, v, vt, unit, rel, PARSER_VERSION))
            status = "parsed" if found else "no_match"
        cur.execute("""insert into runlog.raw_files values (%s,%s,%s,%s,%s,%s)
                       on conflict (run_id, rel_path) do update set parse_status=excluded.parse_status,
                       parser_version=excluded.parser_version""",
                    (rec["run_id"], rel, sha256(f), f.stat().st_size, status, PARSER_VERSION))


def main():
    with psycopg.connect(os.environ["PG_DSN"]) as conn:
        conn.execute(DDL)
        for d in sorted(p.parent for p in ROOT.glob("*/DONE")):
            try:
                with conn.transaction(), conn.cursor() as cur:
                    ingest_run(cur, d)
                print("ok   ", d.name)
            except Exception as e:
                print("FAIL ", d.name, e)


if __name__ == "__main__":
    main()
