"""
pipekit.catalog with edge records: test_catalog's world plus one edgecheck record, one bench record of
compile C1 (HEF1, in the sweep) with its npz timings, and one host observer CSV covering the bench windows.

    readers     rows per new table; npz timings become bench_frames; a tampered npz is a source error
    checks      T2 / T1 beyond tolerance is a warning; paced saturation is info; a failed edgecheck warns
    views       v_bench_summary, v_bench_vs_chip, v_bench_agreement, v_fidelity_cost_bench on SQLite
    build       DuckDB end to end with the Arrow bulk path for bench_frames (skipped without duckdb)

Run from setup/:  python -m pytest tests/test_catalog_bench.py -q
"""
from __future__ import annotations

import hashlib
import json
import sqlite3

import numpy as np
import pytest

from test_catalog import HEF1, MODEL, world  # noqa: F401  (world is a fixture)

from pipekit.catalog import checks as ck
from pipekit.catalog.build import CatalogConfig, assemble, collect
from pipekit.catalog.sinks import BULK_ROWS, load, view_statements
from pipekit.models.bench import BENCH_RECORD_SCHEMA, BenchRecord
from pipekit.models.edgecheck import EDGECHECK_SCHEMA, EdgecheckRecord

BKEY, IDLE = "B1", 0.9
T0 = "2026-12-07T12:00:{:02d}.000"
WINDOWS = {  # (mode, level): frames, seconds, fps, p50, power W, late
    ("single", "T1"): (BULK_ROWS + 100, 60.0, 93.6, 10.68, None, None),
    ("single", "T2"): (500, 5.3, 93.9, 10.63, 1.15, None),
    ("pipelined", "T1"): (1444, 15.0, 96.0, 41.7, None, None),
    ("pipelined", "T2"): (1300, 15.0, 86.0, 41.7, 1.16, None),          # 10 % below T1: a warning
    ("paced", "T1"): (451, 15.0, 30.0, 11.47, None, 450),               # saturated: info
    ("paced", "T2"): (451, 15.0, 30.0, 11.46, 0.985, 0),
}


def _window(mode, level, frames, seconds, fps, p50, w, late, start_s):
    lat = {"p50": p50, "p95": p50 + 0.05, "p99": p50 + 0.1, "mean": p50, "min": p50 - 0.1, "max": p50 + 0.2}
    out = {"mode": mode, "level": level, "utc_start": T0.format(start_s) + "+00:00",
           "utc_end": T0.format(start_s + 15) + "+00:00", "spec": {"seconds": seconds}, "frames": frames,
           "seconds": seconds, "fps": fps, "latency_ms": lat,
           "chip_ms": {"p50": p50 - 0.6, "p95": p50 - 0.5}, "tail_ms": {"p50": 0.48, "p95": 0.5},
           "decode_ms": {"p50": 0.06, "p95": 0.07},
           "power": None if w is None else {"avg_w": w, "min_w": w, "max_w": w, "samples": 26},
           "temp_start": {"ts0_c": 50.0, "ts1_c": 51.0}, "temp_end": {"ts0_c": 52.0, "ts1_c": 53.0},
           "mj_per_frame": None if w is None else w / fps * 1000,
           "counters": {"busy": 300, "steal": 1, "total": 6000, "self_cpu": 250, "hailo_irq": {"hailo": 2 * frames}}}
    if mode == "paced":
        out["latency_from_release_ms"] = lat
        out["late_releases"] = late
    return out


@pytest.fixture
def edge_world(world):
    cfg, base, sweep = world
    root = cfg.artifact_root
    d = root / "bench" / MODEL / BKEY
    d.mkdir(parents=True)
    files, windows = {}, []
    for i, ((mode, level), (frames, seconds, fps, p50, w, late)) in enumerate(WINDOWS.items()):
        windows.append(_window(mode, level, frames, seconds, fps, p50, w, late, 0 if i == 3 else 30))
        t = np.arange(frames, dtype=np.int64) * 10_000_000
        name = f"timings_{mode}_{level}.npz"
        np.savez(d / name, idx=np.arange(frames, dtype=np.int64), t_release=t, t_send=t, t_chip=t + 9_000_000,
                 t_tail=t + 9_500_000, t_decode=t + 9_600_000)
        files[name] = {"sha256": hashlib.sha256((d / name).read_bytes()).hexdigest(), "bytes": 1}
    rec = dict(schema=BENCH_RECORD_SCHEMA, record_key=BKEY, contract_key="ck", model_name=MODEL, compile_key="C1",
               optimize_key="O1", opt_level=1, ratio_requested=0.0, platform="edgesim", module_serial="HLLWMB0214600100",
               environment_id="ce7b1688306e", hailort_version="4.24.0", probe_set="P", decoder="simcc",
               params={"window_s": 15.0}, contexts=3, contexts_record=3, hef={"sha256": HEF1}, tail={"sha256": "t" * 64},
               chip={"scheduling": "NONE, network activated by the runner", "power_mode": "PERFORMANCE"},
               cooldown={"seconds": 120.0}, idle={"avg_w": IDLE, "temperature": {"ts0_c": 48.0, "ts1_c": 49.0}},
               windows=windows, identity={}, notes=[], inputs={}, files=files,
               created_on={"utc": "2026-12-07T12:05:00.000+00:00", "bundle_id": "edgesim-x"}, tag="")
    BenchRecord.from_dict(rec)
    (d / "bench.json").write_text(json.dumps(rec))
    e = dict(schema=EDGECHECK_SCHEMA, record_key="E1", contract_key="ck", platform="edgesim", verdict="warn",
             checks=[{"key": "pcie", "result": "warn"}],
             identity={"hailo": {"serial_number": "HLLWMB0214600100", "cli_version": "4.24.0"},
                       "pcie": [{"link_speed": "8.0 GT/s PCIe", "link_width": "2"}], "cpu": {"avx": []}},
             sensors={}, power_probe={"avg_w": 0.899}, telemetry_levels=["T0", "T1", "T2"],
             created_on={"utc": "2026-12-07T11:48:00+00:00"}, observers=["self", "proxmox_host"])
    EdgecheckRecord.from_dict(e)
    (root / "edgecheck" / "edgesim" / "E1").mkdir(parents=True)
    (root / "edgecheck" / "edgesim" / "E1" / "edgecheck.json").write_text(json.dumps(e))
    obs = base / "obs_T.csv"
    lines = ["# host_observer vmid=103 pid=1 bdf=0000:01:00.0 interval=1 host=prod-node1 kernel=6.8 "
             "start=2026-12-07T11:59:59.000Z rapl=none",
             "utc,epoch_ns,vcpu_run_ns,vcpu_wait_ns,vcpu_slices,qemu_utime,qemu_stime,vfio_irq,rapl_uj,load1"]
    for s in range(0, 60):
        lines.append(f"{T0.format(s)}Z,{s * 10**9},{s * 3 * 10**9},{s * 10**7},{s},1,1,{s * 190},,0.5")
    lines += ["this,row,is,broken", "# end 2026-12-07T12:01:00.000Z"]
    obs.write_text("\n".join(lines) + "\n")
    cfg = CatalogConfig.from_dict({**{k: v for k, v in cfg.to_dict().items() if k != "artifact_root"},
                                   "observers": [str(obs)]}, root, base)
    return cfg, base


def test_readers(edge_world):
    cfg, base = edge_world
    rows = collect(cfg, base).rows
    n = {k: len(v) for k, v in rows.items()}
    assert (n["bench"], n["bench_windows"], n["edgechecks"], n["observer_sessions"]) == (1, 6, 1, 1)
    assert n["bench_frames"] == sum(v[0] for v in WINDOWS.values()) and n["observer_samples"] == 60
    b = rows["bench"][0]
    assert b["idle_temp_c"] == 49.0 and b["hef_sha256"] == HEF1 and b["scheduling"].startswith("NONE")
    w = next(r for r in rows["bench_windows"] if (r["mode"], r["level"]) == ("paced", "T1"))
    assert w["late_releases"] == 450 and w["temp_end_c"] == 53.0 and w["hailo_irq"] == 902
    s = rows["observer_sessions"][0]
    assert (s["samples"], s["bad_rows"], s["vmid"], s["utc_end"]) == (60, 1, "103", "2026-12-07T12:01:00.000Z")
    e = rows["edgechecks"][0]
    assert e["pcie"] == "8.0 GT/s PCIe x2" and json.loads(e["not_passed"])[0]["key"] == "pcie"


def test_checks(edge_world):
    cfg, base = edge_world
    found = ck.run_checks(collect(cfg, base).rows)
    got = {(c["severity"], c["kind"], c["subject"]) for c in found}
    assert ("warning", "bench", f"{BKEY}/pipelined") in got
    assert ("info", "bench", f"{BKEY}/paced/T1") in got
    assert ("warning", "edgecheck", "E1") in got and ("warning", "observer", "obs_T.csv") in got
    assert not any(c["kind"] == "bench" and c["subject"] == f"{BKEY}/single" for c in found)
    sat = next(c for c in found if c["subject"] == f"{BKEY}/paced/T1")
    assert "saturated" in sat["message"]
    assert not any(c["kind"] == "contexts" and c["subject"] == "C1" for c in found)   # bench 3 = record 3


def test_tampered_timings_are_a_source_error(edge_world):
    cfg, base = edge_world
    f = cfg.artifact_root / "bench" / MODEL / BKEY / "timings_paced_T2.npz"
    f.write_bytes(f.read_bytes() + b"x")
    rows = collect(cfg, base).rows
    bad = [s for s in rows["sources"] if s["path"].endswith("timings_paced_T2.npz")]
    assert bad[0]["status"] == "error" and "sha256" in bad[0]["message"]
    assert len(rows["bench_frames"]) == sum(v[0] for v in WINDOWS.values()) - 451


def _sqlite(cfg, base):
    rows, _ = assemble(collect(cfg, base), cfg, "k" * 16, "c" * 64, "2026-12-08T00:00:00+00:00")
    conn = sqlite3.connect(":memory:")
    load(conn, rows, "sqlite")
    conn.row_factory = sqlite3.Row
    return conn


def test_views(edge_world):
    conn = _sqlite(*edge_world)
    for v in (s.split()[2] for s in view_statements()):
        conn.execute(f"SELECT * FROM {v}").fetchall()
    s = conn.execute("SELECT * FROM v_bench_summary").fetchone()
    assert s["single_p50_ms"] == 10.68 and s["pipelined_fps"] == 86.0 and s["paced_saturated"] == 1
    assert s["pipelined_mj_above_idle"] == pytest.approx((1.16 - IDLE) * 1000 / 86.0)
    assert s["host_share_pct"] == pytest.approx(0.54 * 100 / 10.68)
    assert s["pipelined_t2_vs_t1_pct"] == pytest.approx(86.0 / 96.0 * 100 - 100)
    c = conn.execute("SELECT * FROM v_bench_vs_chip").fetchone()
    assert c["compile_key"] == "C1" and c["chip_fps"] == pytest.approx(95.6)
    assert c["fps_vs_chip_pct"] == pytest.approx(86.0 / 95.6 * 100 - 100)
    a = {(r["mode"], r["level"]): r for r in conn.execute("SELECT * FROM v_bench_agreement")}
    w = a[("pipelined", "T2")]                                         # its window is 12:00:00 - 12:00:15
    assert w["samples"] == 16 and w["host_vcpu_busy_cpus"] == pytest.approx(3.0)
    assert w["guest_busy_cpus"] == pytest.approx(300 / 100 / 15.0) and w["host_irq_per_s"] == pytest.approx(190.0)
    f = conn.execute("SELECT * FROM v_fidelity_cost_bench").fetchall()
    assert len(f) == 1 and f[0]["platform"] == "edgesim" and f[0]["err_median_px"] == 9.0


def test_latest_record_wins(edge_world):
    cfg, base = edge_world
    rows, _ = assemble(collect(cfg, base), cfg, "k" * 16, "c" * 64, "t")
    old = dict(rows["bench"][0], bench_key="B0", created_utc="2026-12-01T00:00:00.000+00:00")
    rows["bench"].append(old)
    conn = sqlite3.connect(":memory:")
    load(conn, rows, "sqlite")
    assert conn.execute("SELECT bench_key FROM v_bench_latest").fetchall() == [("B1",)]


def test_config_accepts_observers(tmp_path):
    cfg = CatalogConfig.from_dict({"observers": ["/x/*.csv"]}, tmp_path, tmp_path)
    assert cfg.observers == ["/x/*.csv"] and cfg.to_dict()["observers"] == ["/x/*.csv"]


def test_duckdb_build_bulk(edge_world):
    pytest.importorskip("duckdb")
    from pipekit.catalog.build import build
    cfg, base = edge_world
    res = build(cfg, base)
    assert res.counts["bench_frames"] == sum(v[0] for v in WINDOWS.values())
    assert (res.path / "parquet" / "bench_frames.parquet").is_file()
    import duckdb
    con = duckdb.connect(str(res.path / "catalog.duckdb"), read_only=True)
    try:
        n, ms = con.execute("SELECT COUNT(*), AVG((t_decode - t_send) / 1e6) FROM bench_frames "
                            "WHERE mode = 'single' AND level = 'T1'").fetchone()
        assert n == BULK_ROWS + 100 and ms == pytest.approx(9.6)
        assert con.execute("SELECT COUNT(*) FROM v_bench_summary").fetchone()[0] == 1
    finally:
        con.close()
