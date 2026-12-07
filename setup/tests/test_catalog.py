"""
pipekit.catalog on a small synthetic world: one split, two optimize records (8-bit and 16-bit depthwise) and
one older-schema record, two compiles (one whose compile.json undercounts contexts, as RTMW 91e3ffdf did),
a tags file, a kpt_probe JSONL, and a chip sweep in chip_pilot.sh's layout with a MANIFEST.sha256.

    readers     rows per table; the older schema is a skipped source; kpt header lines ignored
    checks      the contexts disagreement is found; a tampered sweep file fails the manifest
    key         same inputs -> same key; one changed byte -> another key
    views       every view runs on SQLite (portability) and gives chip_read's numbers
    build       DuckDB end to end (skipped where duckdb is not installed): files, marker, reuse

Run from setup/:  python -m pytest tests/test_catalog.py -q
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import MISSING, fields
from pathlib import Path

import pytest

from pipekit.catalog import checks as ck
from pipekit.catalog.build import CatalogConfig, assemble, catalog_key, code_sha256, collect
from pipekit.catalog.readers import Collector, read_chip_session
from pipekit.catalog.sinks import load, view_statements
from pipekit.models.catalog import TABLES
from pipekit.models.compile import COMPILE_RECORD_SCHEMA, CompileRecord
from pipekit.models.optimize import OPTIMIZE_RECORD_SCHEMA, OptimizeRecord
from pipekit.models.split_record import SPLIT_RECORD_SCHEMA, SplitRecord

MODEL = "rtmpose_m_halpe26_256x192"
MEAN, STD = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]
DW16 = "quantization_param({dw*}, precision_mode=a16_w16)"
HEF1, HEF2 = "a" * 64, "b" * 64
SAMPLE = {"int": 0, "float": 0.0, "bool": False, "str": "", "dict": {}, "list": [],
          "Optional[float]": None, "Optional[int]": None}

ENV = """utc_start 2026-12-07T00:13:35.967Z
host capstone-edgesim
5.15.0-198-generic
settings T=15 REPS=3 COOL=120 IDLE=20 WARM=5 SP=1100 AF=256 PM=performance
HailoRT-CLI version 4.24.0
Executing on device: 0000:01:00.0
Identifying board
Control Protocol Version: 2
Firmware Version: 4.24.0 (release,app,extended context switch buffer)
Logger Version: 0
Device Architecture: HAILO8
Serial Number: HLLWMB0214600100
Part Number: HM218B1C2LA
Product Name: HAILO-8 AI ACCELERATOR M.2 B+M KEY MODULE

pcie 0000:01:00.0 8.0 GT/s PCIe x2
model name\t: Westmere E56xx/L56xx/X56xx (Nehalem-C)
4
avx_flags
utc_end 2026-12-07T05:24:00.457Z
"""
BENCH_H = "net_name,fps,hw_only_fps,num_of_frames,num_of_frames_hw_only,hw_latency,overall_latency,min_power,average_power,max_power"
RUN_H = ("net_name,status,status_description,fps,num_of_frames,send_rate,recv_rate,hw_latency,overall_latency,"
         "min_power,average_power,max_power,min_current,average_current,max_current,min_temp,average_temp,max_temp")


def full(cls, **over):
    """A record dict with every field: defaults by type, then the given values."""
    d = {}
    for f in fields(cls):
        if f.default is not MISSING:
            d[f.name] = f.default
        else:
            d[f.name] = SAMPLE[f.type] if not isinstance(SAMPLE[f.type], (dict, list)) else type(SAMPLE[f.type])()
    d.update(over)
    return d


def script(level: int, extra: str = "") -> str:
    return (f"normalization1 = normalization({MEAN}, {STD})\n"
            f"model_optimization_flavor(optimization_level={level}, compression_level=0)\n"
            "model_optimization_config(compression_params, auto_4bit_weights_ratio=0.0)\n"
            "model_optimization_config(calibration, calibset_size=1024)\n" + (extra + "\n" if extra else ""))


def write_json(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2))


def compile_log(contexts: int) -> str:
    return "\n".join([f"[info] Applying selected partition to {contexts - 1} contexts..."]
                     + [f"[info] Compiling kernels of {MODEL}_context_{i}..." for i in range(contexts)]) + "\n"


def hef_folder(d: Path, hef_sha: str, contexts: int, fps: list[float], power: list[float], lat: float,
               idle: float, temps: list[float]) -> None:
    d.mkdir(parents=True)
    (d / "inputs.sha256").write_text(f"{hef_sha}  bench/data/compiled/{MODEL}/x/{MODEL}.hef\n{'c' * 64}  bench/probe_bin/p.bin\n")
    (d / "parse_hef.txt").write_text(f"Architecture HEF was compiled for: HAILO8\nNetwork group name: {MODEL}, "
                                     f"Multi Context - Number of contexts: {contexts}\n")
    (d / "idle_power.txt").write_text(f"Measuring power consumption over 20 seconds:\nTotal samples: 34\n"
                                      f"Max value (W): {idle}\nMin value (W): {idle}\nAverage value (W): {idle}\n")
    (d / "warmup.csv").write_text(f"{RUN_H}\n{MODEL},0,HAILO_SUCCESS,{fps[0]},100,1,1,,,,,,,,,50.0,55.0,56.0\n")
    for r in range(3):
        (d / f"benchmark_{r + 1}.csv").write_text(f"{BENCH_H}\n{MODEL},{fps[r]},{fps[r]},787,787,{lat},,1,{power[r]},2\n")
        (d / f"run_{r + 1}.csv").write_text(f"{RUN_H}\n{MODEL},0,HAILO_SUCCESS,,787,,,{lat},{lat + 0.4},1,{power[r] + 0.01},2,,,,"
                                            f"{temps[r] - 1},{temps[r]},{temps[r] + 1}\n")
    (d / "steps.tsv").write_text("step\tutc_start\tutc_end\trc\nparse_hef\tt0\tt1\t0\nrun_3\tt8\tt9\t0\n")
    for w in ("start", "end"):
        (d / f"counters_{w}.txt").write_text("utc t\ncpu  1 0 2 3 0 0 0 0 0 0\nhailo: no line\n")


def manifest(folder: Path) -> None:
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(folder).as_posix()}"
             for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "MANIFEST.sha256"]
    (folder / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


@pytest.fixture
def world(tmp_path):
    root, base = tmp_path / "data", tmp_path / "setup"
    base.mkdir()
    write_json(root / f"splits/{MODEL}/S1/split.json", full(
        SplitRecord, schema=SPLIT_RECORD_SCHEMA, record_key="S1", model_name=MODEL, net_name=MODEL, hw_arch="hailo8",
        cut_tensors=[{"tensor": "t1", "producer": "n1", "producer_op": "Conv", "shape": [1, 26, 48]}],
        tail={"sha256": "t" * 64}))
    for key, level, extra in (("O1", 1, ""), ("O2", 1, DW16)):
        write_json(root / f"optimized/{MODEL}/{key}/optimize.json", full(
            OptimizeRecord, schema=OPTIMIZE_RECORD_SCHEMA, record_key=key, model_name=MODEL, opt_level=level,
            ratio_requested=0.0, calibset_size=1024, script=script(level, extra), inputs={"split_key": "S1"},
            normalization={"mean": MEAN, "std": STD}, gates={"level": True, "ratio": True},
            outputs=[{"output": 0, "shape": [1, 26, 48], "native_vs_fp_rel": 1e-6, "fp_vs_quant_snr_db": 20.0,
                      "native_vs_quant_snr_db": 20.0}], tools={"hailo-dataflow-compiler": "3.34.0"}))
    old = full(OptimizeRecord, schema=2, record_key="OLD", model_name=MODEL, inputs={"split_key": "S1"})
    write_json(root / f"optimized/{MODEL}/OLD/optimize.json", old)
    for key, opt, hef, rec_ctx, log_ctx in (("C1", "O1", HEF1, 3, 3), ("C2", "O2", HEF2, 3, 4)):
        write_json(root / f"compiled/{MODEL}/{key}/compile.json", full(
            CompileRecord, schema=COMPILE_RECORD_SCHEMA, record_key=key, model_name=MODEL, optimize_key=opt,
            opt_level=1, contexts=rec_ctx, hw_arch="hailo8", files={f"{MODEL}.hef": {"sha256": hef, "bytes": 1000}},
            timings_s={"compile": 60.0}, inputs={"optimize_key": opt, "compiler_extra": []}))
        (root / f"compiled/{MODEL}/{key}/compile.log").write_text(compile_log(log_ctx))
    (base / "tags.yaml").write_text("O1: \"L1\"\n")
    kpt = base / "kpt.jsonl"
    lines = [{"tool": {"name": "kpt_probe"}, "records": []}]
    for key, med in (("O1", 9.0), ("O2", 2.0)):
        lines.append({"schema": 1, "status": "ok", "record_dir": f"/data/optimized/{MODEL}/{key}", "tag": "",
                      "record_key": key, "model_name": MODEL, "opt_level": 1, "n_frames": 32,
                      "gate": {"native_vs_fp_rel": 1e-4, "native_error_px_max": 0.0, "threshold_rel": 1e-3, "passed": True},
                      "error_px": {"median": med, "p90": med * 2, "max": med * 4, "groups": {"body": med, "ankles": med + 1}},
                      "score": {"fp32_mean": 0.9, "native_mean": 0.9, "quant_mean": 0.8},
                      "tool": {"name": "kpt_probe", "version": "0.3.2", "created_on": "2026-12-07T00:00:00+00:00"}})
    kpt.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    sweep = tmp_path / "sweeps" / "out_T"
    sweep.mkdir(parents=True)
    (sweep / "env.txt").write_text(ENV)
    hef_folder(sweep / "20261207T000100Z_rtm_L1_C1", HEF1, 3, [95.5, 95.6, 95.7], [1.21, 1.21, 1.22], 10.08, 0.97, [58, 59, 60])
    hef_folder(sweep / "20261207T000200Z_rtm_L1_C2", HEF2, 4, [77.2, 77.3, 77.4], [1.23, 1.24, 1.24], 12.56, 0.96, [58, 59, 59])
    hef_folder(sweep / "20261207T000300Z_rtm_L1_C1_drift0", HEF1, 3, [95.4, 95.5, 95.6], [1.20, 1.21, 1.21], 10.08, 0.95, [55, 56, 57])
    manifest(sweep)
    cfg = CatalogConfig.from_dict({"out_root": str(tmp_path / "catalogs"), "kpt_jsonl": ["kpt.jsonl"],
                                   "chip_sweeps": [str(tmp_path / "sweeps" / "out_*")], "tags": ["tags.yaml"]}, root, base)
    return cfg, base, sweep


def test_readers(world):
    cfg, base, _ = world
    rows = collect(cfg, base).rows
    n = {k: len(v) for k, v in rows.items()}
    assert (n["splits"], n["split_cuts"], n["optimize"], n["optimize_outputs"], n["compile"]) == (1, 1, 2, 2, 2)
    assert (n["tags"], n["kpt"], n["kpt_groups"]) == (1, 2, 4)
    assert (n["chip_sessions"], n["chip_hefs"], n["chip_runs"], n["chip_steps"], n["chip_counters"]) == (1, 3, 21, 6, 6)
    skipped = [s for s in rows["sources"] if s["status"] == "skipped"]
    assert len(skipped) == 1 and skipped[0]["path"].endswith("OLD/optimize.json") and "schema" in skipped[0]["message"]
    o2 = next(r for r in rows["optimize"] if r["optimize_key"] == "O2")
    assert o2["dw16"] and json.loads(o2["script_extra"]) == [DW16] and json.loads(o2["script_drift"]) == []
    c2 = next(r for r in rows["compile"] if r["compile_key"] == "C2")
    assert (c2["contexts_record"], c2["contexts_log"], c2["contexts_source"]) == (3, 4, "kernels")
    s = rows["chip_sessions"][0]
    assert s["serial"] == "HLLWMB0214600100" and s["manifest_ok"] is True and s["pcie_width"] == 2
    assert all(set(r) == set(TABLES[t].column_names) for t, rs in rows.items() for r in rs)


def test_checks(world):
    cfg, base, _ = world
    found = ck.run_checks(collect(cfg, base).rows)
    kinds = {(c["severity"], c["kind"], c["subject"]) for c in found}
    assert ("warning", "contexts", "C2") in kinds
    assert ("info", "source", next(c["subject"] for c in found if c["kind"] == "source")) in kinds
    assert ck.summary(found)["error"] == 0
    assert "chip 4" in next(c["message"] for c in found if c["kind"] == "contexts")


def test_manifest_tamper(world):
    cfg, base, sweep = world
    f = sweep / "20261207T000100Z_rtm_L1_C1" / "benchmark_1.csv"
    f.write_text(f.read_text().replace("95.5", "99.9"))
    found = ck.run_checks(collect(cfg, base).rows)
    assert any(c["kind"] == "manifest" and c["severity"] == "error" for c in found)


def test_key(world, tmp_path):
    cfg, base, _ = world
    code = code_sha256()
    k1, k2 = catalog_key(collect(cfg, base), code), catalog_key(collect(cfg, base), code)
    assert k1 == k2 and len(k1) == 16
    (base / "tags.yaml").write_text("O1: \"L1 \"\n")
    assert catalog_key(collect(cfg, base), code) != k1


def _sqlite(world):
    cfg, base, _ = world
    col = collect(cfg, base)
    rows, _ = assemble(col, cfg, "k" * 16, "c" * 64, "2026-12-07T00:00:00+00:00")
    conn = sqlite3.connect(":memory:")
    load(conn, rows, "sqlite")
    conn.row_factory = sqlite3.Row
    return conn


def test_every_view_runs_on_sqlite(world):
    conn = _sqlite(world)
    names = [s.split()[2] for s in view_statements()]
    assert len(names) >= 10
    for v in names:
        conn.execute(f"SELECT * FROM {v}").fetchall()


def test_chip_summary_matches_chip_read_formulas(world):
    conn = _sqlite(world)
    r = conn.execute("SELECT * FROM v_chip_summary WHERE folder LIKE '%_C1'").fetchone()
    fps, power = sum([95.5, 95.6, 95.7]) / 3, sum([1.21, 1.21, 1.22]) / 3
    assert r["fps"] == pytest.approx(fps) and r["reps"] == 3
    assert r["fps_spread_pct"] == pytest.approx((95.7 - 95.5) / fps * 100)
    assert r["hw_latency_ms"] == pytest.approx(10.08) and r["overall_latency_ms"] == pytest.approx(10.48)
    assert r["fps_x_latency"] == pytest.approx(fps * 10.08 / 1000)
    assert r["mj_per_frame"] == pytest.approx(power / fps * 1000)
    assert r["mj_above_idle"] == pytest.approx((power - 0.97) / fps * 1000)
    assert r["temp_c"] == pytest.approx(59.0) and r["temp_max_c"] == pytest.approx(61.0)
    assert r["temp_start_c"] == pytest.approx(55.0) and not r["drift"]


def test_config_and_effects(world):
    conn = _sqlite(world)
    v = {r["compile_key"]: r for r in conn.execute("SELECT * FROM v_config")}
    assert v["C1"]["tag"] == "L1" and v["C2"]["tag"] == ""
    assert (v["C2"]["contexts"], v["C2"]["contexts_source"]) == (4, "chip")
    pe = conn.execute("SELECT * FROM v_precision_effect").fetchall()
    assert len(pe) == 1 and pe[0]["base_compile_key"] == "C1" and pe[0]["mixed_compile_key"] == "C2"
    assert pe[0]["fps_change_pct"] == pytest.approx((77.3 / 95.6 - 1) * 100)
    assert (pe[0]["base_err_median_px"], pe[0]["mixed_err_median_px"]) == (9.0, 2.0)
    fc = conn.execute("SELECT * FROM v_fidelity_cost ORDER BY compile_key").fetchall()
    assert [r["compile_key"] for r in fc] == ["C1", "C2"] and fc[0]["ankles_px"] == 10.0
    assert conn.execute("SELECT COUNT(*) FROM v_problems WHERE kind = 'contexts'").fetchone()[0] == 1
    assert conn.execute("SELECT runs FROM v_drift").fetchone()[0] == 1


def test_config_rejects_unknown_keys(tmp_path):
    with pytest.raises(ValueError, match="unknown keys"):
        CatalogConfig.from_dict({"chip_sweep": []}, tmp_path, tmp_path)


def test_duckdb_build(world):
    pytest.importorskip("duckdb")
    from pipekit.catalog.build import build
    cfg, base, _ = world
    res = build(cfg, base)
    assert not res.reused and (res.path / "catalog.json").is_file() and (res.path / "catalog.duckdb").is_file()
    assert (res.path / "parquet" / "chip_runs.parquet").is_file() and res.counts["chip_runs"] == 21
    meta = json.loads((res.path / "catalog.json").read_text())
    assert meta["catalog_key"] == res.key == res.path.name and meta["checks"]["warning"] >= 1
    again = build(cfg, base)
    assert again.reused and again.key == res.key
    import duckdb
    con = duckdb.connect(str(res.path / "catalog.duckdb"), read_only=True)
    try:
        assert con.execute("SELECT COUNT(*) FROM v_precision_effect").fetchone()[0] == 1
        assert con.execute("SELECT fps_x_latency FROM v_chip_summary WHERE folder LIKE '%_C2'").fetchone()[0] \
            == pytest.approx(77.3 * 12.56 / 1000)
    finally:
        con.close()
    rebuilt = build(cfg, base, force=True)
    assert rebuilt.key == res.key and not rebuilt.reused


def test_duplicate_key_and_orphan(world):
    cfg, base, _ = world
    rows = collect(cfg, base).rows
    rows["compile"].append(dict(rows["compile"][0]))                       # same compile_key twice
    rows["kpt"][0]["optimize_key"] = "GONE"                                # a screen of a record not present
    found = ck.run_checks(rows)
    assert any(c["kind"] == "primary_key" and c["table_name"] == "compile" and c["severity"] == "error" for c in found)
    assert any(c["kind"] == "foreign_key" and c["table_name"] == "kpt" and c["severity"] == "warning" for c in found)


def test_reference_to_superseded_record_is_info(world):
    cfg, base, _ = world
    (cfg.artifact_root / f"optimized_superseded/{MODEL}/GONE").mkdir(parents=True)   # listed by name, never read
    col = collect(cfg, base)
    assert "GONE" in col.superseded["optimize"]
    col.rows["kpt"][0]["optimize_key"] = "GONE"
    found = ck.run_checks(col.rows, col.superseded)
    fk = [c for c in found if c["kind"] == "foreign_key" and c["table_name"] == "kpt"]
    assert len(fk) == 1 and fk[0]["severity"] == "info" and "superseded" in fk[0]["message"]
    assert ck.summary(found)["warning"] == 1                              # only the contexts warning remains
