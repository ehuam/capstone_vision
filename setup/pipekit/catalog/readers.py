"""
Readers: one kind of source file -> rows of catalog tables (pipekit.models.catalog). Standard library plus
PyYAML (tags files, imported when needed). Every file read or hashed becomes a sources row.

    read_records(root, col)        splits, optimize, compile under ARTIFACT_ROOT (marker-last: a directory
                                   without its marker is not seen); records load through their models'
                                   from_dict (C9); compile.log is re-parsed with today's parse_compile_log;
                                   the *_superseded/ directories are listed by name only (col.superseded)
    read_tags(paths, col)          tags_*.yaml: optimize key -> tag
    read_kpt(paths, col)           kpt_probe JSONL (header lines skipped, result lines through
                                   KptProbeResult.from_dict)
    read_chip_session(folder, col) a chip_pilot.sh folder: env.txt, every HEF folder, MANIFEST.sha256
    read_edge(root, col)           edgecheck.json and bench.json under ARTIFACT_ROOT (through their models'
                                   from_dict); a bench record's windows, and its timings_*.npz as bench_frames
                                   (numpy imported here; each npz checked against the record's sha256)
    read_observers(paths, col)     host_observer.sh CSVs (# header lines, then one row per sample)

A file that its model refuses for its schema is a sources row with status skipped; any other failure is
status error with the message. Neither stops the build.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from pipekit.core.hashing import sha256_file
from pipekit.hailo import cli_output as co
from pipekit.hailo.dfc_log import parse_compile_log
from pipekit.hailo.model_script import check_against_record, summarize
from pipekit.models.catalog import TABLES, empty_rows, row_for

DRIFT_LABEL = re.compile(r"_drift\d+$")
SUPERSEDED_DIRS = {"splits": "splits_superseded", "optimize": "optimized_superseded", "compile": "compiled_superseded"}


class Collector:
    """Rows per table plus the sources table, filled by the readers."""

    def __init__(self) -> None:
        self.rows = empty_rows()
        self._hashes: dict[str, str] = {}
        self.superseded: dict[str, dict[str, str]] = {}    # table -> {record key: directory}, names only

    def file(self, path: Path, reader: str) -> tuple[str, str]:
        """Hash a file once and register it as a source (status ok until marked otherwise)."""
        p = str(Path(path).resolve())
        if p not in self._hashes:
            sha = sha256_file(Path(p))
            self._hashes[p] = sha
            self.rows["sources"].append(row_for(TABLES["sources"], dict(
                path=p, sha256=sha, bytes=Path(p).stat().st_size, reader=reader, status="ok", message=None)))
        return p, self._hashes[p]

    def mark(self, path: str, status: str, message: str) -> None:
        for r in self.rows["sources"]:
            if r["path"] == path:
                r["status"], r["message"] = status, message

    def add(self, table: str, values: dict, source: tuple[str, str]) -> None:
        self.rows[table].append(row_for(TABLES[table], values, *source))

    def sources(self) -> list[tuple[str, str]]:
        return sorted(self._hashes.items())


def _j(v: Any) -> Any:
    """JSON columns hold JSON text; None stays None."""
    return None if v is None else json.dumps(v, sort_keys=True)


def _refusal(e: Exception) -> str:
    """'skipped' when a model refused the record's schema (an older record), else 'error'."""
    return "skipped" if "schema" in str(e) else "error"


def _load(path: Path, reader: str, col: Collector, from_dict) -> tuple[Optional[Any], dict, tuple[str, str]]:
    src = col.file(path, reader)
    try:
        raw = json.loads(Path(path).read_text())
        return from_dict(raw), raw, src
    except Exception as e:                                  # reported in sources, not raised
        col.mark(src[0], _refusal(e), f"{type(e).__name__}: {e}")
        return None, {}, src


# ------------------------------------------------------------------ records

def read_records(root: Path, col: Collector) -> None:
    from pipekit.models.compile import CompileRecord
    from pipekit.models.optimize import OptimizeRecord
    from pipekit.models.split_record import SplitRecord

    root = Path(root)
    for table, folder in SUPERSEDED_DIRS.items():         # listed, never read: lets checks label old references
        col.superseded[table] = {d.name: str(d) for d in sorted(root.glob(f"{folder}/*/*")) if d.is_dir()}
    for p in sorted(root.glob("splits/*/*/split.json")):
        rec, raw, src = _load(p, "split", col, SplitRecord.from_dict)
        if rec is None:
            continue
        col.add("splits", dict(
            split_key=rec.record_key, model_name=rec.model_name, net_name=rec.net_name, contract_key=rec.contract_key,
            onnx_sha256=rec.source_sha256, hw_arch=rec.hw_arch, simplify=rec.simplify,
            backbone_sha256=(rec.backbone or {}).get("sha256"), tail_sha256=(rec.tail or {}).get("sha256"),
            har_sha256=(rec.har or {}).get("sha256"), end_nodes=_j(rec.end_nodes), host_ops=_j(rec.host_ops),
            max_abs_diff=_j(rec.max_abs_diff), tools=_j(rec.tools), schema=rec.schema, raw=_j(raw)), src)
        for t in rec.cut_tensors or []:
            col.add("split_cuts", dict(split_key=rec.record_key, tensor=t.get("tensor"), producer=t.get("producer"),
                                       producer_op=t.get("producer_op"), shape=_j(t.get("shape"))), src)

    for p in sorted(root.glob("optimized/*/*/optimize.json")):
        rec, raw, src = _load(p, "optimize", col, OptimizeRecord.from_dict)
        if rec is None:
            continue
        s = summarize(rec.script)
        gates = rec.gates or {}
        col.add("optimize", dict(
            optimize_key=rec.record_key, model_name=rec.model_name, split_key=(rec.inputs or {}).get("split_key"),
            contract_key=rec.contract_key, opt_level=rec.opt_level, ratio_requested=rec.ratio_requested,
            ratio_achieved=rec.ratio_achieved, synthetic=rec.synthetic, tag=rec.tag or "",
            calib_set=rec.calib_set, probe_set=rec.probe_set, calibset_size=rec.calibset_size,
            calib_source=rec.calib_source, dfc_version=(rec.tools or {}).get("hailo-dataflow-compiler"),
            worker_sha256=(rec.inputs or {}).get("worker_sha256"), gates=_j(gates),
            gates_passed=bool(gates) and all(bool(v) for v in gates.values()),
            script=rec.script, script_extra=_j(s["script_extra"]), precision_overrides=_j(s["precision_overrides"]),
            sixteen_bit=s["sixteen_bit"], dw16=s["dw16"], conv16=s["conv16"],
            script_drift=_j(check_against_record(rec.script, raw)), timings_s=_j(rec.timings_s),
            schema=rec.schema, raw=_j(raw)), src)
        for o in rec.outputs or []:
            col.add("optimize_outputs", dict(
                optimize_key=rec.record_key, output=o.get("output"), shape=_j(o.get("shape")),
                native_vs_fp_rel=o.get("native_vs_fp_rel"), fp_vs_quant_snr_db=o.get("fp_vs_quant_snr_db"),
                native_vs_quant_snr_db=o.get("native_vs_quant_snr_db")), src)

    for p in sorted(root.glob("compiled/*/*/compile.json")):
        rec, raw, src = _load(p, "compile", col, CompileRecord.from_dict)
        if rec is None:
            continue
        log = p.parent / "compile.log"
        facts: dict = {}
        if log.is_file():
            lsrc = col.file(log, "compile_log")
            try:
                facts = parse_compile_log(log.read_text(errors="replace"))
            except Exception as e:
                col.mark(lsrc[0], "error", f"{type(e).__name__}: {e}")
        hefs = [(n, f) for n, f in (rec.files or {}).items() if n.endswith(".hef")]
        hef_name, hef = hefs[0] if len(hefs) == 1 else (None, {})
        inputs = rec.inputs or {}
        col.add("compile", dict(
            compile_key=rec.record_key, model_name=rec.model_name, optimize_key=rec.optimize_key,
            contract_key=rec.contract_key, opt_level=rec.opt_level, ratio_requested=rec.ratio_requested,
            ratio_achieved=rec.ratio_achieved, synthetic=rec.synthetic, tag=rec.tag or "", hw_arch=rec.hw_arch,
            compiler_script=_j(list(inputs.get("compiler_script") or [])),
            compiler_extra=_j(list(inputs.get("compiler_extra") or [])),
            contexts_record=rec.contexts, contexts_log=facts.get("contexts"),
            contexts_source=facts.get("contexts_source"), partitions_selected=_j(facts.get("partitions_selected")),
            single_context_failed=rec.single_context_failed, compile_s=(rec.timings_s or {}).get("compile"),
            hef_name=hef_name, hef_sha256=hef.get("sha256"), hef_bytes=hef.get("bytes"),
            tail_sha256=(rec.tail or {}).get("sha256"), dfc_version=(rec.tools or {}).get("hailo-dataflow-compiler"),
            schema=rec.schema, raw=_j(raw)), src)


# ------------------------------------------------------------------ tags

def read_tags(paths: Iterable[Path], col: Collector) -> None:
    import yaml
    for p in sorted(Path(x) for x in paths):
        src = col.file(p, "tags")
        try:
            raw = yaml.safe_load(p.read_text()) or {}
            if not isinstance(raw, dict):
                raise ValueError("expected a mapping record_key -> tag")
        except Exception as e:
            col.mark(src[0], "error", f"{type(e).__name__}: {e}")
            continue
        for k, v in raw.items():
            col.add("tags", dict(record_key=str(k), tag=None if v is None else str(v)), src)


# ------------------------------------------------------------------ keypoint screens

def _num(d: Optional[dict], *path: str) -> Any:
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def read_kpt(paths: Iterable[Path], col: Collector) -> None:
    from pipekit.models.kpt_eval import KptProbeResult
    for p in sorted(Path(x) for x in paths):
        src = col.file(p, "kpt_jsonl")
        bad = []
        for n, line in enumerate(p.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if "status" not in raw:                  # sink header line (tool, config, records)
                    continue
                KptProbeResult.from_dict(raw)            # validates schema and keys; values read from raw
            except Exception as e:
                bad.append(f"line {n}: {type(e).__name__}: {e}")
                continue
            kid = f"{src[1][:12]}:{n}"
            err, pct = raw.get("error_px"), raw.get("error_pct_box")
            col.add("kpt", dict(
                kpt_id=kid, line=n, optimize_key=raw.get("record_key"), tool_version=_num(raw, "tool", "version"),
                created_on=_num(raw, "tool", "created_on"), status=raw.get("status"), model_name=raw.get("model_name"),
                layout=raw.get("layout"), tag=raw.get("tag"), opt_level=raw.get("opt_level"),
                ratio_requested=raw.get("ratio_requested"), n_frames=raw.get("n_frames"),
                gate_passed=_num(raw, "gate", "passed"), gate_rel=_num(raw, "gate", "native_vs_fp_rel"),
                err_median_px=_num(err, "median"), err_p90_px=_num(err, "p90"), err_max_px=_num(err, "max"),
                err_median_pct_box=_num(pct, "median"), err_p90_pct_box=_num(pct, "p90"),
                box_iou_median=_num(raw, "detection", "box_iou_median"), misses=_num(raw, "detection", "misses"),
                score_fp32=_num(raw, "score", "fp32_mean"), score_quant=_num(raw, "score", "quant_mean"),
                message=raw.get("message"), raw=_j(raw)), src)
            for unit, stats in (("px", err), ("pct_box", pct)):
                for g, v in ((stats or {}).get("groups") or {}).items():
                    col.add("kpt_groups", dict(kpt_id=kid, group_name=g, unit=unit, median=v), src)
        if bad:
            col.mark(src[0], "error", "; ".join(bad[:5]) + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else ""))


# ------------------------------------------------------------------ chip sweeps

_BENCH = dict(fps="fps", hw_only_fps="hw_only_fps", frames="num_of_frames", hw_latency_ms="hw_latency",
              overall_latency_ms="overall_latency", power_min_w="min_power", power_avg_w="average_power",
              power_max_w="max_power")
_RUN = dict(_BENCH, temp_min_c="min_temp", temp_avg_c="average_temp", temp_max_c="max_temp")


def _run_row(csv_row: dict, mapping: dict) -> dict:
    out = {k: csv_row.get(v) for k, v in mapping.items()}
    if out.get("frames") is not None:
        out["frames"] = int(out["frames"])
    out["status"] = csv_row.get("status_description")
    return out


def read_chip_session(folder: Path, col: Collector) -> None:
    folder = Path(folder)
    sid = folder.name
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    hashes = {p.relative_to(folder).as_posix(): col.file(p, "chip_file") for p in files}

    manifest_ok = manifest_files = None
    if "MANIFEST.sha256" in hashes:
        listed = co.parse_sha256_lines((folder / "MANIFEST.sha256").read_text())
        manifest_files = len(listed)
        manifest_ok = all(hashes.get(e["path"].removeprefix("./"), (None, None))[1] == e["sha256"] for e in listed)

    env_src = hashes.get("env.txt")
    env = co.parse_env((folder / "env.txt").read_text()) if env_src else {}
    idf, pcie = env.get("identify") or {}, (env.get("pcie") or [{}])[0]
    col.add("chip_sessions", dict(
        session_id=sid, utc_start=env.get("utc_start"), utc_end=env.get("utc_end"), host=env.get("host"),
        kernel=env.get("kernel"), hailortcli=env.get("hailortcli"), firmware=idf.get("firmware"),
        firmware_flags=idf.get("firmware_flags"), serial=idf.get("serial"), part=idf.get("part"),
        product=idf.get("product"), arch=idf.get("arch"), pcie_bdf=pcie.get("bdf"), pcie_speed=pcie.get("speed"),
        pcie_width=pcie.get("width"), cpu_model=env.get("cpu_model"), cpus=env.get("cpus"),
        avx_flags=_j(env.get("avx_flags")), settings=_j(env.get("settings")), manifest_ok=manifest_ok,
        manifest_files=manifest_files, unparsed=_j(env.get("unparsed"))),
        env_src or (str(folder.resolve()), ""))

    for d in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "inputs.sha256").is_file()):
        rel = lambda name: f"{d.name}/{name}"
        src = lambda name: hashes[rel(name)]
        label = d.name.split("_", 1)[1] if "_" in d.name else d.name
        try:
            sha = co.parse_sha256_lines((d / "inputs.sha256").read_text())
            hef = co.parse_hef((d / "parse_hef.txt").read_text()) if (d / "parse_hef.txt").is_file() else {}
            idle = co.parse_measure_power((d / "idle_power.txt").read_text()) if (d / "idle_power.txt").is_file() else {}
            steps = co.parse_steps((d / "steps.tsv").read_text()) if (d / "steps.tsv").is_file() else []
            warm = co.read_csv_row(d / "warmup.csv") if (d / "warmup.csv").is_file() else {}
        except Exception as e:
            col.mark(src("inputs.sha256")[0], "error", f"{d.name}: {type(e).__name__}: {e}")
            continue
        col.add("chip_hefs", dict(
            session_id=sid, folder=d.name, label=label, drift=bool(DRIFT_LABEL.search(label)),
            hef_sha256=sha[0]["sha256"] if sha else None, hef_path=sha[0]["path"] if sha else None,
            input_sha256=sha[1]["sha256"] if len(sha) > 1 else None, input_path=sha[1]["path"] if len(sha) > 1 else None,
            contexts=hef.get("contexts"), hef_streams=_j({"inputs": hef.get("inputs"), "outputs": hef.get("outputs")}),
            idle_w=idle.get("average_w"), idle_samples=idle.get("samples"),
            temp_start_c=warm.get("average_temp") or warm.get("min_temp"),
            utc_start=steps[0]["utc_start"] if steps else None, utc_end=steps[-1]["utc_end"] if steps else None),
            src("inputs.sha256"))
        for s in steps:
            col.add("chip_steps", dict(session_id=sid, folder=d.name, step=s["step"], utc_start=s.get("utc_start"),
                                       utc_end=s.get("utc_end"), rc=s["rc"]), src("steps.tsv"))
        if warm:
            col.add("chip_runs", dict(session_id=sid, folder=d.name, tool="warmup", repeat=0, **_run_row(warm, _RUN)),
                    src("warmup.csv"))
        for tool, mapping in (("benchmark", _BENCH), ("run", _RUN)):
            for f in sorted(d.glob(f"{tool}_*.csv")):
                m = re.fullmatch(rf"{tool}_(\d+)\.csv", f.name)
                if not m:
                    continue
                try:
                    row = co.read_csv_row(f)
                except Exception as e:
                    col.mark(src(f.name)[0], "error", f"{type(e).__name__}: {e}")
                    continue
                col.add("chip_runs", dict(session_id=sid, folder=d.name, tool=tool, repeat=int(m.group(1)),
                                          **_run_row(row, mapping)), src(f.name))
        for which in ("start", "end"):
            f = d / f"counters_{which}.txt"
            if f.is_file():
                c = co.parse_counters(f.read_text())
                col.add("chip_counters", dict(session_id=sid, folder=d.name, which=which, utc=c["utc"],
                                              cpu=_j(c["cpu"]), hailo_interrupts=c["hailo_interrupts"],
                                              interrupts_comparable=False), src(f.name))


# ------------------------------------------------------------------ edge records (edgecheck, bench)

TIMINGS = re.compile(r"timings_(single|pipelined|paced)_(T\d)\.npz")
FRAME_COLUMNS = ("idx", "t_release", "t_send", "t_chip", "t_tail", "t_decode")


def _maxtemp(t: Optional[dict]) -> Optional[float]:
    vals = [v for k, v in (t or {}).items() if k.endswith("_c") and isinstance(v, (int, float))]
    return max(vals) if vals else None


def _stat(d: Optional[dict], k: str) -> Any:
    return (d or {}).get(k)


def read_edge(root: Path, col: Collector) -> None:
    from pipekit.models.bench import BenchRecord
    from pipekit.models.edgecheck import EdgecheckRecord

    root = Path(root)
    for p in sorted(root.glob("edgecheck/*/*/edgecheck.json")):
        rec, raw, src = _load(p, "edgecheck", col, EdgecheckRecord.from_dict)
        if rec is None:
            continue
        ident, h = rec.identity or {}, (rec.identity or {}).get("hailo") or {}
        dev = next(iter(ident.get("pcie") or []), {})
        cpu = ident.get("cpu") or {}
        col.add("edgechecks", dict(
            edgecheck_key=rec.record_key, platform=rec.platform, verdict=rec.verdict,
            module_serial=h.get("serial_number"), hailort=h.get("cli_version"), firmware=h.get("firmware_version"),
            driver=h.get("driver_version"),
            pcie=f"{dev.get('link_speed')} x{dev.get('link_width')}" if dev else None,
            virtualization=ident.get("virtualization"), cpu_model=cpu.get("model"), cpu_cores=cpu.get("cores"),
            avx=_j(cpu.get("avx")), memory_gb=ident.get("memory_gb"), os_version=(ident.get("os") or {}).get("version_id"),
            kernel=ident.get("kernel"), environment_id=ident.get("environment_id"),
            telemetry_levels=_j(rec.telemetry_levels), observers=_j(rec.observers),
            power_probe_w=(rec.power_probe or {}).get("avg_w"),
            not_passed=_j([c for c in rec.checks if c.get("result") != "pass"]),
            created_utc=(rec.created_on or {}).get("utc"), raw=_j(raw)), src)

    for p in sorted(root.glob("bench/*/*/bench.json")):
        rec, raw, src = _load(p, "bench", col, BenchRecord.from_dict)
        if rec is None:
            continue
        ident, h = rec.identity or {}, (rec.identity or {}).get("hailo") or {}
        idle = rec.idle or {}
        col.add("bench", dict(
            bench_key=rec.record_key, compile_key=rec.compile_key, model_name=rec.model_name,
            optimize_key=rec.optimize_key, opt_level=rec.opt_level, ratio_requested=rec.ratio_requested,
            tag=rec.tag or "", platform=rec.platform, module_serial=rec.module_serial,
            environment_id=rec.environment_id, hailort=rec.hailort_version, probe_set=rec.probe_set,
            decoder=rec.decoder, clip_set=(rec.params or {}).get("clip_set"), contexts=rec.contexts, contexts_record=rec.contexts_record,
            hef_sha256=(rec.hef or {}).get("sha256"), tail_sha256=(rec.tail or {}).get("sha256"),
            idle_w=idle.get("avg_w"), idle_temp_c=_maxtemp(idle.get("temperature")),
            cooldown_s=(rec.cooldown or {}).get("seconds"), scheduling=(rec.chip or {}).get("scheduling"),
            power_mode=(rec.chip or {}).get("power_mode"), params=_j(rec.params), notes=_j(rec.notes),
            bundle_id=(rec.created_on or {}).get("bundle_id"), created_utc=(rec.created_on or {}).get("utc"),
            raw=_j(raw)), src)
        for w in rec.windows or []:
            pw, cnt = w.get("power") or {}, w.get("counters") or {}
            col.add("bench_windows", dict(
                bench_key=rec.record_key, mode=w.get("mode"), level=w.get("level"),
                utc_start=w.get("utc_start"), utc_end=w.get("utc_end"), frames=w.get("frames"),
                seconds=w.get("seconds"), fps=w.get("fps"),
                lat_p50=_stat(w.get("latency_ms"), "p50"), lat_p95=_stat(w.get("latency_ms"), "p95"),
                lat_p99=_stat(w.get("latency_ms"), "p99"), lat_mean=_stat(w.get("latency_ms"), "mean"),
                lat_min=_stat(w.get("latency_ms"), "min"), lat_max=_stat(w.get("latency_ms"), "max"),
                chip_p50=_stat(w.get("chip_ms"), "p50"), chip_p95=_stat(w.get("chip_ms"), "p95"),
                tail_p50=_stat(w.get("tail_ms"), "p50"), tail_p95=_stat(w.get("tail_ms"), "p95"),
                decode_p50=_stat(w.get("decode_ms"), "p50"), decode_p95=_stat(w.get("decode_ms"), "p95"),
                release_p50=_stat(w.get("latency_from_release_ms"), "p50"),
                release_p95=_stat(w.get("latency_from_release_ms"), "p95"),
                late_releases=w.get("late_releases"),
                power_avg_w=pw.get("avg_w"), power_min_w=pw.get("min_w"), power_max_w=pw.get("max_w"),
                power_samples=pw.get("samples"), power_error=pw.get("error"),
                temp_start_c=_maxtemp(w.get("temp_start")), temp_end_c=_maxtemp(w.get("temp_end")),
                mj_per_frame=w.get("mj_per_frame"), busy_j=cnt.get("busy"), steal_j=cnt.get("steal"),
                total_j=cnt.get("total"), self_cpu_j=cnt.get("self_cpu"),
                hailo_irq=sum((cnt.get("hailo_irq") or {}).values()) if cnt.get("hailo_irq") is not None else None,
                spec=_j(w.get("spec"))), src)
        _read_timings(p.parent, rec, col, src)


def _read_timings(d: Path, rec, col: Collector, rec_src: tuple[str, str]) -> None:
    import numpy as np
    for name in sorted(rec.files or {}):
        m = TIMINGS.fullmatch(name)
        if not m:
            continue
        f = d / name
        if not f.is_file():
            col.mark(rec_src[0], "error", f"{name} listed in bench.json but missing")
            continue
        fsrc = col.file(f, "bench_timings")
        if fsrc[1] != rec.files[name].get("sha256"):
            col.mark(fsrc[0], "error", f"sha256 differs from bench.json")
            continue
        try:
            with np.load(f, allow_pickle=False) as z:
                cols = {c: z[c].tolist() for c in FRAME_COLUMNS}
        except Exception as e:
            col.mark(fsrc[0], "error", f"{type(e).__name__}: {e}")
            continue
        mode, level = m.group(1), m.group(2)
        for vals in zip(*(cols[c] for c in FRAME_COLUMNS)):
            col.add("bench_frames", dict(bench_key=rec.record_key, mode=mode, level=level,
                                         **dict(zip(FRAME_COLUMNS, vals))), fsrc)


# ------------------------------------------------------------------ host observer CSVs

OBS_INT = ("epoch_ns", "vcpu_run_ns", "vcpu_wait_ns", "vcpu_slices", "qemu_utime", "qemu_stime", "vfio_irq", "rapl_uj")


def _to(v: str, kind):
    v = v.strip()
    if v == "":
        return None
    return kind(v)


def read_observers(paths: Iterable[Path], col: Collector) -> None:
    for p in sorted(Path(x) for x in paths):
        src = col.file(p, "observer")
        meta: dict[str, str] = {}
        header, n_ok, bad, last_utc, end = None, 0, 0, None, None
        try:
            lines = p.read_text().splitlines()
        except Exception as e:
            col.mark(src[0], "error", f"{type(e).__name__}: {e}")
            continue
        for n, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            if line.startswith("#"):
                body = line[1:].strip()
                if body.startswith("host_observer"):
                    meta.update(t.split("=", 1) for t in body.split()[1:] if "=" in t)
                elif body.startswith("end ") or " gone " in body:
                    end = body.split()[-1]
                continue
            if header is None:
                header = [h.strip() for h in line.split(",")]
                continue
            vals = line.split(",")
            if len(vals) != len(header):
                bad += 1
                continue
            d = dict(zip(header, vals))
            try:
                row = {k: _to(d.get(k, ""), int) for k in OBS_INT}
                row.update(utc=d.get("utc"), load1=_to(d.get("load1", ""), float))
            except ValueError:
                bad += 1
                continue
            col.add("observer_samples", dict(observer_file=p.name, seq=n, **row), src)
            n_ok, last_utc = n_ok + 1, d.get("utc")
        col.add("observer_sessions", dict(
            observer_file=p.name, host=meta.get("host"), vmid=meta.get("vmid"), pid=meta.get("pid"),
            bdf=meta.get("bdf"), interval_s=float(meta["interval"]) if meta.get("interval") else None,
            kernel=meta.get("kernel"), rapl=meta.get("rapl"), utc_start=meta.get("start"),
            utc_end=end or last_utc, samples=n_ok, bad_rows=bad), src)
        if header is None:
            col.mark(src[0], "error", "no column header line")
