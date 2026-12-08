"""
Catalog family: the tables of the analysis catalog and the per-frame Parquet layout, defined once.

The catalog (pipekit.catalog) is derived from the pipeline's records and rebuilt from scratch; these specs
are its schema for every backend: DuckDB now, Parquet beside it, Postgres later (design:
claude/catalog_design.org, sections 5 and 9). Pure standard library.

Conventions
- Types: text, double, bigint, boolean, json (text holding JSON; jsonb in Postgres). Times are ISO-8601 UTC
  text, as the sources write them.
- Every table except catalog_meta, sources and checks carries source_path and source_sha256 (C2), added by
  TableSpec itself; record tables also carry raw (the whole record as JSON), so a field not promoted to a
  column is still queryable.
- Primary and foreign keys are declared here and enforced by pipekit.catalog.checks, not by the database:
  a duplicate or an orphan is reported in the checks table instead of aborting the build (C3).
- Tables for clips, segments, references, evaluations, jitter and fidelity (design 5.5) are added with the
  workflows that write their sources (W2-W8). PER_FRAME (design 5.6) is fixed now, so those writers follow it.
- bench_frames is the one per-frame table copied into the catalog (from the bench records' npz timings, decision
  of 2026-12-08): small fixed columns, and the edge env has no Parquet writer. Keypoints stay read in place.

Bump CATALOG_SCHEMA when a table or column changes meaning; the catalog key includes it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

CATALOG_SCHEMA = 2                  # 2: bench, edgecheck and host observer tables (2026-12-08)
TYPES = ("text", "double", "bigint", "boolean", "json")
SEVERITIES = ("error", "warning", "info")


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    type: str
    doc: str = ""
    nullable: bool = True

    def __post_init__(self):
        if self.type not in TYPES:
            raise ValueError(f"column {self.name}: type {self.type!r} not in {TYPES}")


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    table: str
    ref_columns: tuple[str, ...]
    severity: str = "warning"          # what an orphan is: error (lineage broken) or warning (expected gaps)

    def __post_init__(self):
        if self.severity not in SEVERITIES:
            raise ValueError(f"foreign key severity {self.severity!r} not in {SEVERITIES}")


@dataclass(frozen=True)
class TableSpec:
    name: str
    doc: str
    columns: tuple[ColumnSpec, ...]
    primary_key: tuple[str, ...]
    foreign_keys: tuple[ForeignKey, ...] = ()
    provenance: bool = True            # add source_path, source_sha256
    raw: bool = False                  # add raw (the whole source record as JSON)
    all_columns: tuple[ColumnSpec, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        cols = list(self.columns)
        if self.raw:
            cols.append(ColumnSpec("raw", "json", "the whole source record"))
        if self.provenance:
            cols += [ColumnSpec("source_path", "text", "file the row came from", nullable=False),
                     ColumnSpec("source_sha256", "text", "sha256 of that file", nullable=False)]
        names = [c.name for c in cols]
        if len(set(names)) != len(names):
            raise ValueError(f"table {self.name}: duplicate column names")
        missing = [k for k in self.primary_key if k not in names]
        for fk in self.foreign_keys:
            missing += [k for k in fk.columns if k not in names]
        if missing:
            raise ValueError(f"table {self.name}: keys name unknown columns {missing}")
        object.__setattr__(self, "all_columns", tuple(cols))

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.all_columns)

    def column(self, name: str) -> ColumnSpec:
        for c in self.all_columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name}.{name}")


def C(name: str, type_: str, doc: str = "", nullable: bool = True) -> ColumnSpec:
    return ColumnSpec(name, type_, doc, nullable)


def FK(cols, table, ref, severity="warning") -> ForeignKey:
    as_t = lambda v: (v,) if isinstance(v, str) else tuple(v)
    return ForeignKey(as_t(cols), table, as_t(ref), severity)


# ------------------------------------------------------------------ provenance

CATALOG_META = TableSpec(
    "catalog_meta", "one row: the catalog itself", (
        C("catalog_key", "text", "sha256 of schema, code and sources, first 16 hex", False),
        C("catalog_schema", "bigint", "CATALOG_SCHEMA", False),
        C("built_at", "text", "UTC, information only (not in the key)"),
        C("pipekit_commit", "text", "git HEAD of setup/ when built, if available"),
        C("code_sha256", "text", "sha256 of the catalog code and views (part of the key)"),
        C("config", "json", "the catalog config as used"),
        C("counts", "json", "rows per table"),
    ), ("catalog_key",), provenance=False)

SOURCES = TableSpec(
    "sources", "every file the build read or hashed", (
        C("path", "text", "absolute path", False),
        C("sha256", "text", "", False),
        C("bytes", "bigint"),
        C("reader", "text", "which reader handled it"),
        C("status", "text", "ok | skipped (older schema) | error", False),
        C("message", "text"),
    ), ("path",), provenance=False)

CHECKS = TableSpec(
    "checks", "problems found by pipekit.catalog.checks (also checks.json); read through v_problems", (
        C("check_id", "text", "sha256 of kind, table, subject and message, first 16 hex", False),
        C("severity", "text", "error | warning | info", False),
        C("kind", "text", "source, primary_key, foreign_key, contexts, script_drift, manifest, steps", False),
        C("table_name", "text"),
        C("subject", "text", "the key or path concerned"),
        C("message", "text", "", False),
    ), ("check_id",), provenance=False)

# ------------------------------------------------------------------ records under ARTIFACT_ROOT

SPLITS = TableSpec(
    "splits", "split.json (SplitRecord)", (
        C("split_key", "text", "record_key", False),
        C("model_name", "text"), C("net_name", "text"), C("contract_key", "text"),
        C("onnx_sha256", "text", "the source ONNX the split was made from"), C("hw_arch", "text"), C("simplify", "boolean"),
        C("backbone_sha256", "text"), C("tail_sha256", "text"), C("har_sha256", "text"),
        C("end_nodes", "json"), C("host_ops", "json"), C("max_abs_diff", "json"), C("tools", "json"),
        C("schema", "bigint"),
    ), ("split_key",), raw=True)

SPLIT_CUTS = TableSpec(
    "split_cuts", "cut tensors of a split", (
        C("split_key", "text", "", False), C("tensor", "text", "", False),
        C("producer", "text"), C("producer_op", "text"), C("shape", "json"),
    ), ("split_key", "tensor"), (FK("split_key", "splits", "split_key", "error"),))

OPTIMIZE = TableSpec(
    "optimize", "optimize.json (OptimizeRecord) with its model script read by pipekit.hailo.model_script", (
        C("optimize_key", "text", "record_key", False),
        C("model_name", "text"), C("split_key", "text", "inputs.split_key"), C("contract_key", "text"),
        C("opt_level", "bigint"), C("ratio_requested", "double"), C("ratio_achieved", "double"),
        C("synthetic", "boolean"), C("tag", "text", "'' when the record predates tags"),
        C("calib_set", "text"), C("probe_set", "text"), C("calibset_size", "bigint"), C("calib_source", "text"),
        C("dfc_version", "text"), C("worker_sha256", "text"),
        C("gates", "json"), C("gates_passed", "boolean", "every gate true"),
        C("script", "text", "the model script DFC ran"),
        C("script_extra", "json", "lines beyond the base script"),
        C("precision_overrides", "json", "quantization_param lines with precision_mode ([] when none)"),
        C("sixteen_bit", "boolean"), C("dw16", "boolean"), C("conv16", "boolean"),
        C("script_drift", "json", "record fields that disagree with the script ([] when none)"),
        C("timings_s", "json"), C("schema", "bigint"),
    ), ("optimize_key",), (FK("split_key", "splits", "split_key", "error"),), raw=True)

OPTIMIZE_OUTPUTS = TableSpec(
    "optimize_outputs", "per-output emulation metrics of an optimize record (probe set)", (
        C("optimize_key", "text", "", False), C("output", "bigint", "", False), C("shape", "json"),
        C("native_vs_fp_rel", "double"), C("fp_vs_quant_snr_db", "double"), C("native_vs_quant_snr_db", "double"),
    ), ("optimize_key", "output"), (FK("optimize_key", "optimize", "optimize_key", "error"),))

COMPILE = TableSpec(
    "compile", "compile.json (CompileRecord) with its compile.log re-parsed by today's parse_compile_log", (
        C("compile_key", "text", "record_key", False),
        C("model_name", "text"), C("optimize_key", "text"), C("contract_key", "text"),
        C("opt_level", "bigint"), C("ratio_requested", "double"), C("ratio_achieved", "double"),
        C("synthetic", "boolean"), C("tag", "text"), C("hw_arch", "text"),
        C("compiler_script", "json", "inputs.compiler_script ([] when none)"),
        C("compiler_extra", "json"),
        C("contexts_record", "bigint", "as stored in compile.json"),
        C("contexts_log", "bigint", "compile.log re-parsed today"),
        C("contexts_source", "text", "kernels | partition | mapping (how the log count was found)"),
        C("partitions_selected", "json"), C("single_context_failed", "boolean"),
        C("compile_s", "double"), C("hef_name", "text"), C("hef_sha256", "text"), C("hef_bytes", "bigint"),
        C("tail_sha256", "text"), C("dfc_version", "text"), C("schema", "bigint"),
    ), ("compile_key",), (FK("optimize_key", "optimize", "optimize_key", "error"),), raw=True)

TAGS = TableSpec(
    "tags", "entries of tags files (pipekit/config/tags_*.yaml): optimize key -> tag", (
        C("record_key", "text", "", False), C("tag", "text"),
    ), ("record_key", "source_path"))

# ------------------------------------------------------------------ keypoint screens (kpt_probe JSONL)

KPT = TableSpec(
    "kpt", "kpt_probe result lines (KptProbeResult)", (
        C("kpt_id", "text", "source sha256 (12 hex) : line number", False),
        C("line", "bigint"), C("optimize_key", "text", "record_key of the screened record"),
        C("tool_version", "text"), C("created_on", "text"), C("status", "text"),
        C("model_name", "text"), C("layout", "text"), C("tag", "text"),
        C("opt_level", "bigint"), C("ratio_requested", "double"), C("n_frames", "bigint"),
        C("gate_passed", "boolean"), C("gate_rel", "double"),
        C("err_median_px", "double"), C("err_p90_px", "double"), C("err_max_px", "double"),
        C("err_median_pct_box", "double"), C("err_p90_pct_box", "double"),
        C("box_iou_median", "double"), C("misses", "bigint"),
        C("score_fp32", "double"), C("score_quant", "double"), C("message", "text"),
    ), ("kpt_id",), (FK("optimize_key", "optimize", "optimize_key", "warning"),), raw=True)

KPT_GROUPS = TableSpec(
    "kpt_groups", "median error per keypoint group of a kpt result", (
        C("kpt_id", "text", "", False), C("group_name", "text", "body, ankles, feet, face, hands", False),
        C("unit", "text", "px | pct_box", False), C("median", "double"),
    ), ("kpt_id", "group_name", "unit"), (FK("kpt_id", "kpt", "kpt_id", "error"),))

# ------------------------------------------------------------------ chip sweeps (chip_pilot.sh folders)

CHIP_SESSIONS = TableSpec(
    "chip_sessions", "a chip_pilot.sh output folder: env.txt and the manifest check", (
        C("session_id", "text", "folder name, e.g. out_20261207T0013Z", False),
        C("utc_start", "text"), C("utc_end", "text"), C("host", "text"), C("kernel", "text"),
        C("hailortcli", "text"), C("firmware", "text"), C("firmware_flags", "text"),
        C("serial", "text", "module serial: the identity of the chip"), C("part", "text"), C("product", "text"),
        C("arch", "text"), C("pcie_bdf", "text"), C("pcie_speed", "text"), C("pcie_width", "bigint"),
        C("cpu_model", "text"), C("cpus", "bigint"), C("avx_flags", "json"), C("settings", "json"),
        C("manifest_ok", "boolean", "MANIFEST.sha256 verified; null when the folder has none"),
        C("manifest_files", "bigint"), C("unparsed", "json"),
    ), ("session_id",))

CHIP_HEFS = TableSpec(
    "chip_hefs", "one HEF folder of a session", (
        C("session_id", "text", "", False), C("folder", "text", "", False), C("label", "text"),
        C("drift", "boolean", "label ends with _drift<k>"),
        C("hef_sha256", "text"), C("hef_path", "text"), C("input_sha256", "text"), C("input_path", "text"),
        C("contexts", "bigint", "parse-hef: the authoritative count (C10)"), C("hef_streams", "json"),
        C("idle_w", "double"), C("idle_samples", "bigint"), C("temp_start_c", "double", "warm-up temperature"),
        C("utc_start", "text"), C("utc_end", "text"),
    ), ("session_id", "folder"),
    (FK("session_id", "chip_sessions", "session_id", "error"),
     FK("hef_sha256", "compile", "hef_sha256", "warning")))

CHIP_RUNS = TableSpec(
    "chip_runs", "one hailortcli run: benchmark_<r>.csv, run_<r>.csv, warmup.csv (repeat 0)", (
        C("session_id", "text", "", False), C("folder", "text", "", False),
        C("tool", "text", "benchmark | run | warmup", False), C("repeat", "bigint", "", False),
        C("status", "text"), C("fps", "double"), C("hw_only_fps", "double"), C("frames", "bigint"),
        C("hw_latency_ms", "double"), C("overall_latency_ms", "double"),
        C("power_min_w", "double"), C("power_avg_w", "double"), C("power_max_w", "double"),
        C("temp_min_c", "double"), C("temp_avg_c", "double"), C("temp_max_c", "double"),
    ), ("session_id", "folder", "tool", "repeat"),
    (FK(("session_id", "folder"), "chip_hefs", ("session_id", "folder"), "error"),))

CHIP_STEPS = TableSpec(
    "chip_steps", "steps.tsv: one step of a HEF folder", (
        C("session_id", "text", "", False), C("folder", "text", "", False), C("step", "text", "", False),
        C("utc_start", "text"), C("utc_end", "text"), C("rc", "bigint"),
    ), ("session_id", "folder", "step"),
    (FK(("session_id", "folder"), "chip_hefs", ("session_id", "folder"), "error"),))

CHIP_COUNTERS = TableSpec(
    "chip_counters", "counters_start / counters_end of a HEF folder", (
        C("session_id", "text", "", False), C("folder", "text", "", False), C("which", "text", "start | end", False),
        C("utc", "text"), C("cpu", "json", "/proc/stat cpu jiffies by field"),
        C("hailo_interrupts", "text", "the /proc/interrupts line, or null"),
        C("interrupts_comparable", "boolean", "false: the line resets with every opening of the device"),
    ), ("session_id", "folder", "which"),
    (FK(("session_id", "folder"), "chip_hefs", ("session_id", "folder"), "error"),))

# ------------------------------------------------------------------ edge records (pipekit edgecheck, bench)

EDGECHECKS = TableSpec(
    "edgechecks", "edgecheck.json (EdgecheckRecord): what an edge host is and which telemetry it has", (
        C("edgecheck_key", "text", "record_key", False),
        C("platform", "text", "target name: edgesim | upboard"), C("verdict", "text", "pass | warn | fail"),
        C("module_serial", "text"), C("hailort", "text"), C("firmware", "text"), C("driver", "text"),
        C("pcie", "text", "current link, e.g. '8.0 GT/s PCIe x2'"), C("virtualization", "text"),
        C("cpu_model", "text"), C("cpu_cores", "bigint"), C("avx", "json"), C("memory_gb", "double"),
        C("os_version", "text"), C("kernel", "text"), C("environment_id", "text"),
        C("telemetry_levels", "json"), C("observers", "json"), C("power_probe_w", "double"),
        C("not_passed", "json", "checks whose result is not pass"), C("created_utc", "text"),
    ), ("edgecheck_key",), raw=True)

BENCH = TableSpec(
    "bench", "bench.json (BenchRecord): one HEF on one platform and module, modes single / pipelined / paced", (
        C("bench_key", "text", "record_key", False),
        C("compile_key", "text"), C("model_name", "text"), C("optimize_key", "text"),
        C("opt_level", "bigint"), C("ratio_requested", "double"), C("tag", "text", "the contract's tag (plan rule)"),
        C("platform", "text"), C("module_serial", "text"), C("environment_id", "text"), C("hailort", "text"),
        C("probe_set", "text"), C("decoder", "text"),
        C("clip_set", "text", "mode clip (video keypoints); null for probe-set records"),
        C("contexts", "bigint", "parse-hef on the edge (C10)"), C("contexts_record", "bigint"),
        C("hef_sha256", "text"), C("tail_sha256", "text"),
        C("idle_w", "double"), C("idle_temp_c", "double"), C("cooldown_s", "double"),
        C("scheduling", "text"), C("power_mode", "text"),
        C("params", "json", "the contract params (part of the record key)"), C("notes", "json"),
        C("bundle_id", "text"), C("created_utc", "text"),
    ), ("bench_key",), (FK("compile_key", "compile", "compile_key", "error"),), raw=True)

BENCH_WINDOWS = TableSpec(
    "bench_windows", "one timed window of a bench record (mode x level); times in ms, counters in jiffies (USER_HZ 100)", (
        C("bench_key", "text", "", False), C("mode", "text", "single | pipelined | paced", False),
        C("level", "text", "T1 (counters) | T2 (+ chip power)", False),
        C("utc_start", "text"), C("utc_end", "text"), C("frames", "bigint"), C("seconds", "double"), C("fps", "double"),
        C("lat_p50", "double", "t_send -> t_decode"), C("lat_p95", "double"), C("lat_p99", "double"),
        C("lat_mean", "double"), C("lat_min", "double"), C("lat_max", "double"),
        C("chip_p50", "double", "t_send -> t_chip (write, chip, read back; queueing in pipelined)"), C("chip_p95", "double"),
        C("tail_p50", "double"), C("tail_p95", "double"), C("decode_p50", "double"), C("decode_p95", "double"),
        C("release_p50", "double", "paced: t_release -> t_decode"), C("release_p95", "double"),
        C("late_releases", "bigint", "paced: sends more than 10 % of a period after their target"),
        C("power_avg_w", "double"), C("power_min_w", "double"), C("power_max_w", "double"),
        C("power_samples", "bigint"), C("power_error", "text"),
        C("temp_start_c", "double", "max of the two sensors"), C("temp_end_c", "double"),
        C("mj_per_frame", "double", "power_avg_w / fps"),
        C("busy_j", "bigint", "guest /proc/stat user+nice+system+irq+softirq; ORT spin-waiting counts as busy"),
        C("steal_j", "bigint"), C("total_j", "bigint"), C("self_cpu_j", "bigint", "the runner process"),
        C("hailo_irq", "bigint", "guest hailo interrupts, summed over lines"), C("spec", "json"),
    ), ("bench_key", "mode", "level"), (FK("bench_key", "bench", "bench_key", "error"),))

BENCH_FRAMES = TableSpec(
    "bench_frames", "timings_<mode>_<level>.npz of a bench record, one row per frame; monotonic ns (derived: "
                    "rebuilt with the catalog)", (
        C("bench_key", "text", "", False), C("mode", "text", "", False), C("level", "text", "", False),
        C("idx", "bigint", "frame index in the window (probe frame = idx mod set size)", False),
        C("t_release", "bigint"), C("t_send", "bigint"), C("t_chip", "bigint"), C("t_tail", "bigint"),
        C("t_decode", "bigint"),
    ), ("bench_key", "mode", "level", "idx"), (FK(("bench_key", "mode", "level"), "bench_windows",
                                                   ("bench_key", "mode", "level"), "error"),))

OBSERVER_SESSIONS = TableSpec(
    "observer_sessions", "a host_observer.sh CSV (setup/pve): its # header and row counts", (
        C("observer_file", "text", "file name", False),
        C("host", "text"), C("vmid", "text"), C("pid", "text"), C("bdf", "text"), C("interval_s", "double"),
        C("kernel", "text"), C("rapl", "text"), C("utc_start", "text"), C("utc_end", "text"),
        C("samples", "bigint"), C("bad_rows", "bigint"),
    ), ("observer_file",))

OBSERVER_SAMPLES = TableSpec(
    "observer_samples", "one host_observer.sh row: cumulative counters of the VM seen from the Proxmox host", (
        C("observer_file", "text", "", False), C("seq", "bigint", "line number in the file", False),
        C("utc", "text"), C("epoch_ns", "bigint"),
        C("vcpu_run_ns", "bigint"), C("vcpu_wait_ns", "bigint"), C("vcpu_slices", "bigint"),
        C("qemu_utime", "bigint"), C("qemu_stime", "bigint"),
        C("vfio_irq", "bigint", "restarts with each opening of the device"), C("rapl_uj", "bigint", "wraps"),
        C("load1", "double"),
    ), ("observer_file", "seq"), (FK("observer_file", "observer_sessions", "observer_file", "error"),))

# order = load order (referenced tables first)
TABLES: dict[str, TableSpec] = {t.name: t for t in (
    CATALOG_META, SOURCES, CHECKS, SPLITS, SPLIT_CUTS, OPTIMIZE, OPTIMIZE_OUTPUTS, COMPILE, TAGS,
    KPT, KPT_GROUPS, CHIP_SESSIONS, CHIP_HEFS, CHIP_RUNS, CHIP_STEPS, CHIP_COUNTERS,
    EDGECHECKS, BENCH, BENCH_WINDOWS, BENCH_FRAMES, OBSERVER_SESSIONS, OBSERVER_SAMPLES)}

# ------------------------------------------------------------------ per-frame Parquet (W4 / W8 records)

PER_FRAME_SCHEMA = 1
PER_FRAME = TableSpec(
    "per_frame", "one row per frame and joint; one file per reference or evaluation record; sorted by joint, "
                 "then item (design 5.6). Not a catalog table: read in place through v_frames.", (
        C("clip_key", "text", "the clip set", False),
        C("item", "bigint", "clip item index (joins clip_items: frame, ts_dev, box)", False),
        C("joint", "bigint", "keypoint index in the model's layout", False),
        C("x_model", "double", "model-input pixels"), C("y_model", "double"),
        C("x_frame", "double", "upright frame pixels"), C("y_frame", "double"),
        C("score", "double"), C("box_h", "double", "person box height in frame pixels"),
        C("x_mm", "double", "camera coordinates when depth is joined"), C("y_mm", "double"), C("z_mm", "double"),
        C("depth_valid", "boolean"),
    ), ("clip_key", "item", "joint"), provenance=False)


def table(name: str) -> TableSpec:
    try:
        return TABLES[name]
    except KeyError:
        raise KeyError(f"no catalog table {name!r}; tables: {sorted(TABLES)}") from None


def ddl(spec: TableSpec, type_map: dict[str, str], not_null: bool = True) -> str:
    """CREATE TABLE for one backend. No key constraints: pipekit.catalog.checks reports duplicates and orphans."""
    cols = [f"{c.name} {type_map[c.type]}{'' if c.nullable or not not_null else ' NOT NULL'}" for c in spec.all_columns]
    return f"CREATE TABLE {spec.name} (\n    " + ",\n    ".join(cols) + "\n)"


def empty_rows() -> dict[str, list[dict]]:
    return {name: [] for name in TABLES}


def row_for(spec: TableSpec, values: dict, source_path: Optional[str] = None,
            source_sha256: Optional[str] = None) -> dict:
    """A full row: every column present (missing -> None); unknown keys are a programming error."""
    unknown = set(values) - set(spec.column_names)
    if unknown:
        raise KeyError(f"{spec.name}: unknown columns {sorted(unknown)}")
    row = {c: values.get(c) for c in spec.column_names}
    if spec.provenance:
        row["source_path"], row["source_sha256"] = source_path, source_sha256
    return row
