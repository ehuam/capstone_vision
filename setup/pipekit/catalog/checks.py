"""
Checks: what must be true before a figure from the catalog can be trusted (C3). Rows in, check rows out;
nothing here raises on bad data. The build writes the result as the checks table and checks.json, and
--strict turns any error into a failed build.

    kind            severity                    finds
    source          error / info                a source the readers could not use (info: an older schema)
    primary_key     error                       two rows with the same key
    foreign_key     per ForeignKey.severity     a row whose referenced row is missing (an orphan); info when the
                                                referenced record was moved to *_superseded/ (e.g. a kpt screen
                                                of a superseded optimize record)
    contexts        warning                     chip (parse-hef), compile.log and compile.json disagree
    script_drift    error                       an optimize record's fields differ from its own script
    manifest        error / info                a sweep folder that fails its MANIFEST.sha256 (info: none)
    steps           warning                     a chip_pilot.sh step with a non-zero exit code
    bench           warning / info              T2 and T1 FPS of one mode differ by more than T2_T1_TOL_PCT
                                                (noise or measurement disturbance); a T2 window without a
                                                power reading (warning); paced late releases (info: saturated
                                                when more than 10 % of frames, the model is slower than the pace)
    edgecheck       warning                     an edgecheck verdict other than pass
    observer        warning                     an observer CSV with rows that did not parse
Bench records also feed the contexts check: their parse-hef count is a chip count like the sweep's.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any, Iterable

from pipekit.core.hashing import sha256_json
from pipekit.models.catalog import TABLES, row_for

SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
T2_T1_TOL_PCT = 5.0     # 2026-12-08: host-bound YOLO n / s swing up to 9 % both ways between T1 and T2 (noise);
                        # chip-bound models agree within 0.03 %


def _check(severity: str, kind: str, table: str | None, subject: Any, message: str) -> dict:
    cid = sha256_json([kind, table, str(subject), message])[:16]
    return row_for(TABLES["checks"], dict(check_id=cid, severity=severity, kind=kind, table_name=table,
                                          subject=None if subject is None else str(subject), message=message))


def _key(row: dict, cols: Iterable[str]) -> tuple:
    return tuple(row.get(c) for c in cols)


def check_sources(rows: dict) -> list[dict]:
    out = []
    for s in rows["sources"]:
        if s["status"] == "skipped":
            out.append(_check("info", "source", None, s["path"], f"skipped ({s['reader']}): {s['message']}"))
        elif s["status"] != "ok":
            out.append(_check("error", "source", None, s["path"], f"{s['status']} ({s['reader']}): {s['message']}"))
    return out


def check_keys(rows: dict, superseded: dict[str, dict[str, str]] | None = None) -> list[dict]:
    out, superseded = [], superseded or {}
    for name, spec in TABLES.items():
        data = rows.get(name) or []
        counts = Counter(_key(r, spec.primary_key) for r in data)
        for k, n in sorted(counts.items(), key=lambda kv: str(kv[0])):
            if n > 1:
                out.append(_check("error", "primary_key", name, k, f"{n} rows with {dict(zip(spec.primary_key, k))}"))
        for fk in spec.foreign_keys:
            ref = {_key(r, fk.ref_columns) for r in rows.get(fk.table) or []}
            missing = sorted({_key(r, fk.columns) for r in data
                              if all(v is not None for v in _key(r, fk.columns)) and _key(r, fk.columns) not in ref},
                             key=str)
            moved = superseded.get(fk.table, {})
            for k in missing:
                if len(k) == 1 and k[0] in moved:
                    out.append(_check("info", "foreign_key", name, k,
                                      f"{dict(zip(fk.columns, k))} refers to a superseded record ({moved[k[0]]})"))
                else:
                    out.append(_check(fk.severity, "foreign_key", name, k,
                                      f"{dict(zip(fk.columns, k))} has no row in {fk.table}"))
    return out


def check_contexts(rows: dict) -> list[dict]:
    """C10: the chip's parse-hef count is the truth; the record and the re-parsed log are cross-checks."""
    chip = defaultdict(set)
    for h in rows["chip_hefs"] + (rows.get("bench") or []):
        if h["hef_sha256"] and h["contexts"] is not None:
            chip[h["hef_sha256"]].add(h["contexts"])
    out = []
    for c in rows["compile"]:
        seen = {"record": c["contexts_record"], "log": c["contexts_log"]}
        for i, v in enumerate(sorted(chip.get(c["hef_sha256"], ()))):
            seen[f"chip{'' if i == 0 else i}"] = v
        vals = {v for v in seen.values() if v is not None}
        if len(vals) > 1:
            out.append(_check("warning", "contexts", "compile", c["compile_key"],
                              "contexts disagree: " + ", ".join(f"{k} {v}" for k, v in seen.items() if v is not None)))
    return out


def check_script_drift(rows: dict) -> list[dict]:
    out = []
    for o in rows["optimize"]:
        drift = json.loads(o["script_drift"]) if o["script_drift"] else []
        for d in drift:
            out.append(_check("error", "script_drift", "optimize", o["optimize_key"], d))
    return out


def check_chip(rows: dict) -> list[dict]:
    out = []
    for s in rows["chip_sessions"]:
        if s["manifest_ok"] is False:
            out.append(_check("error", "manifest", "chip_sessions", s["session_id"],
                              "files differ from MANIFEST.sha256 (or are missing)"))
        elif s["manifest_ok"] is None:
            out.append(_check("info", "manifest", "chip_sessions", s["session_id"], "no MANIFEST.sha256"))
    for st in rows["chip_steps"]:
        if st["rc"] != 0:
            out.append(_check("warning", "steps", "chip_steps", f"{st['session_id']}/{st['folder']}/{st['step']}",
                              f"exit code {st['rc']}"))
    return out


def check_edge(rows: dict) -> list[dict]:
    out = []
    by: dict[tuple, dict] = defaultdict(dict)
    for w in rows.get("bench_windows") or []:
        by[(w["bench_key"], w["mode"])][w["level"]] = w
    for (key, mode), lv in sorted(by.items()):
        t1, t2 = lv.get("T1"), lv.get("T2")
        if t1 and t2 and t1["fps"] and t2["fps"]:
            d = (t2["fps"] - t1["fps"]) * 100.0 / t1["fps"]
            if abs(d) > T2_T1_TOL_PCT:
                out.append(_check("warning", "bench", "bench_windows", f"{key}/{mode}",
                                  f"T2 FPS {t2['fps']:.2f} vs T1 {t1['fps']:.2f} ({d:+.1f} %): run-to-run noise "
                                  f"or measurement disturbance"))
        if t2 and (t2["power_error"] or t2["power_avg_w"] is None):
            out.append(_check("warning", "bench", "bench_windows", f"{key}/{mode}/T2",
                              f"no power reading: {t2['power_error'] or 'missing'}"))
        for level, w in sorted(lv.items()):
            late, frames = w["late_releases"] or 0, w["frames"] or 0
            if late:
                what = "saturated: the model is slower than the pace" if late * 10 > frames else "late releases"
                out.append(_check("info", "bench", "bench_windows", f"{key}/{mode}/{level}",
                                  f"{late} of {frames} releases late ({what})"))
    for e in rows.get("edgechecks") or []:
        if e["verdict"] != "pass":
            out.append(_check("warning", "edgecheck", "edgechecks", e["edgecheck_key"],
                              f"verdict {e['verdict']} on {e['platform']}: {e['not_passed']}"))
    for s in rows.get("observer_sessions") or []:
        if s["bad_rows"]:
            out.append(_check("warning", "observer", "observer_sessions", s["observer_file"],
                              f"{s['bad_rows']} row(s) did not parse"))
    return out


def run_checks(rows: dict, superseded: dict[str, dict[str, str]] | None = None) -> list[dict]:
    """Every check, sorted by severity, kind and subject; identical inputs give identical output."""
    found = (check_sources(rows) + check_keys(rows, superseded) + check_contexts(rows) + check_script_drift(rows)
             + check_chip(rows) + check_edge(rows))
    uniq = {c["check_id"]: c for c in found}
    return sorted(uniq.values(), key=lambda c: (SEVERITY_ORDER[c["severity"]], c["kind"], c["subject"] or ""))


def summary(checks: list[dict]) -> dict[str, int]:
    n = Counter(c["severity"] for c in checks)
    return {s: n.get(s, 0) for s in SEVERITY_ORDER}
