"""
parse_compile_log on single-pass and multi-pass compile logs (excerpts in DFC 3.34's format).
Multi-pass: DFC retries with lower limits after a mapping failure; the final context count is the
built HEF's (kernel lines), which can exceed the last selected partition because mapping may split
a context (RTMW E2 cmax, 2026-12-03: selected 12, 8, 6, 6, 7; built 8).
Run from setup/:  python tests/test_dfc_log.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipekit.hailo.dfc_log import parse_compile_log   # noqa: E402

NET = "rtmw_l_384x288"


def table(ctx: int, pct: float) -> list:
    return [f"[info] {NET}_context_{ctx} utilization:",
            "[info] | Cluster   | Control Utilization | Compute Utilization | Memory Utilization |",
            f"[info] | cluster_0 | {pct}%               | 10.0%               | 50.0%              |",
            f"[info] | Total     | {pct}%               | 10.0%               | 50.0%              |"]


def limits(pct: int) -> str:
    return (f"[info] Resources optimization params: max_control_utilization={pct}%, "
            f"max_compute_utilization={pct}%, max_memory_utilization (weights)=85%")


def kernels(n: int) -> list:
    return [f"[info] Compiling kernels of {NET}_context_{i}..." for i in range(n)]


def main():
    single = "\n".join([
        "[info] Single context flow failed: Recoverable single context error",
        limits(100), "[info] Applying selected partition to 2 contexts...",
        *table(0, 40.0), *table(1, 50.0),
        "[info] Successful Mapping (allocation time: 4m 29s)", *kernels(2),
        "[info] Successful Compilation (compilation time: 15s)"])
    f = parse_compile_log(single)
    assert f["contexts"] == 2 and f["contexts_consistent"] and f["contexts_source"] == "kernels", f
    assert f["partitions_selected"] == [2] and f["allocation_s"] == 269.0
    print("single pass ok: 2 contexts from kernels, consistent with 2 tables")

    multi = "\n".join([
        limits(100), "[info] Applying selected partition to 12 contexts...",
        *table(11, 99.0),                                          # a stale table from the failed pass
        "[info] Mapping Failed (Timeout, allocation time: 15h 57m 57s)",
        limits(90), "[info] Applying selected partition to 7 contexts...",
        *[line for i in range(8) for line in table(i, 40.0 + i)],  # mapping split one context: 8 tables
        "[info] Successful Mapping (allocation time: 1h 33m 30s)", *kernels(8),
        "[info] Successful Compilation (compilation time: 4m 40s)"])
    f = parse_compile_log(multi)
    assert f["contexts"] == 8 and f["contexts_source"] == "kernels", f["contexts"]
    assert f["partitions_selected"] == [12, 7], f["partitions_selected"]
    assert len(f["utilization"]) == 8 and f["contexts_consistent"], len(f["utilization"])
    assert all(t["context"] < 8 for t in f["utilization"]), "stale table from the failed pass kept"
    assert f["resource_limits_pct"]["max_control_utilization"] == 90
    print("multi pass ok: selected [12, 7], built 8; stale pass-1 table dropped; final limits 90 %")

    failed = "\n".join([limits(100), "[info] Applying selected partition to 7 contexts...",
                        "[info] Mapping Failed (Timeout, allocation time: 2h 43m 27s)"])
    f = parse_compile_log(failed)
    assert f["contexts"] == 7 and f["contexts_source"] == "partition" and not f["contexts_consistent"]
    print("failed compile ok: no kernels, falls back to the selected partition")
    print("all passed")


if __name__ == "__main__":
    main()
