"""
cli_output: parsers for what HailoRT's CLI (hailortcli 4.24) and chip_pilot.sh write. Text in, plain dicts out.

One parser for every reader of these files: capstone_tools.chip_read (now), the catalog's chip readers and
later bench. Pure standard library: no HailoRT, no numpy, so it imports on VM 102, the Mac and the edge.

File                    Written by                              Parser
--------------------    ------------------------------------    ---------------------------------------
<step>.csv              hailortcli benchmark / run --csv         read_csv_row, read_csv_rows
parse_hef.txt           hailortcli parse-hef                     parse_hef (parse_contexts: the count only)
idle_power.txt          hailortcli measure-power                 parse_measure_power (parse_idle: average W)
env.txt                 chip_pilot.sh (identity block)           parse_env (parse_identify: the board part)
counters_{start,end}    chip_pilot.sh (/proc/stat, interrupts)   parse_counters
steps.tsv               chip_pilot.sh                            parse_steps
inputs.sha256           chip_pilot.sh (sha256sum)                parse_sha256_lines

Conventions: a value the text does not contain is None (best effort, as in dfc_log); a file that cannot be
what it claims (a CSV without a data row) raises ValueError. Formats come from the 2026-12-07 sweep
(out_20261207T0013Z); a changed CLI version may need new patterns, so every parser keeps what it could not
place in "unparsed" where that is useful.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any, Optional

CLI_OUTPUT_VERSION = "1.0.0"
NON_NUMERIC_CSV = ("net_name", "status_description")       # hailortcli --csv text columns


# --- CSV (benchmark --csv, run --csv) ------------------------------------------------------------------------

def _num(v: Any) -> Optional[float]:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def _typed_row(row: dict) -> dict[str, Any]:
    return {k: (v if k in NON_NUMERIC_CSV else _num(v)) for k, v in row.items()}


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    """hailortcli --csv: a header and one row per network; numeric where possible, empty -> None."""
    with open(path, newline="") as f:
        return [_typed_row(r) for r in csv.DictReader(f)]


def read_csv_row(path: Path) -> dict[str, Any]:
    """The first data row (one network per HEF in this study); ValueError when there is none."""
    rows = read_csv_rows(path)
    if not rows:
        raise ValueError(f"{path}: no data row")
    return rows[0]


# --- parse-hef ------------------------------------------------------------------------------------------------

_HEF_ARCH = re.compile(r"Architecture HEF was compiled for:\s*(\S+)")
_HEF_GROUP = re.compile(r"Network group name:\s*([^,]+),\s*(Single|Multi) Context(?:\s*-\s*Number of contexts:\s*(\d+))?", re.I)
_HEF_NET = re.compile(r"^\s*Network name:\s*(\S+)")
_HEF_STREAM = re.compile(r"^\s*(Input|Output)\s+(\S+)\s+(\S+),\s*(\w+)\(([^)]*)\)")


def parse_contexts(text: str) -> Optional[int]:
    """'Multi Context - Number of contexts: 3' -> 3; 'Single Context' -> 1; otherwise None."""
    if m := re.search(r"Number of contexts:\s*(\d+)", text):
        return int(m.group(1))
    if re.search(r"Single Context", text, re.I):
        return 1
    return None


def parse_hef(text: str) -> dict[str, Any]:
    """
    hailortcli parse-hef: architecture, network groups (name, contexts), networks, and the vstreams of each
    (direction, name, dtype, format, shape as text, e.g. 'NHWC', '640x640x3'). contexts = the first group's.
    """
    arch = m.group(1) if (m := _HEF_ARCH.search(text)) else None
    groups, networks, streams, unparsed = [], [], [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        if m := _HEF_GROUP.search(line):
            groups.append({"name": m.group(1).strip(), "kind": m.group(2).lower(),
                           "contexts": int(m.group(3)) if m.group(3) else (1 if m.group(2).lower() == "single" else None)})
        elif m := _HEF_NET.match(line):
            networks.append(m.group(1))
        elif m := _HEF_STREAM.match(line):
            streams.append({"direction": m.group(1).lower(), "name": m.group(2), "dtype": m.group(3),
                            "format": m.group(4), "shape": m.group(5)})
        elif not (_HEF_ARCH.search(line) or "VStream infos" in line):
            unparsed.append(line.strip())
    return {
        "arch": arch,
        "contexts": groups[0]["contexts"] if groups else parse_contexts(text),
        "groups": groups,
        "networks": networks,
        "inputs": [s for s in streams if s["direction"] == "input"],
        "outputs": [s for s in streams if s["direction"] == "output"],
        "unparsed": unparsed,
    }


# --- measure-power --------------------------------------------------------------------------------------------

_POWER = {
    "duration_s": re.compile(r"over\s+(\d+(?:\.\d+)?)\s+seconds"),
    "samples": re.compile(r"Total samples:\s*(\d+)"),
    "max_w": re.compile(r"Max value \(W\):\s*([0-9.]+)"),
    "min_w": re.compile(r"Min value \(W\):\s*([0-9.]+)"),
    "average_w": re.compile(r"Average value \(W\):\s*([0-9.]+)"),
    "sample_ms": re.compile(r"Average time per sample \(ms\):\s*([0-9.]+)"),
}


def parse_measure_power(text: str) -> dict[str, Any]:
    """hailortcli measure-power: duration, samples, max / min / average W, time per sample; missing -> None."""
    out: dict[str, Any] = {}
    for k, rx in _POWER.items():
        m = rx.search(text)
        out[k] = (int(m.group(1)) if k == "samples" else float(m.group(1))) if m else None
    out["overcurrent_warning"] = "overcurrent protection" in text.lower()
    return out


def parse_idle(text: str) -> Optional[float]:
    """Average power (W) of a measure-power output; None if absent."""
    return parse_measure_power(text)["average_w"]


# --- fw-control identify, env.txt -----------------------------------------------------------------------------

_IDENTIFY = {
    "device": re.compile(r"Executing on device:\s*(\S+)"),
    "control_protocol": re.compile(r"Control Protocol Version:\s*(\S+)"),
    "firmware": re.compile(r"Firmware Version:\s*(\S+)"),
    "firmware_flags": re.compile(r"Firmware Version:\s*\S+\s*\(([^)]*)\)"),
    "logger": re.compile(r"Logger Version:\s*(\S+)"),
    "arch": re.compile(r"Device Architecture:\s*(\S+)"),
    "serial": re.compile(r"Serial Number:\s*(\S+)"),
    "part": re.compile(r"Part Number:\s*(\S+)"),
    "product": re.compile(r"Product Name:\s*(.+?)\s*$", re.M),
}


def parse_identify(text: str) -> dict[str, Optional[str]]:
    """hailortcli fw-control identify: device BDF, versions, architecture, serial, part, product."""
    return {k: (m.group(1).strip() if (m := rx.search(text)) else None) for k, rx in _IDENTIFY.items()}


_SETTING = re.compile(r"(\w+)=(\S+)")
_PCIE = re.compile(r"^pcie\s+(\S+)\s+(.+?)\s+x(\d+)\s*$")
_KERNEL = re.compile(r"^\d+\.\d+\.\d+\S*$")


def parse_env(text: str) -> dict[str, Any]:
    """
    chip_pilot.sh env.txt: the session's identity block. Keyed lines (utc_start, utc_end, host, settings,
    pcie, avx_flags, 'model name'), the bare kernel release and core count, the CLI version line, and the
    identify block (parse_identify). settings values stay text (T=15 -> '15'); the reader decides types.
    """
    out: dict[str, Any] = {"utc_start": None, "utc_end": None, "host": None, "kernel": None, "settings": {},
                           "hailortcli": None, "identify": parse_identify(text), "pcie": [], "cpu_model": None,
                           "cpus": None, "avx_flags": [], "unparsed": []}
    identify_rx = tuple(_IDENTIFY.values())
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        key, _, rest = line.partition(" ")
        if key in ("utc_start", "utc_end", "host"):
            out[key] = rest.strip() or None
        elif key == "settings":
            out["settings"] = dict(_SETTING.findall(rest))
        elif key == "avx_flags":
            out["avx_flags"] = rest.split()
        elif m := _PCIE.match(line):
            out["pcie"].append({"bdf": m.group(1), "speed": m.group(2), "width": int(m.group(3))})
        elif line.startswith("model name"):
            out["cpu_model"] = line.split(":", 1)[1].strip()
        elif m := re.match(r"HailoRT-CLI version\s+(\S+)", line):
            out["hailortcli"] = m.group(1)
        elif line.isdigit() and out["cpus"] is None:
            out["cpus"] = int(line)
        elif _KERNEL.match(line) and out["kernel"] is None:
            out["kernel"] = line
        elif line == "Identifying board" or any(rx.search(line) for rx in identify_rx):
            continue
        else:
            out["unparsed"].append(line)
    return out


# --- counters, steps, sha256 lines ----------------------------------------------------------------------------

PROC_STAT_CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal", "guest", "guest_nice")


def parse_counters(text: str) -> dict[str, Any]:
    """
    chip_pilot.sh counters_*.txt: 'utc <time>', the /proc/stat 'cpu' line (jiffies by field), and the hailo
    line of /proc/interrupts as text, or None ('hailo: no line', as in a VM where the device sits behind vfio).
    """
    utc = cpu = hailo = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("utc "):
            utc = s[4:].strip()
        elif s.startswith("cpu "):
            vals = [int(v) for v in s.split()[1:]]
            cpu = dict(zip(PROC_STAT_CPU_FIELDS, vals))
        elif s and s != "hailo: no line" and "hailo" in s.lower():
            hailo = s
    return {"utc": utc, "cpu": cpu, "hailo_interrupts": hailo}


def parse_steps(text: str) -> list[dict[str, Any]]:
    """chip_pilot.sh steps.tsv: step, utc_start, utc_end, rc (int; None if not a number)."""
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    for r in rows:
        try:
            r["rc"] = int(r.get("rc", ""))
        except (TypeError, ValueError):
            r["rc"] = None
    return rows


def parse_sha256_lines(text: str) -> list[dict[str, str]]:
    """sha256sum output ('<hex>  <path>', binary marker '*' allowed): [{sha256, path}] in file order."""
    out = []
    for line in text.splitlines():
        if m := re.match(r"^([0-9a-f]{64})\s+\*?(.+?)\s*$", line.strip()):
            out.append({"sha256": m.group(1), "path": m.group(2)})
    return out
