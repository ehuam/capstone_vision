"""
Edge identity and telemetry discovery (D10, D11), shared by edgecheck and bench.

    collect(...)        what this host is: OS, kernel, Python, venv, CPU, memory, disk, PCIe, DMI,
                        virtualization, Hailo CLI / driver / firmware / module, package versions
    sensors(...)        which counters and sensors exist here (RAPL, thermal zones, hwmon, cpufreq,
                        throttle counters, chrony); a missing sensor is recorded, never an error
    counters(...)       the T1 counters, read at window boundaries only: /proc/stat cpu line,
                        this process's utime / stime, Hailo interrupt lines (summed by name)
    counter_delta(a, b) end - start, with interrupt restarts (a drop) counted from zero
    check_spec(spec, f) a target's edge.hard / edge.soft against collected facts

stdlib only; every reader takes its root paths as arguments so tests use fixture trees. hailortcli and
systemd-detect-virt run as subprocesses with a timeout; a missing tool gives None, not an exception.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROC, SYS, ETC = Path("/proc"), Path("/sys"), Path("/etc")
HAILO_VENDOR = "0x1e60"
PACKAGES = ("hailort", "numpy", "onnxruntime", "opencv-python-headless", "pyyaml", "protobuf")
CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")


def utc_ms() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _read(p: Path) -> Optional[str]:
    try:
        return p.read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None


def _run(cmd: List[str], timeout: float = 20.0) -> Optional[str]:
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return (r.stdout + r.stderr).strip()


# ---------- identity ----------
def os_release(etc: Path = ETC) -> Dict[str, Optional[str]]:
    out: Dict[str, str] = {}
    for line in (_read(etc / "os-release") or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return {"id": out.get("ID"), "version_id": out.get("VERSION_ID"), "pretty": out.get("PRETTY_NAME")}


def cpu(proc: Path = PROC) -> Dict[str, Any]:
    text = _read(proc / "cpuinfo") or ""
    model = next((l.split(":", 1)[1].strip() for l in text.splitlines() if l.startswith("model name")), None)
    flags = next((l.split(":", 1)[1].split() for l in text.splitlines() if l.startswith("flags")), [])
    cores = sum(1 for l in text.splitlines() if l.startswith("processor"))
    return {
        "model": model,
        "cores": cores,
        "avx": sorted(f for f in flags if f.startswith("avx")),
        "sse4_2": "sse4_2" in flags,
        "flags_sha256": hashlib.sha256(" ".join(sorted(flags)).encode()).hexdigest()[:16],
    }


def memory_gb(proc: Path = PROC) -> Optional[float]:
    m = re.search(r"MemTotal:\s+(\d+) kB", _read(proc / "meminfo") or "")
    return round(int(m.group(1)) / 2**20, 2) if m else None


def disk(path: Path) -> Dict[str, Any]:
    try:
        free = round(shutil.disk_usage(path).free / 2**30, 1)
    except OSError:
        free = None
    return {"path": str(path), "free_gb": free}


def pcie(pci: Path = SYS / "bus" / "pci" / "devices", vendor: str = HAILO_VENDOR) -> List[Dict[str, Any]]:
    """the vendor's PCI functions with their current link (sysfs, no root)"""
    out = []
    for d in sorted(pci.glob("*")):
        if _read(d / "vendor") != vendor:
            continue
        out.append({"bdf": d.name, "vendor": vendor, "device": _read(d / "device"),
                    "link_speed": _read(d / "current_link_speed"), "link_width": _read(d / "current_link_width"),
                    "max_link_speed": _read(d / "max_link_speed"), "max_link_width": _read(d / "max_link_width")})
    return out


def dmi(dmi_dir: Path = SYS / "class" / "dmi" / "id") -> Dict[str, Optional[str]]:
    """readable fields only (serials need root and are not wanted)"""
    return {k: _read(dmi_dir / k) for k in ("sys_vendor", "product_name", "board_vendor", "board_name", "bios_version")}


def virtualization() -> Optional[str]:
    out = _run(["systemd-detect-virt"])
    return out.splitlines()[0].strip() if out else None


def parse_identify(text: str) -> Dict[str, str]:
    """hailortcli fw-control identify: 'Key Name: value' lines -> {key_name: value}"""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([A-Za-z][A-Za-z ]+?):\s*(.+?)\s*$", line)
        if m:
            out[m.group(1).strip().lower().replace(" ", "_")] = m.group(2)
    return out


def parse_version(text: Optional[str]) -> Optional[str]:
    m = re.search(r"(\d+\.\d+\.\d+)", text or "")
    return m.group(1) if m else None


def hailo(sys_root: Path = SYS) -> Dict[str, Any]:
    ident_raw = _run(["hailortcli", "fw-control", "identify"])
    ident = parse_identify(ident_raw or "")
    fw = ident.get("firmware_version")
    return {
        "cli_version": parse_version(_run(["hailortcli", "--version"])),
        "driver_version": _read(sys_root / "module" / "hailo_pci" / "version"),
        "firmware_version": fw.split()[0] if fw else None,
        "serial_number": ident.get("serial_number"),
        "part_number": ident.get("part_number"),
        "product_name": ident.get("product_name"),
        "identify": ident,
        "identify_raw": ident_raw,
    }


def packages(names=PACKAGES) -> Dict[str, Optional[str]]:
    from importlib import metadata
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def environment_id(prefix: str = sys.prefix) -> Optional[str]:
    """edge-<id> venv -> <id>; anything else -> None"""
    name = Path(prefix).name
    return name[len("edge-"):] if name.startswith("edge-") else None


def collect(scratch: Path, proc: Path = PROC, sys_root: Path = SYS, etc: Path = ETC,
            with_hailo: bool = True) -> Dict[str, Any]:
    return {
        "utc": utc_ms(),
        "hostname": socket.gethostname(),
        "os": os_release(etc),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "sys_prefix": sys.prefix,
        "environment_id": environment_id(),
        "virtualization": virtualization(),
        "dmi": dmi(sys_root / "class" / "dmi" / "id"),
        "cpu": cpu(proc),
        "memory_gb": memory_gb(proc),
        "disk": disk(scratch),
        "pcie": pcie(sys_root / "bus" / "pci" / "devices"),
        "hailo": hailo(sys_root) if with_hailo else {},
        "packages": packages(),
    }


# ---------- telemetry discovery ----------
def sensors(sys_root: Path = SYS) -> Dict[str, Any]:
    pc = sys_root / "class" / "powercap"
    rapl = []
    for d in sorted(pc.glob("intel-rapl*")):
        rapl.append({"zone": d.name, "name": _read(d / "name"),
                     "energy_readable": os.access(d / "energy_uj", os.R_OK)})
    thermal = [{"zone": d.name, "type": _read(d / "type")}
               for d in sorted((sys_root / "class" / "thermal").glob("thermal_zone*"))]
    hwmon = [{"hwmon": d.name, "name": _read(d / "name")} for d in sorted((sys_root / "class" / "hwmon").glob("hwmon*"))]
    cpu0 = sys_root / "devices" / "system" / "cpu" / "cpu0"
    chrony = _run(["chronyc", "tracking"], timeout=5)
    return {
        "rapl": rapl,
        "thermal_zones": thermal,
        "hwmon": hwmon,
        "cpufreq": (cpu0 / "cpufreq" / "scaling_cur_freq").exists(),
        "throttle_counters": (cpu0 / "thermal_throttle").is_dir(),
        "chrony": chrony.splitlines() if chrony else None,
    }


# ---------- T1 counters ----------
def hailo_interrupts(text: str) -> Dict[str, int]:
    """/proc/interrupts lines naming hailo -> {device name: count summed over CPUs}"""
    out: Dict[str, int] = {}
    for line in text.splitlines():
        if "hailo" not in line.lower():
            continue
        parts = line.split()
        counts = []
        for tok in parts[1:]:
            if tok.isdigit():
                counts.append(int(tok))
            else:
                break
        out[parts[-1]] = out.get(parts[-1], 0) + sum(counts)
    return out


def counters(proc: Path = PROC) -> Dict[str, Any]:
    stat = _read(proc / "stat") or ""
    cpu_line = next((l.split()[1:] for l in stat.splitlines() if l.startswith("cpu ")), [])
    self_stat = _read(proc / "self" / "stat") or ""
    rest = self_stat.rsplit(")", 1)[-1].split()
    return {
        "utc": utc_ms(),
        "cpu": {k: int(v) for k, v in zip(CPU_FIELDS, cpu_line)},
        "self_utime": int(rest[11]) if len(rest) > 12 else None,      # fields 14, 15 of /proc/self/stat
        "self_stime": int(rest[12]) if len(rest) > 12 else None,
        "hailo_irq": hailo_interrupts(_read(proc / "interrupts") or ""),
    }


def counter_delta(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """end - start in jiffies (USER_HZ); an interrupt line that dropped restarted with the device: count from 0"""
    cpu = {k: b["cpu"].get(k, 0) - a["cpu"].get(k, 0) for k in CPU_FIELDS if k in b["cpu"]}
    irq = {}
    for name, end in b["hailo_irq"].items():
        start = a["hailo_irq"].get(name, 0)
        irq[name] = end - start if end >= start else end
    busy = sum(cpu.get(k, 0) for k in ("user", "nice", "system", "irq", "softirq"))
    return {
        "cpu": cpu,
        "busy": busy,
        "steal": cpu.get("steal", 0),
        "total": sum(cpu.values()),
        "self_cpu": (None if a["self_utime"] is None or b["self_utime"] is None else
                     (b["self_utime"] - a["self_utime"]) + (b["self_stime"] - a["self_stime"])),
        "hailo_irq": irq,
    }


# ---------- target spec ----------
def _fact(key: str, f: Dict[str, Any]) -> Any:
    h = f.get("hailo") or {}
    dev = next(iter(f.get("pcie") or []), None)
    if key == "os_release":
        return (f.get("os") or {}).get("version_id")
    if key == "python":
        return ".".join((f.get("python") or "").split(".")[:2]) or None
    if key == "hailort":
        return h.get("cli_version")
    if key == "firmware":
        return h.get("firmware_version")
    if key == "driver":
        return h.get("driver_version")
    if key == "device":
        return None if dev is None else {"vendor": dev["vendor"], "device": dev["device"]}
    if key == "pcie":
        return None if dev is None else f"{dev['link_speed']} x{dev['link_width']}"
    if key == "module_serial":
        return h.get("serial_number")
    if key == "virtualized":
        v = f.get("virtualization")
        return None if v is None else v != "none"
    if key == "avx":
        return bool((f.get("cpu") or {}).get("avx"))
    raise KeyError(key)


def _same(expected: Any, got: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(got, dict) and all(str(v) == str(got.get(k)) for k, v in expected.items())
    if isinstance(expected, bool):
        return got is expected
    return got is not None and str(expected) == str(got)


def check_spec(spec: Dict[str, Any], facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """edge.hard (fail) and edge.soft (warn) entries against the facts; an unknown key is a warning"""
    out = []
    for level, verdict in (("hard", "fail"), ("soft", "warn")):
        for key, expected in (spec.get(level) or {}).items():
            try:
                got = _fact(key, facts)
            except KeyError:
                out.append({"key": key, "level": level, "expected": expected, "got": None,
                            "ok": False, "result": "warn", "note": "unknown check key"})
                continue
            ok = _same(expected, got)
            out.append({"key": key, "level": level, "expected": expected, "got": got,
                        "ok": ok, "result": "pass" if ok else verdict})
    return out
