"""
HostProfile - what this process can can actually use at runtime.
Declared host size is never trusted: cgroups, Slurm and CUDA_VISIBLE_DEVICES can all shrink.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional
from pipekit.models.host import GPU, HostProfile

_CG = Path('/sys/fs/cgroup')
_PCI = Path('/sys/bus/pci/devices')
_DEV = Path('/dev')
HAILO_VENDOR = "0x1e60"
HAILO_DEVICES = {"0x2864": "hailo8"}          # PCI device id -> tag (Hailo-8: 1e60:2864, VM 103 2026-12-05)

    
def _cgroup_values(name:str) -> list[str]:
    """
    cgroup v2: read 'name' from our cgroup and every ancestor (limits live on the job cgroup).
    """
    try:
        rel = next(l[3:] for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0::"))
    except (OSError, StopIteration):
        return []
    out, p = [], _CG / rel.lstrip("/")
    while True:
        try:
            out.append((p / name).read_text().strip())
        except OSError:
            pass
        if p == _CG or p == p.parent:
            return out
        p = p.parent


def _cpus() -> int:
    n = len(os.sched_getaffinity(0))
    for v in _cgroup_values("cpu.max"):
        quota, period = v.split()
        if quota != "max":
            n = min(n, max(1, int(quota) // int(period)))
    if s := os.environ.get("SLURM_CPUS_PER_TASK"):
        n = min(n, int(s))
    return n


def _mem_gb() -> Optional[float]:
    limits = [int(v) for v in _cgroup_values("memory.max") if v != "max"]
    m = re.search(r"MemTotal:\s+(\d+) kB", Path("/proc/meminfo").read_text())
    if m:
        limits.append(int(m.group(1)) * 1024)
    if v := os.environ.get("SLURM_MEM_PER_NODE"):                       # MB
        limits.append(int(v) << 20)
    if (v := os.environ.get("SLURM_MEM_PER_CPU")) and (c := os.environ.get("SLURM_CPUS_PER_TASK")):
        limits.append(int(v) * int(c) << 20)
    return min(limits) / 2**30 if limits else None


def _gpus() -> tuple[GPU, ...]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() in ("", "-1"):                   # explicitly hidden (VM 102 DFC env)
        return ()
    if not shutil.which("nvidia-smi"):
        return ()
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    gpus = []
    for line in out.strip().splitlines():
        i, name, cc, mem, drv = (x.strip() for x in line.split(","))
        gpus.append(GPU(int(i), name, cc, float(mem) / 1024, drv))
    return tuple(gpus)   # under Slurm, device cgroups already limit what nvidia-smi sees


def _slurm_duration(s: str) -> Optional[int]:
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", s)           # [D-][HH:]MM:SS
    if not m:
        return None                                                     # UNLIMITED / INVALID
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + se


def _deadline() -> Optional[float]:
    if v := os.environ.get("PIPEKIT_DEADLINE"):                         # manual: epoch seconds
        return float(v)
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not shutil.which("squeue"):
        return None
    try:
        left = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"],
                              capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    s = _slurm_duration(left)
    return None if s is None else time.time() + s

def _disK_free_gb(path: Optional[Path]) -> Optional[float]:
    if path is None:
        return None
    try:
        return shutil.disk_usage(path).free / 2**30
    except OSError:
        return None
    

def _accelerator_tags(pci: Path = _PCI, dev: Path = _DEV) -> frozenset[str]:
    """
    Tags for accelerators this process can open: a Hailo PCI device (vendor 0x1e60, the same test as
    chip_pilot.sh) whose driver has made a /dev/hailo* node. Hailo-8 -> "hailo8"; an unknown Hailo device id
    -> "hailo". Module identity (serial, firmware) is edgecheck's job, not the scheduler's.
    """
    if not any(dev.glob("hailo*")):
        return frozenset()
    found = set()
    for d in sorted(pci.glob("*")):
        try:
            if (d / "vendor").read_text().strip() == HAILO_VENDOR:
                found.add(HAILO_DEVICES.get((d / "device").read_text().strip(), "hailo"))
        except OSError:
            continue
    return frozenset(found)


def probe(tags: Iterable[str] = (), disk_path: Optional[Path] = None) -> HostProfile:
    """declared tags (from the target or --tag) plus the accelerators detected here"""
    return HostProfile(
        hostname=socket.gethostname(),
        platform=f"{sys.platform}-{platform.machine()}",
        cpus=_cpus(),
        mem_gb=_mem_gb(),
        gpus=_gpus(),
        deadline=_deadline(),
        scheduler="slurm" if "SLURM_JOB_ID" in os.environ else "none",
        tags=frozenset(tags) | _accelerator_tags(),
        disk_free_gb=_disK_free_gb(disk_path),
    )
    