"""
Everything that knows how to launch the Hailo DFC from its own venv (HostSettings.dfc_bin).
"""
import os, subprocess
from pathlib import Path
from typing import Optional

from pipekit.models.stage import StageContext

_HIDDEN = ("", "-1")

def dfc_version(dfc_bin: Path) -> str:
    """
    Hailo DFC version from its own venv. Raises: the version is part of record keys.
    """
    python_stmts = ("import importlib.metadata as m;"
                    "print(m.version('hailo-dataflow-compiler'))"
                    )
    cmd = [str(dfc_bin / "python"), "-c", python_stmts]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"cannot query DFC version via {cmd[0]}: {e}") from e
    ver = out.stdout.strip()
    if out.returncode != 0 or not ver:
        raise RuntimeError(f"cannot query DFC version (rc={out.returncode}): {out.stderr.strip()}")
    return ver

def dfc_env(ctx: StageContext, tmpdir: Optional[Path] = None) -> dict[str, str]:
    """
    Environment for one DFC subprocess, decided per contract, not per machine.
    - always runs as if the DFC venv were activated (its bin/ first on PATH, VIRTUAL_ENV set),
      so DFC never sees the env pipekit itself runs from (its first-run check reads PATH)
    - contract needs no GPU -> hide every GPU (also keeps CPU results host-independent)
    - contract needs a GPU  -> keep what the machine or scheduler set
                               (AWS: all GPUs; Slurm: the allocation)
    Fails loudly if a GPU contract lands on a host where the GPU is hidden, instead of
    letting DFC quietly fall back to CPU and lower the optimization level.
    - tmpdir: TMPDIR for the child, so DFC scratch stays inside the attempt ( caller deletes it)
    """
    env = dict(os.environ)
    dfc_bin = ctx.settings.dfc_bin
    env["VIRTUAL_ENV"] = str(dfc_bin.parent)
    env["PATH"] = f"{dfc_bin}{os.pathsep}{env.get('PATH', '')}"
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"           # CUDA indices == nvidia-smi indices
    if tmpdir is not None:
        env["TMPDIR"] = str(tmpdir)
    if ctx.contract.requires.gpus == 0:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    elif env.get("CUDA_VISIBLE_DEVICES", "").strip() in _HIDDEN and "CUDA_VISIBLE_DEVICES" in env:
        raise RuntimeError(
            f"contract needs {ctx.contract.requires.gpus} GPU(s) but CUDA_VISIBLE_DEVICES="
            f"{env['CUDA_VISIBLE_DEVICES']!r} hides all GPUs on this host"
        )
    return env