"""
Everything that knows how to launch the Hailo DFC from its own venv (HostSettings.dfc_bin).
"""
import os

from pipekit.models.stage import StageContext

_HIDDEN = ("", "-1")


def dfc_env(ctx: StageContext) -> dict[str, str]:
    """
    Environment for one DFC subprocess, decided per contract, not per machine.
    - always runs as if the DFC venv were activated (its bin/ first on PATH, VIRTUAL_ENV set),
+      so DFC never sees the env pipekit itself runs from (its first-run check reads PATH)
    - contract needs no GPU -> hide every GPU (also keeps CPU results host-independent)
    - contract needs a GPU  -> keep what the machine or scheduler set
                               (AWS: all GPUs; Slurm: the allocation)
    Fails loudly if a GPU contract lands on a host where the GPU is hidden, instead of
    letting DFC quietly fall back to CPU and lower the optimization level.
    """
    env = dict(os.environ)
    dfc_bin = ctx.settings.dfc_bin
    env["VIRTUAL_ENV"] = str(dfc_bin.parent)
    env["PATH"] = f"{dfc_bin}{os.pathsep}{env.get('PATH', '')}"
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"           # CUDA indices == nvidia-smi indices
    if ctx.contract.requires.gpus == 0:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    elif env.get("CUDA_VISIBLE_DEVICES", "").strip() in _HIDDEN and "CUDA_VISIBLE_DEVICES" in env:
        raise RuntimeError(
            f"contract needs {ctx.contract.requires.gpus} GPU(s) but CUDA_VISIBLE_DEVICES="
            f"{env['CUDA_VISIBLE_DEVICES']!r} hides all GPUs on this host"
        )
    return env