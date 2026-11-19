from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass
class StepResult:
    status: str                                   # ok | degraded | failed
    facts: dict = field(default_factory=dict)
    outputs: list[Path] = field(default_factory=list)


Step = Callable[[Path], StepResult]               # every bound step takes only job_dir


def run_cmd(cmd: list[str], job_dir: Path, log_name: str, *,
            bin_dir: Optional[Path] = None, extra_env: Optional[dict] = None) -> tuple[int, float, Path]:
    """Run a tool inside job_dir, log to job_dir/<log_name>, return (rc, seconds, log)."""
    env = os.environ.copy()
    if bin_dir:
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env["VIRTUAL_ENV"] = str(bin_dir.parent)
    env.update(extra_env or {})
    log = job_dir / log_name
    t0 = time.monotonic()
    with log.open("w") as fh:
        fh.write("$ " + " ".join(cmd) + "\n"); fh.flush()
        rc = subprocess.run(cmd, cwd=job_dir, env=env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    return rc, round(time.monotonic() - t0, 2), log
