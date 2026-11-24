import shlex
import subprocess
from pathlib import Path
from typing import Optional


def run_logged(
        cmd: tuple[str, ...] | list[str],
        cwd: Path,
        log: Path,
        stdin: str = "",
        env: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
) -> tuple[int, str]:
    """
    stdout+stderr interleaved into `log` as it runs; first line is the copy-pasteable command.
    On timeout the child is killed and rc = -9.
    """
    cmd_list = list(cmd)
    with log.open("w") as f:
        f.write("$ " + shlex.join(cmd_list) + "\n")
        f.flush()
        try:
            rc = subprocess.run(cmd_list, cwd=cwd, input=stdin, stdout=f, stderr=subprocess.STDOUT,
                                text=True, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
            f.write(f"\n[pipekit] killed after {timeout}s\n")
    return rc, log.read_text(errors="replace")