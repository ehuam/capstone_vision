"""Every path the pipeline writes is derived here; nothing escapes the run root."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunLayout:
    root: Path              # ARTIFACT_ROOT
    experiment: str

    @property
    def exp_dir(self) -> Path:      return self.root / "experiments" / self.experiment
    @property
    def queue_dir(self) -> Path:    return self.exp_dir / "queue"
    @property
    def staging_dir(self) -> Path:  return self.exp_dir / ".staging"
    @property
    def bundles_dir(self) -> Path:  return self.exp_dir / "bundles"

    def _inside(self, base: Path, *parts: str) -> Path:
        p = base.joinpath(*parts).resolve()
        if not p.is_relative_to(base.resolve()):
            raise ValueError(f"path escapes {base}: {p}")
        return p

    def attempt_staging(self, job_key: str, attempt_id: str) -> Path:
        return self._inside(self.staging_dir, job_key, attempt_id)

    def attempt_bundle(self, job_key: str, attempt_id: str) -> Path:
        return self._inside(self.bundles_dir, job_key, attempt_id)

    def promote(self, job_key: str, attempt_id: str) -> Path:
        src = self.attempt_staging(job_key, attempt_id)
        dst = self.attempt_bundle(job_key, attempt_id)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(src, dst)                 # atomic on the same filesystem / ZFS dataset
        except OSError:
            shutil.move(str(src), str(dst))     # cross-device fallback (not atomic)
        try:
            src.parent.rmdir()                  # drop the empty .staging/<job_key>/
        except OSError:
            pass                                # another attempt still staging
        return dst
