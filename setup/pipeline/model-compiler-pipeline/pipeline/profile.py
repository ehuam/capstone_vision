"""Host profile: .env decides paths and which permutations this host may run."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def read_dotenv(path: Path) -> dict[str, str]:
    """Stdlib .env reader (KEY=VALUE, # comments, optional quotes, ${VAR} expansion)."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #", 1)[0].strip().strip('"').strip("'")
        out[k.strip()] = os.path.expandvars(v)
    return out


def _csv(v: Optional[str]) -> Optional[frozenset[str]]:
    """'0,1,2' -> {'0','1','2'}; '*' or empty -> None (no restriction)."""
    if v is None or v.strip() in ("", "*"):
        return None
    return frozenset(x.strip() for x in v.split(",") if x.strip())


@dataclass(frozen=True)
class HostProfile:
    site: str                      # lab | aws | hpc
    artifact_root: Path
    model_cache: Path              # pinned ONNX files live here (no network needed)
    allow_download: bool
    dfc_bin: Path                  # ~/envs/hailo-dfc/bin
    dfc_cuda_visible: str          # forced into every DFC subprocess
    allowed_backends: Optional[frozenset[str]]
    allowed_models: Optional[frozenset[str]]
    allowed_opt_levels: Optional[frozenset[str]]
    allowed_compression: Optional[frozenset[str]]
    allowed_compression_levels: Optional[frozenset[str]]
    expected_dfc_version: Optional[str]
    worker_timeout_s: Optional[int]
    lease_seconds: int

    def permits(self, spec: dict) -> Optional[str]:
        """None if allowed, else the reason it was pruned."""
        checks = [
            ("backend", self.allowed_backends, spec["backend"]),
            ("model", self.allowed_models, spec["model_name"]),
            ("opt_level", self.allowed_opt_levels, str(spec["opt_level"])),
            ("compression_ratio", self.allowed_compression, f'{spec["compression_ratio"]:g}'),
            ("compression_level", self.allowed_compression_levels, str(spec["compression_level"])),
        ]
        for name, allowed, value in checks:
            if allowed is not None and value not in allowed:
                return f"{name}={value} not in ALLOWED set {sorted(allowed)}"
        return None


def load_profile(dotenv_path: Path = Path(".env")) -> HostProfile:
    file_vars = read_dotenv(dotenv_path)
    g = lambda k, d=None: os.environ.get(k, file_vars.get(k, d))   # shell env wins
    root = Path(g("ARTIFACT_ROOT", "/data")).expanduser()
    return HostProfile(
        site=g("SITE", "lab"),
        artifact_root=root,
        model_cache=Path(g("MODEL_CACHE", str(root / "models"))).expanduser(),
        allow_download=g("ALLOW_DOWNLOAD", "0") == "1",
        dfc_bin=Path(g("DFC_BIN", "~/envs/hailo-dfc/bin")).expanduser(),
        dfc_cuda_visible=g("DFC_CUDA_VISIBLE_DEVICES", "-1"),
        allowed_backends=_csv(g("ALLOWED_BACKENDS")),
        allowed_models=_csv(g("ALLOWED_MODELS")),
        allowed_opt_levels=_csv(g("ALLOWED_OPT_LEVELS")),
        allowed_compression=_csv(g("ALLOWED_COMPRESSION")),
        allowed_compression_levels=_csv(g("ALLOWED_COMPRESSION_LEVELS")),
        expected_dfc_version=g("EXPECTED_DFC_VERSION") or None,
        worker_timeout_s=int(g("WORKER_TIMEOUT_S")) if g("WORKER_TIMEOUT_S") else None,
        lease_seconds=int(g("LEASE_SECONDS", "1800")),
    )
