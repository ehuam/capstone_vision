"""Backend registry: YAML `backend` string -> module with
   preflight(profile), build_steps(spec, profile, metric), toolchain(profile)."""
from pipeline.backends import hailo_dfc, simulate

BACKENDS = {"hailo_dfc": hailo_dfc, "simulate": simulate}
