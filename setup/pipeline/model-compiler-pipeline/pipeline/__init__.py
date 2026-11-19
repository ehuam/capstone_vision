"""model-compiler-pipeline: declarative Hailo DFC sweep runner.

generate (YAML + .env -> jobs.jsonl) -> seed (file queue) -> work (claim, run, bundle).
See docs/RUNBOOK.org and docs/ARCHITECTURE.org.
"""
__version__ = "0.1.0"
