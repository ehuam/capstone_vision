"""YAML matrix -> host-independent job specs -> jobs.jsonl (+ pruned.jsonl)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import yaml

from pipeline.profile import HostProfile

SCHEMA_VERSION = 1


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def pipeline_git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def expand(yaml_path: Path) -> tuple[dict, list[dict]]:
    """Returns (experiment record, list of specs). Specs hold NO host paths,
    so the same combination gets the same job_key on AWS, HPC and VM 102."""
    text = yaml_path.read_text()
    raw = yaml.safe_load(text)
    exp = raw["experiment"]
    matrix = raw.get("matrix", {})
    axes = {k: list(v) for k, v in matrix.items()}          # opt_level, compression_ratio, ...
    names = sorted(axes)

    experiment = {
        "schema_version": SCHEMA_VERSION,
        "name": exp["name"],
        "config_yaml": text,
        "config_sha256": sha256_text(text),
        "pipeline_git_sha": pipeline_git_sha(),
    }

    specs = []
    for m in raw["models"]:
        for combo in product(*(axes[n] for n in names)):
            point = dict(zip(names, combo))
            spec = {
                "experiment": exp["name"],
                "backend": m.get("backend", exp["default_backend"]),
                "hw_arch": exp.get("hw_arch", "hailo8"),
                "model_name": m["name"],
                "source_url": m["source_url"],
                "expected_sha256": m["expected_sha256"],
                "git_ref": m.get("git_ref"),
                "input_shape": m.get("input_shape"),
                "calib_rel_path": m["calib_rel_path"],     # resolved per host at run time
                "start_nodes": list(m.get("start_nodes", [])),
                "cut_nodes": list(m.get("cut_nodes", [])),
                "net_input_shapes": m.get("net_input_shapes"),    # only for dynamic-shape ONNX
                "calibset_size": m.get("calibset_size"),          # None -> DFC default (64)
                "analyze_noise": m.get("analyze_noise"),          # None -> step skipped
                "opt_level": int(point.get("opt_level", 2)),          # DFC default is 2
                "compression_level": int(point.get("compression_level", 0)),  # DFC default is 1!
                "compression_ratio": float(point.get("compression_ratio", 0.0)),
            }
            spec["job_key"] = sha256_text(canonical(spec))[:16]
            spec["job_id"] = (f'{spec["model_name"]}_L{spec["opt_level"]}_K{spec["compression_level"]}'
                              f'_C{round(spec["compression_ratio"] * 100):02d}')
            specs.append(spec)
    return experiment, specs


def generate(yaml_path: Path, profile: HostProfile, out_dir: Path) -> dict:
    """Write experiment.json, jobs.jsonl (allowed on this host) and pruned.jsonl."""
    experiment, specs = expand(yaml_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    experiment["generated_at"] = datetime.now(timezone.utc).isoformat()
    experiment["generated_site"] = profile.site
    (out_dir / "experiment.json").write_text(json.dumps(experiment, indent=2))

    kept, pruned = 0, 0
    with (out_dir / "jobs.jsonl").open("w") as jf, (out_dir / "pruned.jsonl").open("w") as pf:
        for spec in specs:
            reason = profile.permits(spec)
            if reason is None:
                jf.write(canonical(spec) + "\n"); kept += 1
            else:
                pf.write(canonical({**spec, "pruned_reason": reason, "site": profile.site}) + "\n")
                pruned += 1
    return {"experiment": experiment["name"], "total": len(specs), "kept": kept, "pruned": pruned}
