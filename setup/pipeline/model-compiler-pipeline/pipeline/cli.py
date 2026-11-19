from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from pipeline.engine import work
from pipeline.layout import RunLayout
from pipeline.matrix import generate
from pipeline.profile import load_profile
from pipeline.queue_files import FileQueue


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pipeline")
    ap.add_argument("--env", type=Path, default=Path(".env"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="YAML + .env -> jobs.jsonl / pruned.jsonl")
    g.add_argument("--config", type=Path, required=True)
    g.add_argument("--out", type=Path, help="default: $ARTIFACT_ROOT/experiments/<name>/plan")

    s = sub.add_parser("seed", help="jobs.jsonl -> file queue (idempotent)")
    s.add_argument("--plan", type=Path, required=True, help="dir with experiment.json + jobs.jsonl")

    w = sub.add_parser("work", help="claim and run jobs until the queue is empty")
    w.add_argument("--experiment", required=True)
    w.add_argument("--max-jobs", type=int)

    st = sub.add_parser("status");  st.add_argument("--experiment", required=True)

    r = sub.add_parser("requeue", help="send finished jobs back to pending")
    r.add_argument("--experiment", required=True)
    r.add_argument("--job-key", action="append", default=[])
    r.add_argument("--state", choices=["failed", "abandoned", "degraded", "done"])

    a = ap.parse_args(argv)
    profile = load_profile(a.env)

    if a.cmd == "generate":
        import yaml
        name = yaml.safe_load(a.config.read_text())["experiment"]["name"]
        out = a.out or RunLayout(profile.artifact_root, name).exp_dir / "plan"
        summary = generate(a.config, profile, out)
        print(json.dumps({**summary, "plan_dir": str(out)}, indent=2))
        return

    if a.cmd == "seed":
        exp = json.loads((a.plan / "experiment.json").read_text())
        layout = RunLayout(profile.artifact_root, exp["name"])
        layout.exp_dir.mkdir(parents=True, exist_ok=True)
        target = layout.exp_dir / "experiment.json"
        if target.exists() and json.loads(target.read_text())["config_sha256"] != exp["config_sha256"]:
            raise SystemExit("experiment.json differs from the seeded one: use a new experiment name")
        if a.plan.resolve() != layout.exp_dir.joinpath("plan").resolve():
            shutil.copytree(a.plan, layout.exp_dir / "plan", dirs_exist_ok=True)
        shutil.copy2(a.plan / "experiment.json", target)
        q = FileQueue(layout.queue_dir, profile.lease_seconds)
        added, skipped = q.seed(a.plan / "jobs.jsonl")
        print(f"[SEED] added={added} already_present={skipped} -> {layout.queue_dir}")
        return

    layout = RunLayout(profile.artifact_root, a.experiment)
    q = FileQueue(layout.queue_dir, profile.lease_seconds)

    if a.cmd == "work":
        try:
            print(json.dumps(work(q, layout, profile, a.max_jobs), indent=2))
        except KeyboardInterrupt:
            print(f"[INTERRUPTED] current attempt saved as failed; its job stays in "
                  f"queue/claimed/ until LEASE_SECONDS ({profile.lease_seconds}s) pass")
            raise SystemExit(130)
    elif a.cmd == "status":
        print(json.dumps(q.status(), indent=2))
    elif a.cmd == "requeue":
        keys = list(a.job_key)
        if a.state:
            keys += [p.stem for p in (layout.queue_dir / a.state).glob("*.json")]
        n = sum(q.requeue(k) for k in keys)
        print(f"[REQUEUE] {n} job(s) -> pending")


if __name__ == "__main__":
    main()
