"""
outputs.json:
The ARTIFACT_ROOT-relative directories one contract attempt produced.
Written by a workflow's record stage after its marker; read by bundle export and ingest.
"""
import json, os
from pathlib import Path

from pipekit.models.stage import StageContext

OUTPUTS_FILE = "outputs.json"
OUTPUTS_SCHEMA = 1

def write_outputs(ctx: StageContext, *dirs: Path) -> None:
    root = ctx.settings.artifact_root.resolve()
    rel = []
    for d in dirs:
        p = d.resolve()
        if not p.is_relative_to(root):
            raise ValueError(f"output {d} is outside ARTIFACT_ROOT {root}")
        rel.append(str(p.relative_to(root)))
    tmp = ctx.work_dir / (OUTPUTS_FILE + ".tmp")
    tmp.write_text(json.dumps({
                    "schema": OUTPUTS_SCHEMA,
                    "contract_key": ctx.contract.key,
                    "outputs": rel,
                    }
                    , indent=2)
    )
    os.replace(tmp, ctx.work_dir /OUTPUTS_FILE )
    
    
def read_outputs(work_dir: Path) -> list[str]:
    path = work_dir / OUTPUTS_FILE
    return json.loads(path.read_text())["outputs"] if path.exists() else []