"""
Schema 3 optimize record key: worker sha256, worker schema and TensorFlow version are in the key,
and a record without them is refused. Stand-in objects, no DFC.
Run from the repo root:  python tests/test_record_keys.py
"""
import sys

from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipekit.models.contract import Contract, HostInfo                       # noqa: E402
from pipekit.models.settings import HostSettings                             # noqa: E402
from pipekit.models.stage import StageContext                                # noqa: E402
from pipekit.models.files import FileFact                                    # noqa: E402
from pipekit.models.optimize import OPTIMIZE_RECORD_SCHEMA, OptimizeParams   # noqa: E402
from pipekit.workflows.optimize.record import build_optimize_record         # noqa: E402


def gated(worker_sha="w" * 64, schema=1, tf="2.18.0"):
    p = OptimizeParams.from_params({
        "model_name": "yolov8n_pose_640", "split_key": "s" * 16, "opt_level": 0, "ratio": 0.0,
        "calibset_size": 1024, "calib_set": "c" * 16, "probe_set": "p" * 16,
        "mean": [0, 0, 0], "std": [255, 255, 255], "dfc_version": "3.34.0"})
    cs = SimpleNamespace(frames_sha256="f" * 64, synthetic=False, source="calib_01")
    inp = SimpleNamespace(params=p, har=SimpleNamespace(sha256="h" * 64), calib=cs, probe=cs,
                          script="...", dfc_version="3.34.0", worker_sha256=worker_sha)
    result = {"schema": schema, "tools": {"tensorflow": tf} if tf else {}, "outputs": [],
              "timings_s": {}}
    run = SimpleNamespace(inputs=inp, result=result, scratch_left_bytes=0)
    facts = {"ratio_achieved": None, "four_bit_layers": [], "started": [], "skipped": [],
             "dfc_snr": {}, "scratch_gb_announced": None}
    return SimpleNamespace(run=run, facts=facts, gates={})

def context(tag: str = "") -> StageContext:
    """a real StageContext around a real Contract, so the record reads what a run would give it"""

    return StageContext(
        contract=Contract(workflow="optimize", stages=(), params={}, tag=tag),
        work_dir=Path("."),
        host=HostInfo.current(),
        settings=HostSettings(Path("."), Path("."), Path(".")),   # keywords once the field names are known
        
    )



def main() -> None:
    ctx = context()
    files = {"model_script.alls": FileFact(Path("x"), "a" * 64, 1)}
    base = build_optimize_record(ctx, gated(), files)
    assert base.schema == OPTIMIZE_RECORD_SCHEMA == 3
    assert {"worker_sha256", "worker_schema", "tensorflow"} <= set(base.inputs)
    tagged = build_optimize_record(context(tag="E2 dw16"), gated(), files)
    assert tagged.tag == "E2 dw16" and base.tag == ""
    assert tagged.record_key == base.record_key, "a tag changed the record key"
    assert "tag" not in base.inputs    
    for kw in ({"worker_sha": "v" * 64}, {"schema": 2}, {"tf": "2.19.0"}):
        other = build_optimize_record(ctx, gated(**kw), files)
        assert other.record_key != base.record_key, kw
    assert build_optimize_record(ctx, gated(), files).record_key == base.record_key
    for kw in ({"worker_sha": ""}, {"schema": None}, {"tf": None}):
        try:
            build_optimize_record(ctx, gated(**kw), files)
            raise AssertionError(f"accepted {kw}")
        except ValueError as e:
            assert "record key incomplete" in str(e)
    print(f"optimize key ok: {base.record_key}; worker, worker schema and TF each change it; "
          f"missing values refused")
    print("tag ok: copied into the record, not part of the record key")
    print("all passed")


if __name__ == "__main__":
    main()
