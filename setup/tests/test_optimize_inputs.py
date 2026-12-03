"""
optimize_inputs (what a bundle ships for an optimize contract) must include the calib-check
records optimize_resolve's gate reads, skip them for synthetic sets, and fail at bundle time if
one is missing. Run from setup/:  python tests/test_optimize_inputs.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipekit.models.contract import Contract                         # noqa: E402
from pipekit.workflows.calib.check_store import check_path           # noqa: E402
from pipekit.workflows.calib.store import write_set                  # noqa: E402
from pipekit.workflows.optimize.plan import optimize_inputs          # noqa: E402

SHA = "ab" * 32


def main():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        split = root / "splits" / "m" / "s1"
        split.mkdir(parents=True)
        (split / "split.json").write_text(json.dumps({"source_sha256": SHA}))
        frames = np.zeros((4, 8, 8, 3), np.uint8)
        cal, _, _ = write_set(root, "calibration", frames, "calib_99", {"kind": "crop"})
        prb, _, _ = write_set(root, "probe", frames + 1, "calib_99", {"kind": "crop"})
        syn, _, _ = write_set(root, "probe", frames + 2, "synthetic", {"kind": "crop"}, seed=0)

        def contract(probe_key):
            return Contract("optimize", ("a",), {"model_name": "m", "split_key": "s1",
                                                 "calib_set": cal.set_key, "probe_set": probe_key})
        try:
            optimize_inputs(contract(prb.set_key), root)
            raise AssertionError("bundled without calib-checks")
        except ValueError as e:
            assert "no calib-check" in str(e), e
        print("missing check ok: refused at bundle time")

        for cs in (cal, prb):
            p = check_path(root, cs.set_key, SHA)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}")
        files = optimize_inputs(contract(prb.set_key), root)
        for cs in (cal, prb):
            rel = str(check_path(root, cs.set_key, SHA).relative_to(root))
            assert rel in files, (rel, files)
            assert (root / rel).exists()
        print(f"real sets ok: {len(files)} inputs, both calib-check records included")

        files = optimize_inputs(contract(syn.set_key), root)
        assert not any(syn.set_key in f and f.startswith("calib_checks") for f in files), files
        print("synthetic ok: no check required or shipped for a synthetic probe set")
    print("all passed")


if __name__ == "__main__":
    main()