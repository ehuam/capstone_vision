"""
hef_index on a temporary ARTIFACT_ROOT: rows from compile records, tag fallback, synthetic filter,
HEF hash check, probe export. Run from setup/:  python tests/test_hef_index.py
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capstone_tools.hef_index import build_index, export_probe, run_list   # noqa: E402
from pipekit.workflows.calib.store import write_set               # noqa: E402


def compile_rec(root, model, key, opt_key, level, ratio, tag, contexts, synthetic=False, hef_bytes=b"HEF"):
    d = root / "compiled" / model / key
    d.mkdir(parents=True)
    (d / f"{model}.hef").write_bytes(hef_bytes)
    (d / "compile.json").write_text(json.dumps({
        "record_key": key, "model_name": model, "opt_level": level, "ratio_requested": ratio,
        "ratio_achieved": ratio, "tag": tag, "contexts": contexts, "optimize_key": opt_key, "synthetic": synthetic,
        "files": {f"{model}.hef": {"sha256": hashlib.sha256(hef_bytes).hexdigest(), "bytes": len(hef_bytes)},
                  "compile.log": {"sha256": "x", "bytes": 1}}}))
    return d


def optimize_rec(root, model, key, probe, tag=""):
    d = root / "optimized" / model / key
    d.mkdir(parents=True)
    (d / "optimize.json").write_text(json.dumps({"record_key": key, "probe_set": probe, "tag": tag}))


def main():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        frames = np.random.default_rng(0).integers(0, 255, (4, 6, 5, 3), dtype=np.uint8)
        cs, _, _ = write_set(root, "probe", frames, "test", {"kind": "yolo_letterbox", "color": "RGB"})
        optimize_rec(root, "m", "o1", cs.set_key)
        optimize_rec(root, "m", "o2", cs.set_key, tag="E2 dw16")
        compile_rec(root, "m", "c1", "o1", 4, 0.6, "", 3)
        compile_rec(root, "m", "c2", "o2", 1, 0.0, "None", 4)            # 12-02 bug: tag from optimize
        compile_rec(root, "m", "c3", "o1", 0, 0.0, "", 3, synthetic=True)
        bad = compile_rec(root, "n", "c4", "o9", 2, 0.3, "", 2)
        (bad / "n.hef").write_bytes(b"CHANGED")                           # HEF no longer matches its record

        rows = build_index(root)
        by = {r["compile_key"]: r for r in rows}
        assert set(by) == {"c1", "c2", "c4"}, by.keys()                   # synthetic c3 skipped
        assert [r["compile_key"] for r in rows] == ["c2", "c1", "c4"]     # model, level, ratio order
        assert by["c1"]["contexts"] == 3 and by["c1"]["ratio_requested"] == 0.6 and by["c1"]["probe_set"] == cs.set_key
        assert by["c1"]["hef"] == "compiled/m/c1/m.hef" and by["c1"]["hef_bytes"] == 3
        assert by["c2"]["tag"] == "E2 dw16"                                # "None" replaced from the optimize record
        assert "sha256 differs" in by["c4"]["error"]
        assert {r["compile_key"] for r in build_index(root, include_synthetic=True)} == {"c1", "c2", "c3", "c4"}
        assert [r["compile_key"] for r in build_index(root, models=["n"])] == ["c4"]
        assert "error" in build_index(root, models=["n"])[0] and build_index(root, models=["n"], verify=False)[0]["error"] == ""
        print("index ok: rows, order, tag fallback, synthetic filter, hash check")

        lines = export_probe(root, [by["c1"]["probe_set"], by["c2"]["probe_set"]], root / "bin")
        raw = np.fromfile(root / "bin" / f"{cs.set_key}.bin", np.uint8).reshape(frames.shape)
        assert np.array_equal(raw, frames) and len(lines) == 1
        assert (root / "bin" / "SHA256SUMS").read_text().split()[1] == f"{cs.set_key}.bin"
        print("probe export ok: raw uint8 (N, H, W, 3), one file per set, SHA256SUMS")

        ok = [r for r in rows if not r.get("error")]                   # c1, c2
        lines = run_list(rows, seed=3, drift="c1", drift_every=1, remote_data="bench/data", remote_probe="bench/probe_bin")
        assert lines[0].startswith("#") and "seed 3" in lines[0]
        body = [l.split() for l in lines[1:]]
        assert [b[0].rsplit("_", 1)[-1] for b in body if "_drift" in b[0]] == ["drift0", "drift1", "drift2"]
        assert body[0][0] == "m_L4_r0.6_c1_drift0" and body[-1][0] == "m_L4_r0.6_c1_drift2"
        assert sorted(b[0] for b in body if "_drift" not in b[0]) == ["m_L1_r0.0_c2", "m_L4_r0.6_c1"]
        assert body[1][1] in ("bench/data/compiled/m/c1/m.hef", "bench/data/compiled/m/c2/m.hef")
        assert body[1][2] == f"bench/probe_bin/{cs.set_key}.bin"
        assert run_list(rows, 3, "c1", 1, "a", "b") == run_list(rows, 3, "c1", 1, "a", "b")      # seed: same order
        try:
            run_list(rows, 3, "c", 1, "a", "b")
            raise AssertionError("ambiguous drift prefix accepted")
        except ValueError:
            pass
        print("run list ok: shuffled by seed, drift HEF at start / between / end, edge paths")
    print("all passed")


if __name__ == "__main__":
    main()
