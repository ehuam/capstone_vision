#!/usr/bin/env bash
# End-to-end smoke test of the hailo_dfc backend against the stub ClientRunner.
# Needs only python3 + pyyaml. Writes everything under a temp dir.
#   bash tests/smoke_test.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"; trap 'echo "artifacts left in $T"' EXIT
export PYTHONPATH="$REPO/tests/stub:$REPO${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$T/bin" "$T/data/models" "$T/data/calib" "$T/data/noise"
ln -s "$(command -v python3)" "$T/bin/python"            # fake ~/envs/hailo-dfc/bin
echo "onnx-ok"             > "$T/data/models/yolov8s_pose.onnx"
echo "unsupported op here" > "$T/data/models/rtmpose_m_halpe26.onnx"   # stub raises on parse
touch "$T/data/calib/c640.npy" "$T/data/calib/c256.npy" "$T/data/noise/n64.npy"
SHA=$(python3 -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$T/data/models/yolov8s_pose.onnx")

cat > "$T/sweep.yaml" <<YAML
experiment: {name: smoke, default_backend: hailo_dfc, hw_arch: hailo8}
matrix: {opt_level: [0, 2, 3], compression_level: [0], compression_ratio: [0.0]}
models:
  - {name: yolov8s_pose, source_url: x, expected_sha256: "$SHA", calib_rel_path: calib/c640.npy,
     calibset_size: 1024, analyze_noise: {data_rel_path: noise/n64.npy, data_count: 64}}
  - {name: rtmpose_m_halpe26, source_url: x, expected_sha256: REPLACE, calib_rel_path: calib/c256.npy,
     cut_nodes: [Conv_205]}
YAML
cat > "$T/.env" <<ENV
SITE=lab
ARTIFACT_ROOT=$T/data
DFC_BIN=$T/bin
DFC_CUDA_VISIBLE_DEVICES=-1
EXPECTED_DFC_VERSION=3.34.0
LEASE_SECONDS=60
ENV

P="python3 -m pipeline --env $T/.env"
$P generate --config "$T/sweep.yaml"
$P seed --plan "$T/data/experiments/smoke/plan"
$P work --experiment smoke
$P status --experiment smoke | tee "$T/status.json"

python3 - "$T/status.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
want = {"done": 2, "degraded": 1, "abandoned": 3}
bad = {k: (s[k], v) for k, v in want.items() if s[k] != v}
print("SMOKE TEST", "PASSED" if not bad else f"FAILED {bad}")
sys.exit(1 if bad else 0)
PY
