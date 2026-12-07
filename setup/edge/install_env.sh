#!/usr/bin/env bash
# install_env.sh — build the edge venv on an edge box (VM 103, UP board).
#
# Offline install from the wheelhouse, with every wheel hash-checked against
# edge.lock + local.lock. The venv is named by the environment ID, which is
# sha256(edge.lock + local.lock)[:12]; targets/edge_base.yaml names the same ID
# and launch.sh refuses any other venv.
#
# usage: ~/edge_env/install_env.sh [LOCK_DIR] [WHEELHOUSE] [ENVS_DIR]
#   LOCK_DIR    default: the directory this script is in (~/edge_env)
#   WHEELHOUSE  default: ~/edge_wheelhouse
#   ENVS_DIR    default: ~/envs
#
# Refuses to touch an existing venv: remove it by hand if you mean to rebuild.
set -euo pipefail

LOCK_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
WHEELHOUSE="${2:-$HOME/edge_wheelhouse}"
ENVS_DIR="${3:-$HOME/envs}"
PYTHON="${PYTHON:-python3}"

die() { echo "install_env: $*" >&2; exit 1; }

for f in edge.lock local.lock; do
  [[ -f "$LOCK_DIR/$f" ]] || die "missing $LOCK_DIR/$f"
done
[[ -f "$WHEELHOUSE/SHA256SUMS" ]] || die "missing $WHEELHOUSE/SHA256SUMS"

pyver=$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
[[ "$pyver" == "3.10" ]] || die "$PYTHON is $pyver, edge env needs 3.10"

ENV_ID=$(cat "$LOCK_DIR/edge.lock" "$LOCK_DIR/local.lock" | sha256sum | cut -c1-12)
VENV="$ENVS_DIR/edge-$ENV_ID"
echo "== environment id: $ENV_ID"
[[ -e "$VENV" ]] && die "$VENV already exists"

echo "== checking wheelhouse"
( cd "$WHEELHOUSE" && sha256sum -c --quiet SHA256SUMS ) || die "wheelhouse checksum failed"

echo "== creating $VENV"
mkdir -p "$ENVS_DIR"
"$PYTHON" -m venv "$VENV"

echo "== installing (offline, hash-checked)"
"$VENV/bin/pip" install --no-index --find-links "$WHEELHOUSE" \
  -r "$LOCK_DIR/edge.lock" -r "$LOCK_DIR/local.lock"

echo "== import check"
"$VENV/bin/python" -c "import cv2, onnxruntime, hailo_platform; print('cv2', cv2.__version__, 'onnxruntime', onnxruntime.__version__)"

echo "== installed"
"$VENV/bin/python" - <<'EOF'
import importlib.metadata as m
for d in sorted(m.distributions(), key=lambda d: d.metadata["Name"].lower()):
    print(f'  {d.metadata["Name"].lower()}=={d.version}')
EOF

echo "== for targets/edge_base.yaml"
echo "  python: $VENV/bin/python"
echo "  environment_id: $ENV_ID"
