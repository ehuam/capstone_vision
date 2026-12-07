#!/usr/bin/env bash
# build_wheelhouse.sh — build the offline edge wheelhouse on VM 102.
#
# Downloads every wheel pinned in edge.lock for the edge platform
# (CPython 3.10, manylinux x86_64), with hash checking from the lock.
# hailort and netifaces (local.lock) are not on PyPI: they must already be
# in the wheelhouse, and their hashes are checked against local.lock here.
# Ends by writing SHA256SUMS and printing the environment ID.
#
# usage: setup/edge/build_wheelhouse.sh [LOCK_DIR] [WHEELHOUSE]
#   LOCK_DIR    default: the directory this script is in (setup/edge)
#   WHEELHOUSE  default: ~/edge_wheelhouse
#
# VM 102 has no pip of its own; pip runs through uvx.
set -euo pipefail

LOCK_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
WHEELHOUSE="${2:-$HOME/edge_wheelhouse}"
PLATFORM="manylinux_2_28_x86_64"   # pip expands this to every older manylinux tag
PYVER="3.10"

die() { echo "build_wheelhouse: $*" >&2; exit 1; }

for f in edge.lock local.lock; do
  [[ -f "$LOCK_DIR/$f" ]] || die "missing $LOCK_DIR/$f"
done
command -v uvx >/dev/null || die "uvx not found"
mkdir -p "$WHEELHOUSE"

echo "== downloading edge.lock wheels into $WHEELHOUSE"
uvx pip download --no-deps --only-binary=:all: --require-hashes \
  --platform "$PLATFORM" --python-version "$PYVER" \
  -d "$WHEELHOUSE" -r "$LOCK_DIR/edge.lock"

echo "== checking local.lock wheels (not on PyPI; copied in by hand)"
while read -r spec hashopt; do
  [[ -z "$spec" || "$spec" == \#* ]] && continue
  name="${spec%%==*}"; ver="${spec#*==}"
  want="${hashopt#--hash=sha256:}"
  whl=$(ls "$WHEELHOUSE"/"${name//-/_}"-"$ver"-*.whl "$WHEELHOUSE"/"$name"-"$ver"-*.whl 2>/dev/null | head -n1 || true)
  [[ -n "$whl" ]] || die "$name $ver: no wheel in $WHEELHOUSE"
  got=$(sha256sum "$whl" | cut -c1-64)
  [[ "$got" == "$want" ]] || die "$name $ver: hash $got does not match local.lock"
  echo "  ok  $(basename "$whl")"
done < "$LOCK_DIR/local.lock"

echo "== writing SHA256SUMS"
( cd "$WHEELHOUSE" && sha256sum *.whl > SHA256SUMS && sha256sum -c --quiet SHA256SUMS )
echo "  $(wc -l < "$WHEELHOUSE/SHA256SUMS") wheels"

ENV_ID=$(cat "$LOCK_DIR/edge.lock" "$LOCK_DIR/local.lock" | sha256sum | cut -c1-12)
echo "== environment id: $ENV_ID"
echo "next: rsync -av $WHEELHOUSE/ <edge>:~/edge_wheelhouse/"
echo "      rsync -av $LOCK_DIR/{edge.lock,local.lock,install_env.sh} <edge>:~/edge_env/"
