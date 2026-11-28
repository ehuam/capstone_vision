#!/usr/bin/env bash
# Build the DFC image, name it by its hash, check it against ~/envs/hailo-dfc, record it in current.json.
#   bash setup/container/build.sh            build + check + current.json
#   bash setup/container/build.sh --push     ... then copy to the HPC (ssh host "hpc") and verify the hash there
# Afterwards: commit setup/container/current.json (bundles record the image through it).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DFC_VER=3.34.0
OUT=${IMAGE_DIR:-/data/containers}
TMP=${APPTAINER_TMPDIR:-/data/tmp}
HPC_HOST=${HPC_HOST:-hpc}
WHEEL=hailo_dataflow_compiler-${DFC_VER}-py3-none-linux_x86_64.whl
cd "$HERE"
[ -e "$WHEEL" ] || { echo "[build] $WHEEL missing in $HERE (symlink it from ~)" >&2; exit 1; }
mkdir -p "$OUT" "$TMP"

# 1. build (stops on failure; full log in build.log)
sudo APPTAINER_TMPDIR="$TMP" apptainer build --force "$OUT/dfc-build.sif" dfc.def 2>&1 | tee build.log
SHA=$(sha256sum "$OUT/dfc-build.sif" | cut -d' ' -f1)
NAME="dfc-${DFC_VER}_${SHA:0:12}.sif"
mv "$OUT/dfc-build.sif" "$OUT/$NAME"
IMG="$OUT/$NAME"
echo "[build] $IMG  $(du -h "$IMG" | cut -f1)  sha256 $SHA"

# 2. checks on VM 102 (CPU): DFC starts without its first-run check; packages = ~/envs/hailo-dfc; log bind works
ETC=$(mktemp -d); trap 'rm -rf "$ETC"' EXIT
out=$(apptainer exec --bind "$ETC:/opt/dfc/etc/hailo/dfc" --env CUDA_VISIBLE_DEVICES=-1 "$IMG" hailo --version 2>&1)
grep -q "Dataflow Compiler v${DFC_VER}" <<<"$out" || { echo "$out" >&2; echo "[check] hailo --version failed" >&2; exit 1; }
if grep -q "First time" <<<"$out"; then echo "[check] first-run marker missing in the image" >&2; exit 1; fi
d=$(diff <(apptainer exec "$IMG" uv pip freeze --python /opt/dfc/bin/python | grep -v '^hailo-dataflow-compiler' | sort) \
         <(uv pip freeze --python ~/envs/hailo-dfc/bin/python | grep -v '^hailo-dataflow-compiler' | sort) || true)
[ -z "$d" ] || { echo "$d" >&2; echo "[check] packages differ from ~/envs/hailo-dfc" >&2; exit 1; }
[ -f "$ETC/hailo_sdk.client.log" ] || { echo "[check] DFC log did not go to the bind" >&2; exit 1; }
echo "[check] ok: DFC ${DFC_VER}, no first-run check, packages match, log bind works"

# 3. record it
cat > current.json <<EOF
{
  "name": "$NAME",
  "sha256": "$SHA",
  "dfc": "$DFC_VER",
  "built_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
echo "[build] wrote $HERE/current.json; commit it"

# 4. optional: copy to the HPC and verify
if [ "${1:-}" = "--push" ]; then
  ssh "$HPC_HOST" 'mkdir -p ~/containers'
  rsync -avP "$IMG" "$HPC_HOST:containers/"
  remote=$(ssh "$HPC_HOST" "sha256sum containers/$NAME" | cut -d' ' -f1)
  [ "$remote" = "$SHA" ] || { echo "[push] sha256 mismatch on $HPC_HOST: $remote" >&2; exit 1; }
  echo "[push] verified on $HPC_HOST:~/containers/$NAME"
  echo "[push] next: GPU test (hpc_runbook.org 2.4) before bundling"
fi