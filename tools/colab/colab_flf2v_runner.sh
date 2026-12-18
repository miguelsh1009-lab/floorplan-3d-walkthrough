#!/usr/bin/env bash
set -euo pipefail

# 用法：bash tools/colab/colab_flf2v_runner.sh <start.jpg> <end.jpg> <out.mp4>
COLAB="${COLAB_BIN:-colab}"
SESSION="${COLAB_SESSION:-hexi-flf2v}"
START_IMG="${1:?Usage: $0 <start.jpg> <end.jpg> <out.mp4>}"
END_IMG="${2:?Usage: $0 <start.jpg> <end.jpg> <out.mp4>}"
OUT_MP4="${3:?Usage: $0 <start.jpg> <end.jpg> <out.mp4>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${SCRIPT_DIR}/run_wan_flf2v.py"

ALLOCATED=0
cleanup() {
  if [ "$ALLOCATED" -eq 1 ]; then
    echo "=== [TRAP EXIT] Stopping Colab session ${SESSION} to protect compute units ==="
    "$COLAB" stop --session "$SESSION" 2>&1 || true
  fi
  echo "=== [TRAP EXIT] Remaining quota check ==="
  "$COLAB" usage 2>&1 || true
}
trap cleanup EXIT

for GPU in A100 L4 H100; do
  echo "=== Trying Colab GPU: ${GPU} ==="
  if "$COLAB" new --session "$SESSION" --gpu "$GPU"; then
    ALLOCATED=1
    echo "=== Allocated ${GPU} successfully! ==="
    break
  else
    echo "=== ${GPU} unavailable right now, trying next tier... ==="
  fi
done

if [ "$ALLOCATED" -eq 0 ]; then
  echo "ERROR: All GPU tiers (A100, L4, H100) returned unavailable."
  exit 1
fi

echo "=== Uploading Start & End frames ==="
"$COLAB" upload --session "$SESSION" "$START_IMG" /content/start.jpg
"$COLAB" upload --session "$SESSION" "$END_IMG" /content/end.jpg

echo "=== Running Wan2.1-FLF2V-14B ==="
"$COLAB" exec --session "$SESSION" --timeout 0 -f "$PY_SCRIPT"

echo "=== Downloading generated MP4 ==="
"$COLAB" download --session "$SESSION" /content/hexi_living_flf2v.mp4 "$OUT_MP4"
ls -lh "$OUT_MP4"
