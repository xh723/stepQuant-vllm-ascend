#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-/softwarePlatform/models_directory/Qwen3.8-27B}"
BITS="${2:-6}"
OUT_PLAN="${3:-${MODEL_DIR}/stepquant_plan.pt}"
shift $(( $# >= 3 ? 3 : $# ))

echo "[calibrate] Model : ${MODEL_DIR}"
echo "[calibrate] Bits  : ${BITS}"
echo "[calibrate] Output: ${OUT_PLAN}"

stepquant-ascend calibrate \
  --model "${MODEL_DIR}" \
  --output "${OUT_PLAN}" \
  --bits "${BITS}" \
  --pivots 32 \
  --horizon 2048 \
  --segments 32 \
  --seq-len 2048 \
  --sample-every 8 \
  --max-snapshots 64 \
  --seed 0 \
  --device-map auto \
  --fit-device npu:0 \
  --trust-remote-code \
  "$@"

stepquant-ascend inspect-plan --plan "${OUT_PLAN}" --tp-size 4
