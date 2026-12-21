#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-/softwarePlatform/models_directory/Qwen3.8-27B}"
BITS="${2:-6}"
OUT_PLAN="${3:-${MODEL_DIR}/stepquant_plan.pt}"
shift $(( $# >= 3 ? 3 : $# ))

# Default TP=4 shard cap targeting hybrid block_size=384 (prevents Layer 0 pivot
# clustering from inflating block_size to 768). Set TARGET_BLOCK_SIZE=0 to disable.
TARGET_BLOCK_SIZE="${TARGET_BLOCK_SIZE:-384}"
TP_SIZE="${TP_SIZE:-4}"
STATS_OUT="${STATS_OUT:-${OUT_PLAN%.pt}.stats.pt}"

echo "[calibrate] Model            : ${MODEL_DIR}"
echo "[calibrate] Bits             : ${BITS}"
echo "[calibrate] Output Plan      : ${OUT_PLAN}"
echo "[calibrate] Raw Statistics   : ${STATS_OUT}"
echo "[calibrate] Target Block Size: ${TARGET_BLOCK_SIZE} (TP=${TP_SIZE})"

EXTRA_ARGS=(
  --tp-size "${TP_SIZE}"
  --statistics-output "${STATS_OUT}"
)
if [[ "${TARGET_BLOCK_SIZE}" != "0" ]]; then
  EXTRA_ARGS+=(--target-block-size "${TARGET_BLOCK_SIZE}")
fi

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
  "${EXTRA_ARGS[@]}" \
  "$@"

stepquant-ascend inspect-plan --plan "${OUT_PLAN}" --tp-size "${TP_SIZE}"
