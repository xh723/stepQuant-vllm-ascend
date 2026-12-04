#!/usr/bin/env bash
set -euo pipefail

# Optional: point explicitly to a calibrated plan, or place stepquant_plan.pt inside the model directory.
# export STEPQUANT_PLAN="/softwarePlatform/models_directory/Qwen3.8-27B/stepquant_plan.pt"
export STEPQUANT_ASCEND_ENABLE="${STEPQUANT_ASCEND_ENABLE:-1}"
export STEPQUANT_USE_ASCENDC="${STEPQUANT_USE_ASCENDC:-1}"

vllm serve "/softwarePlatform/models_directory/Qwen3.8-27B/" \
  --served-model-name qwen3.8 \
  --host 0.0.0.0 \
  --port 2411 \
  --data-parallel-size 1 \
  --tensor-parallel-size 4 \
  --device-ids 0,1,2,3,4,5,6,7 \
  --max-model-len 262144 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --generation-config vllm \
  --trust-remote-code \
  --async-scheduling
