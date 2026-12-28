#!/usr/bin/env bash
set -euo pipefail

# Note: Use ASCEND_RT_VISIBLE_DEVICES to bind NPU ranks cleanly across vLLM-Ascend
# versions (0.23.0 .. 0.30.0+) without relying on `--device-ids`.
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"

# Custom plan path (any path works across EngineCore & Worker subprocesses without VLLM_* warnings):
#   Option 1 (whitelisted env var): export ASCEND_STEPQUANT_PLAN="/path/to/stepquant_plan_bs384.pt"
#   Option 2 (auto-mirrored alias): export STEPQUANT_PLAN="/path/to/stepquant_plan_bs384.pt"
#   Option 3 (vLLM CLI IPC):        add `--additional-config '{"stepquant_plan":"/path/to/plan.pt"}'`
#   Option 4 (auto-discovery):      place `stepquant_plan.pt` inside the model directory.
# Default runtime mode: single-stream fused Ascend C + fused GDN gating + fused Q/K L2 norm
# (empirically fastest on Ascend 910B4 BF16; dual-stream writeback is opt-in via ASCEND_STEPQUANT_ASYNC_WRITEBACK=1).
export ASCEND_STEPQUANT_ENABLE="${ASCEND_STEPQUANT_ENABLE:-${VLLM_ASCEND_STEPQUANT_ENABLE:-${STEPQUANT_ASCEND_ENABLE:-1}}}"
export ASCEND_STEPQUANT_USE_ASCENDC="${ASCEND_STEPQUANT_USE_ASCENDC:-${VLLM_ASCEND_STEPQUANT_USE_ASCENDC:-${STEPQUANT_USE_ASCENDC:-1}}}"
if [[ -z "${ASCEND_STEPQUANT_PLAN:-}" ]]; then
  if [[ -n "${VLLM_ASCEND_STEPQUANT_PLAN:-}" ]]; then
    export ASCEND_STEPQUANT_PLAN="${VLLM_ASCEND_STEPQUANT_PLAN}"
  elif [[ -n "${STEPQUANT_PLAN:-}" ]]; then
    export ASCEND_STEPQUANT_PLAN="${STEPQUANT_PLAN}"
  fi
fi

vllm serve "/softwarePlatform/models_directory/Qwen3.8-27B/" \
  --served-model-name qwen3.8 \
  --host 0.0.0.0 \
  --port 2411 \
  --data-parallel-size 1 \
  --tensor-parallel-size 4 \
  --max-model-len 262144 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --generation-config vllm \
  --trust-remote-code \
  --async-scheduling \
  "$@"
