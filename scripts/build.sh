#!/usr/bin/env bash
set -euo pipefail

# Build & install stepquant-vllm-ascend with Ascend C kernels
# (CANN 9.1.0 / 9.2.1 + vllm-ascend 0.23.0 / 0.30.0)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
  elif [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/cann/set_env.sh
  fi
fi

# set_env.sh exports ASCEND_TOOLKIT_HOME rather than ASCEND_HOME_PATH on CANN 9.1.0;
# ascendc.cmake requires ASCEND_HOME_PATH in the process environment.
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  if [[ -n "${ASCEND_TOOLKIT_HOME:-}" && -d "${ASCEND_TOOLKIT_HOME}" ]]; then
    export ASCEND_HOME_PATH="${ASCEND_TOOLKIT_HOME}"
  elif [[ -d /usr/local/Ascend/ascend-toolkit/latest ]]; then
    export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
  elif [[ -d /usr/local/Ascend/cann ]]; then
    export ASCEND_HOME_PATH="/usr/local/Ascend/cann"
  else
    export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
  fi
else
  export ASCEND_HOME_PATH
fi

# Ensure CMake can always locate pybind11 regardless of pip/cmake invocation path
PYBIND11_CMAKE_DIR="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())' 2>/dev/null || true)"
if [[ -n "${PYBIND11_CMAKE_DIR}" ]]; then
  export CMAKE_PREFIX_PATH="${PYBIND11_CMAKE_DIR}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
fi

echo "[build.sh] ASCEND_HOME_PATH  = ${ASCEND_HOME_PATH}"
echo "[build.sh] SOC_VERSION       = ${SOC_VERSION:-auto-detect}"
echo "[build.sh] CMAKE_PREFIX_PATH = ${CMAKE_PREFIX_PATH:-}"
python3 -c "
import torch
try:
    import torch_npu
    tn = getattr(torch_npu, '__version__', 'unknown')
except Exception:
    tn = 'not-installed'
try:
    import vllm_ascend
    va = getattr(vllm_ascend, '__version__', 'unknown')
except Exception:
    va = 'not-installed'
print(f'[build.sh] torch={torch.__version__}, torch_npu={tn}, vllm_ascend={va}')
" 2>/dev/null || true
echo "[build.sh] Building in       = ${REPO_DIR}"

cd "${REPO_DIR}"
if [[ "${STEPQUANT_INCREMENTAL_BUILD:-0}" != "1" ]]; then
  # Clean CMake temp dir so header edits (stepquant_common.h) always trigger full Ascend C rebuild
  rm -rf "${REPO_DIR}/build"
fi
pip install --no-build-isolation --no-deps -e .

echo "[build.sh] Verifying compiled Ascend C extension ..."
python3 -c "
import torch, torch_npu
from stepquant_ascend.ops import load_ascendc_extension
assert load_ascendc_extension(), 'Failed to load _stepquant_ascend_C'
print('[build.sh] Successfully loaded torch.ops._stepquant_ascend!')
"
