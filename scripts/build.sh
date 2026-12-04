#!/usr/bin/env bash
set -euo pipefail

# Build & install stepquant-vllm-ascend with Ascend C kernels (CANN 9.1.0 + vllm-ascend 0.23.0)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
  fi
  export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
fi

echo "[build.sh] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[build.sh] SOC_VERSION      = ${SOC_VERSION:-auto-detect}"
echo "[build.sh] Building in      = ${REPO_DIR}"

cd "${REPO_DIR}"
pip install --no-build-isolation --no-deps -e .

echo "[build.sh] Verifying compiled Ascend C extension ..."
python3 -c "
import torch, torch_npu
from stepquant_ascend.ops import load_ascendc_extension
assert load_ascendc_extension(), 'Failed to load _stepquant_ascend_C'
print('[build.sh] Successfully loaded torch.ops._stepquant_ascend!')
"
