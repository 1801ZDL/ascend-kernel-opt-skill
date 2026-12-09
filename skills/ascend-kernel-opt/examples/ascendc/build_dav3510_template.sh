#!/usr/bin/env bash
# Portable build template for Ascend 950PR / 950DT (dav-3510) AscendC kernels
# + PyTorch (`torch_npu`) C++ extension.
#
# Usage:
#   bash build_dav3510_template.sh <kernel.cpp> [output_prefix]
#
# Prerequisites:
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh   (or your CANN 9.x path)

set -euo pipefail

KERNEL_SRC="${1:-ave_simd_register_fusion.cpp}"
OUT_PREFIX="${2:-build/kernel_dav3510}"

if [[ ! -f "${KERNEL_SRC}" ]]; then
  echo "[ERROR] Kernel source not found: ${KERNEL_SRC}" >&2
  exit 1
fi

ASCEND_HOME="${ASCEND_HOME_PATH:-${ASCEND_OPP_PATH:+$(dirname "$ASCEND_OPP_PATH")}}"
if [[ -z "${ASCEND_HOME:-}" ]]; then
  echo "[ERROR] ASCEND_HOME_PATH is not set. Run 'source <CANN>/set_env.sh' first." >&2
  exit 1
fi

ARCH="$(uname -m)"
TARGET_DIR="${ASCEND_HOME}/${ARCH}-linux"
BISHENG="${BISHENG:-$(command -v bisheng || true)}"
if [[ -z "${BISHENG}" ]]; then
  echo "[ERROR] 'bisheng' compiler not found in PATH." >&2
  exit 1
fi

mkdir -p "$(dirname "${OUT_PREFIX}")"

# Include roots verified on CANN 9.x (dav-3510)
INC_FLAGS=(
  "-I${TARGET_DIR}/asc/include"
  "-I${TARGET_DIR}/asc/include/basic_api"
  "-I${TARGET_DIR}/asc/include/basic_api/interface"
  "-I${TARGET_DIR}/asc/include/basic_api/impl"
  "-I${TARGET_DIR}/asc/include/basic_api/reg_compute"
  "-I${TARGET_DIR}/tikcfw"
  "-I${TARGET_DIR}/tikcfw/interface"
  "-I${TARGET_DIR}/tikcfw/impl"
  "-I${TARGET_DIR}/include"
)

# Filter out non-existent include dirs gracefully across CANN minor versions
VALID_INC_FLAGS=()
for f in "${INC_FLAGS[@]}"; do
  dir="${f#-I}"
  [[ -d "${dir}" ]] && VALID_INC_FLAGS+=("${f}")
done

echo "[1/2] Compiling AscendC device+host object for dav-3510..."
echo "      Compiler : ${BISHENG}"
echo "      Source   : ${KERNEL_SRC}"
echo "      Output   : ${OUT_PREFIX}.o"

"${BISHENG}" \
  --npu-arch=dav-3510 \
  -O3 \
  -std=c++17 \
  -xasc \
  -fPIC \
  -c "${KERNEL_SRC}" \
  -o "${OUT_PREFIX}.o" \
  "${VALID_INC_FLAGS[@]}"

echo "[2/2] Inspecting embedded AI Core binary section (.aicore_binary / symbols)..."
if command -v objdump >/dev/null 2>&1; then
  objdump -h "${OUT_PREFIX}.o" | grep -E "aicore|text|rodata" || true
fi

echo "[DONE] Built ${OUT_PREFIX}.o successfully."
echo ""
echo "Tip: To link into a PyTorch (torch_npu) extension .so, add:"
echo "  -L${TARGET_DIR}/lib64 -lruntime -lascendcl -Wl,-rpath,${TARGET_DIR}/lib64"
echo "  plus python3 -c 'import torch, torch_npu; ...' include/lib flags."
