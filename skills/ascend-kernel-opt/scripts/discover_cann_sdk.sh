#!/usr/bin/env bash
# Discover local CANN 9.x SDK white-box headers, AscendC::Reg AVE SIMD APIs,
# built-in arch35 (dav-3510) operator templates, compiler path, and live NPU info.
set -euo pipefail

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    set +u
    if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/cann/set_env.sh
    elif [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    else
        echo "ERROR: ASCEND_HOME_PATH not set and default set_env.sh not found." >&2
        exit 1
    fi
    set -u
fi

ARCH_DIR="$ASCEND_HOME_PATH/$(uname -m)-linux"
echo "================================================================"
echo "1. CANN Environment & Compiler"
echo "================================================================"
echo "ASCEND_HOME_PATH : $ASCEND_HOME_PATH"
echo "ARCH_DIR         : $ARCH_DIR"
BISHENG="$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/bisheng"
if [[ -x "$BISHENG" ]]; then
    echo "bisheng          : $BISHENG"
    "$BISHENG" --version 2>&1 | head -n 2 || true
else
    echo "bisheng          : NOT FOUND at $BISHENG"
fi

echo ""
echo "================================================================"
echo "2. AscendC::Reg (AVE SIMD Register Compute) Headers"
echo "================================================================"
REG_DIR="$ARCH_DIR/asc/include/basic_api/reg_compute"
if [[ -d "$REG_DIR" ]]; then
    echo "REG_DIR          : $REG_DIR"
    ls -1 "$REG_DIR" | sed 's/^/  - /'
    echo ""
    echo "Sample available Reg:: compute functions (unary/binary/fused/ternary):"
    grep -rn "inline void " \
        "$REG_DIR/kernel_reg_compute_vec_unary_intf.h" \
        "$REG_DIR/kernel_reg_compute_vec_binary_intf.h" \
        "$REG_DIR/kernel_reg_compute_vec_binary_scalar_intf.h" \
        "$REG_DIR/kernel_reg_compute_vec_fused_intf.h" \
        "$REG_DIR/kernel_reg_compute_vec_ternary_scalar_intf.h" 2>/dev/null \
        | sed 's|.*/||' | head -n 40 || true
else
    echo "REG_DIR not found at $REG_DIR; searching under $ASCEND_HOME_PATH..."
    find "$ASCEND_HOME_PATH" -maxdepth 6 -name "kernel_reg_compute*intf.h" 2>/dev/null | head -n 15 || true
fi

echo ""
echo "================================================================"
echo "3. Core kernel_operator.h & Official arch35 (dav-3510) Examples"
echo "================================================================"
find "$ASCEND_HOME_PATH" -maxdepth 5 -name "kernel_operator.h" 2>/dev/null | sed 's/^/  - /' || true
echo "Sample built-in / vendor arch35 reference headers (up to 20):"
find "$ASCEND_HOME_PATH/opp" -path "*arch35*" -name "*.h" 2>/dev/null | head -n 20 | sed 's/^/  - /' || true

echo ""
echo "================================================================"
echo "4. CCEC / BiSheng LLVM Toolchain & Low-Level Intrinsics"
echo "================================================================"
BISHENG_BIN="$ASCEND_HOME_PATH/tools/bisheng_compiler/bin"
if [[ -d "$BISHENG_BIN" ]]; then
    echo "Compiler tools ($BISHENG_BIN):"
    ls -1 "$BISHENG_BIN" | sed 's/^/  - /'
fi
CLANG_INC="$(find "$ASCEND_HOME_PATH/tools/bisheng_compiler/lib/clang" -maxdepth 2 -type d -name include 2>/dev/null | head -n 1 || true)"
if [[ -n "$CLANG_INC" && -d "$CLANG_INC" ]]; then
    echo "Low-level CCE / dav-3510 builtin headers ($CLANG_INC):"
    find "$CLANG_INC" -maxdepth 2 -name "*cce*.h" 2>/dev/null | sort | sed 's|.*/|  - |' | head -n 30 || true
fi

echo ""
echo "================================================================"
echo "5. Live NPU Status (npu-smi)"
echo "================================================================"
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info | head -n 35 || true
else
    echo "npu-smi not found on PATH."
fi
