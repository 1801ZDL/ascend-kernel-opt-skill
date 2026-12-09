# 02. CANN 9.x SDK 白盒资料、头文件与 `arch35` 源码获取指南

> **不要靠猜或盲试编译报错来写 Ascend 950PR (`dav-3510`) 算子！**
> 你所在机器的 CANN 9.1 / 9.2 安装目录里，已经自带完整的 `AscendC::Reg`（AVE SIMD 寄存器计算）头文件、`tikcfw` 底层接口定义、以及大量官方针对 **`arch35`（950 系列）** 编写的高性能参考算子源码。本指南列出所有关键路径与一键检索命令。

---

## 1. 环境初始化与路径变量

在任何编译、查头文件或跑 NPU 测试前，先加载 CANN 环境：

```bash
source /usr/local/Ascend/cann/set_env.sh
echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
# 典型路径: /usr/local/Ascend/cann-9.1.0 或 /usr/local/Ascend/cann-9.2.0
```

---

## 2. 本机 CANN SDK 核心白盒路径清单

> 注：在 x86_64 宿主机上架构目录为 `x86_64-linux`，在 ARM64 宿主机上为 `aarch64-linux`（可用 `$(uname -m)-linux` 自动适配）。

### 2.1 `AscendC::Reg`（AVE SIMD 寄存器级向量指令）官方头文件 ★最常用★

位于 `$ASCEND_HOME_PATH/$(uname -m)-linux/asc/include/basic_api/reg_compute/`：

| 头文件 | 包含的核心接口 | 典型用途 |
| :--- | :--- | :--- |
| `kernel_reg_compute_datacopy_intf.h` | `LoadAlign`, `StoreAlign`, `LoadUnAlign`, `StoreUnAlign`, `LoadDist::DIST_UNPACK_B16`, `StoreDist::DIST_PACK_B32` | UB ↔ 向量寄存器加载/写回（带 BF16/FP16 自动解包/打包！） |
| `kernel_reg_compute_vec_vconv_intf.h` | `Cast<DstT, SrcT, CastTrait>` | 寄存器内零 UB 往返 `bf16 ↔ fp32` 转换 |
| `kernel_reg_compute_vec_ternary_scalar_intf.h` | `Axpy`, `Mula` 等 | 融合乘加、平方和累加 |
| `kernel_reg_compute_vec_unary_intf.h` | `Abs`, `Relu`, `Exp`, `Sqrt`, `Ln`, `Log`, `Log2`, `Neg`, `Not` | 寄存器级一元与超越函数 |
| `kernel_reg_compute_vec_binary_intf.h` | `Add`, `Sub`, `Mul`, `Div`, `Max`, `Min`, `And`, `Or`, `Xor` | 寄存器级二元算术与位运算 |
| `kernel_reg_compute_vec_binary_scalar_intf.h` | `Adds`, `Muls`, `Maxs`, `Mins` | 向量-标量操作（如 `Mins(u, u, 18.0f, all)`） |
| `kernel_reg_compute_vec_fused_intf.h` | `MulsCast`, `AbsSub`, `ExpSub`, `MulDstAdd` | 硬件融合复合指令 |
| `kernel_reg_compute_vec_duplicate_intf.h` | `Duplicate`（支持从标量或寄存器 0 号槽广播到全 64 lane！） | 零 `V_S` 停顿实现 RMSNorm / Softmax 标量广播 |
| `kernel_reg_compute_vec_reduce_intf.h` | `ReduceSum`, `ReduceMax`, `ReduceMin` | 寄存器内水平归约 |
| `kernel_reg_compute_vec_cmpsel_intf.h` | `Compares`, `Select` | 无分支条件掩码选择 |
| `kernel_reg_compute_maskreg_intf.h` | `CreateMask<T, MaskPattern::ALL>`, `UpdateMask<T>(len)` | 全通道/尾块掩码管理 |
| `kernel_reg_compute_struct_intf.h` | `RegTensor<T>`, `CastTrait`, `RegLayout`, `SatMode`, `MaskMergeMode` | 寄存器类型与转换特征（注意：仅设备端 `__CCE_AICORE__` 可见！） |

**一键查看当前 SDK 支持的所有 `AscendC::Reg` 函数签名**：
```bash
ARCH_DIR="$ASCEND_HOME_PATH/$(uname -m)-linux"
grep -rn "inline void " "$ARCH_DIR/asc/include/basic_api/reg_compute/"
```

### 2.2 传统 AscendC（Cube / DMA / 同步 / Fixpipe / Nd2Nz）头文件

- 主入口：`"$ASCEND_HOME_PATH/$(uname -m)-linux/tikcpp/tikcfw/kernel_operator.h"` 与 `"$ASCEND_HOME_PATH/$(uname -m)-linux/asc/include/kernel_operator.h"`
- 检索 `Nd2NzParams`、`LoadData2DParamsV2`、`MmadParams`、`FixpipeParamsV220`、`DataCopyExtParams`、`SyncAll` 等结构体与重载：
```bash
grep -rn "struct Nd2NzParams\|struct FixpipeParamsV220\|struct MmadParams\|void SyncAll" \
  "$ASCEND_HOME_PATH/$(uname -m)-linux/tikcpp/tikcfw/" \
  "$ASCEND_HOME_PATH/$(uname -m)-linux/asc/include/" 2>/dev/null | head -n 40
```

### 2.3 官方内置 `arch35`（950 系列）高性能算子参考源码 ★宝藏目录★

CANN 的 OPP 目录内置了大量官方针对 **`arch35`** 编写的 RegBase（AVE SIMD）和 Cube+Vector 融合模板，遇到新指令用法拿不准时，直接在这里搜官方写法：

1. **官方 Built-in `arch35` 算子**：
   ```bash
   find "$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/" -path "*arch35*" -name "*.h" 2>/dev/null | head -n 40
   ```
2. **Transformer / Blaze 高阶 `arch35` 模板（含 FlashAttention / Matmul / Epilogue / Quant VF）**：
   ```bash
   find "$ASCEND_HOME_PATH/opp/vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/" \
     -path "*arch35*" -name "*.h" 2>/dev/null | head -n 40
   ```
   典型高质量参考文件：
   - `common/op_kernel/arch35/util_regbase.h`（RegBase 公共宏与用法）
   - `common/op_kernel/arch35/vf/vf_div_cast_arch35.h`（AVE SIMD VF 向量函数写法）
   - `common/blaze/epilogue/block/block_epilogue_swiglu_mx_quant.h`（Cube 后处理融合范式）
   - `ops_math/ascendc/add_n/arch35/add_n_regbase.h`（极简 RegBase 全载入范例）

---

## 3. 原生 `bisheng` 编译器与设备端构建路径

- **编译器路径**：`"$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/bisheng"`
- **950PR / 950DT 目标架构标志**：`--npu-arch=dav-3510 -xasc`
- **关键编译与抽段命令**（将 `.cpp` 编成设备二进制 `.o`，再通过 `aclrtBinaryLoadFromData` 嵌入宿主 `.so`，详见 `examples/build_dav3510_template.sh`）：
  ```bash
  "$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/bisheng" \
      -O3 -std=c++17 -fPIC --npu-arch=dav-3510 -xasc \
      my_kernel.cpp -c -o my_kernel.fat.o
  objcopy --dump-section ".aicore_binary=my_kernel.o" my_kernel.fat.o /dev/null
  ```
- **混合核 vs 纯向量核声明**：
  - Cube + Vector 1:2 融合核：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);`（launch 的 `blockDim` 填 **AIC 核数**，硬件自动拉起 `2 * blockDim` 个 AIV 核，核内用 `if ASCEND_IS_AIC` / `if ASCEND_IS_AIV` 分流）。
  - 纯 Vector 核：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);`（launch 的 `blockDim` 直接填 **AIV 核数**，零 AIC 启动与异构同步开销）。

---

## 4. 运行时动态查询芯片物理参数（950PR / 950DT 通用移植）

不要在代码里写死 `28/56` 或 `32/64`！宿主机侧始终通过 ACL API 实时查询：

```cpp
int64_t query_cube_cores(int dev, aclrtStream stream, bool usesSyncAll) {
    int64_t cores = 28, physical = 0;
    if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_CUBE_CORE_NUM, &physical) == ACL_SUCCESS && physical > 0) {
        cores = physical;
    }
    if (cores >= 36) cores = 35; // 保护 36-AIC 变体保留核
    uint32_t limit = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_CUBE_CORE, &limit) == ACL_SUCCESS && limit)
        cores = std::min<int64_t>(cores, limit);
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &limit) == ACL_SUCCESS && limit >= 2)
        cores = std::min<int64_t>(cores, limit / 2);
    if (usesSyncAll && cores >= 34) cores -= 2;
    return std::max<int64_t>(1, cores);
}
```

命令行快速查看机器上的 NPU 型号、核数、空闲状态与温度：
```bash
npu-smi info
```

> 本 Skill 的 [discover_cann_sdk.sh](../scripts/discover_cann_sdk.sh) 已把上述所有检索命令打包成一条一键诊断脚本，在任何新机器上执行一次即可看清全部白盒路径。
