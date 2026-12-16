# 05. Ascend 950PR (`dav-3510`) 踩坑黑名单与工程铁律

> 本手册汇总了我们在上百次迭代中踩过的最隐蔽、最浪费时间的硬件同步 Bug、架构误区和编译器坑。**每条都曾导致真实精度故障、死锁或数倍性能回退**——动手写核前务必通读一遍。

---

## 1. 硬件流水线同步铁律（最容易出隐蔽 Bug！）

### 坑 1：`WaitFlag<MTE3_V>` 不能保护 `PIPE_MTE2`——漏写 `V_MTE2` 导致大 Shape 静默写坏数据！
- **典型症状**：`H = 7168`（每核恰好 `<= 2` 个任务，ping-pong 各用 1 次）100% 精度通过；一旦 `H = 8192`（每核出现第 3 个任务 `localIdx >= 2`）立刻随机精度炸裂！
- **根因**：`WaitFlag<HardEvent::MTE3_V>(ev)` 只阻塞 **`PIPE_V`**，**完全不阻塞 `PIPE_MTE2`**！在 2-bank 乒乓循环中，第 3 轮的 `DataCopy(ub_bank0, gm)` 会在 `PIPE_V` 还没读完第 1 轮 `ub_bank0` 时抢跑覆写它。
- **铁律**：任何多轮复用的 UB 读缓冲，**必须在 `PIPE_V` 读完后发 `SetFlag<HardEvent::V_MTE2>(ev)`，并在下一轮同 bank `DataCopy` 前发 `WaitFlag<HardEvent::V_MTE2>(ev)`**，循环结束后配对 drain 所有已触发的 `EVENT_ID`！

### 坑 2：不要在循环内部做 `GetValue()` 读 UB（隐式 `V_S` 停顿杀手）
- **症状**：`aiv_scalar_ratio` 飙到 `30%–45%`，向量流水频繁排空。
- **铁律**：
  - 读标量参数（如 `scale/base/pm`）用 1 次 `DataCopyPad` 批量读完、`WaitFlag<MTE2_S>` 一次拷进栈数组；
  - 写每 token 标量结果（如 `sum_sq`）先存进 UB 数组，循环外做 **1 次 `V_S` + 1 次突发 `MTE3`**；
  - RMSNorm / Softmax 的倒数缩放因子直接用 `Reg::Duplicate(vInvRms, invRms, all)` 在 `PIPE_V` 内广播，**零 `V_S` 停顿**！

### 坑 3：跨核写极小标量结果时的 32B 缓存行踩踏
- **症状**：多核分别用 `DataCopyPad` 往连续 `float[task]` 各写 4 字节，偶发相邻核结果被清零或写脏。
- **铁律**：跨核独立写的中间标量槽必须 **32 字节对齐（步长至少 `8` 个 `float`）**，例如写 `gsq[task * 8U]`，规约端再按步长 `8U` 读回。

### 坑 4：设备端与宿主端双遍编译宏隔离（`__CCE_AICORE__`）
- **症状**：`bisheng -xasc` 报 `no type named 'CastTrait' in namespace 'AscendC::Reg'`。
- **根因**：`bisheng -xasc` 会对同一 `.cpp` 跑 Host + Device 两遍编译；`AscendC::Reg::CastTrait` / `RegLayout` / `SatMode` / `MaskMergeMode` 等类型**仅在设备端定义**。
- **铁律**：所有 `constexpr reg::CastTrait` 定义必须包在 `#ifdef __CCE_AICORE__ ... #endif` 中！

### 坑 5：申请超过默认 192 KB UB 时必须同步调大宿主机 `dynUBufSize`
- **铁律**：950PR 物理 UB 为 `256 KB`；若设备核把常驻参数放到了 `208..237 KB`，宿主机 launch 属性必须显式设置：
  ```cpp
  aclrtLaunchKernelAttr attr{};
  attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
  attr.value.dynUBufSize = 240 * 1024;
  ```
  否则访问超界 UB 触发硬件异常或静默覆盖。

---

## 2. Cube vs Vector 与 `einsum` 维度拼接误区

### 坑 6：把 `n < 16` 的小维度 BMM 硬塞给 Cube（`6.25%` 惨案）
- Cube 硬件执行粒度是 **`16 × 16 × 16`**，有效填充率是三轴填满率的**乘积**：
  $$\text{有效率} = \frac{M_{\text{有效}}}{16} \times \frac{N_{\text{有效}}}{16} \times \frac{K_{\text{有效}}}{16}$$
- 对于 `MhcPostGrad` 中的 `[4, D] × [D, 4]`（`M=4, N=4` 双边补零），有效率不是 `25%`，而是 **`4/16 × 4/16 × 16/16 = 6.25%`**（93.75% 都在算 0！）。

### 坑 7：误以为多维张量乘都能“把 Batch 拼进 `M` 凑 16”
记住 `einsum("左下标,右下标->输出下标", A, B)` 的**四角色万能判据**——**只有角色相同的维度才能合并，跨角色绝不能拼**：

| 角色 | 字母特征 | 能和同角色拼接？ | 例子 |
| :--- | :--- | :---: | :--- |
| **`M` 维** | 只在左边出现、输出保留 | ✅ 拼成大 `M` | 3D 线性层 `bsk,kn->bsn`（`b,s` 拼 `M=B·S`）；GQA `bhgqd,bhkd->bhgqk`（`g,q` 拼 `M=G·Sq`） |
| **`N` 维** | 只在右边出现、输出保留 | ✅ 拼成大 `N` | QKV 融合权重 `[D, 3, H_num, d]` 右三轴拼大 `N` |
| **`K` 维** | 左右都有、输出**消失** | ✅ 拼成大 `K` | iHC 投影 `tnh,nhg->tg`（`n,h` 拼 `K=n·H`）；Conv3D `C_in·kD·kH·kW` 拼大 `K` |
| **`Batch` 维** | 左右都有、输出**保留** | ❌ 只能分核并行，不能拼进 `M/N/K` | `MhcPostGrad` `tkd,tid->tki`（等价 `torch.bmm(x, dy.transpose(-1,-2))`）：`t` 左右成对绑定，强拼 75% 全是跨 token 垃圾项或 0 块！ |

**弃 Cube 改纯 Vector 判据**：当 `OI < 8–16 FLOP/Byte`（远低于 Vector 拐点）**且**外轴无法凑满 `16`（或需要与逐元素/归约单遍融合）时，**果断弃 Cube 改纯 Vector 沿大轴连续向量化**！

---

## 3. 精度、确定性与编译器踩坑

### 坑 8：全局浮点 `atomic_add` 破坏逐位确定性
- 生产与评测普遍要求**同输入连跑两次逐位完全一致（Bitwise Determinism）**。
- **铁律**：Split-K / Split-H 归约严禁使用非确定性全局浮点 `atomic_add`！一律写入独立确定性槽位（`mix_ws[ks * wT + row]` 或 `partial_sq[task * 8]`），再由 AIV 按固定顺序二叉树/顺序规约。

### 坑 9：不要在 `bf16` Soft-Clamp 之前省略客户契约的 `bf16` 中间舍入
- 许多融合算子（如 iHC `post + soft_clamp`）的参考语义要求先将 `residual + post_mix * x` 舍入到 `bf16`、再做 `limit * tanh(x / limit)`、再舍入回 `bf16`；若直接在 FP32 算完再转 `bf16`，在边界值上会出现超过 1 ULP 的误差。寄存器内多加两条零 UB 往返的 `Cast(f32->bf16)` + `Cast(bf16->f32)` 几乎零开销且 100% 严格对齐契约！

### 坑 10：Triton-Ascend 编译器边界与回退信号
- 当你在 Triton 原型中遇到：**① BiSheng 报缓冲区先读后写诊断**、**② 跨核异构 1:2 流水需要精细双缓冲与常驻 UB**、**③ 需要精确控制 `Nd2Nz` / `Fixpipe` / `Reg::LoadAlign` 指令排布**、或 **④ 极小 Shape Launch 延迟敏感**时，不要在 Triton 里死磕 30 个版本——**直接切原生 AscendC (`bisheng --npu-arch=dav-3510`)**，往往 3–5 版就能实现 2× 以上跃升！

### 坑 11：严禁只在热 L2（WARM）下做优化决策
- 中大 Shape（如 `T = 1024..16384`）在真实大模型推理/训练中前一层输出早已把 L2 冲刷干净；若不做 `≥ 160 MiB` 显存零化清 L2（`L2-Flush COLD`），很多会引发 L2 Thrashing 的烂改动在 `WARM` 下看似变快、一上真实冷负载反而大幅倒退！

### 坑 12：CANN 9.2 BiSheng `RegTensor` 溢出（`> 32` VReg）或运行期数组索引触发 `Unsupported Inst must be hoisted`
- **现象**：在 CANN 9.2 (`bisheng --npu-arch=dav-3510`) 上使用 `AscendC::Reg` 寄存器级计算时，若同时存活的 `RegTensor` 超过 32 个 VReg（例如宽行 `Width=512` 同时持有多组 8 块权重与激活），或对 `RegTensor` 数组使用运行期变量索引循环，后端会直接崩溃并报错 `Unsupported Inst must be hoisted`。
- **解法**：
  1. 将超出寄存器预算的中间/权重分片落到极小的片上 UB scratch（如 `2 KB`），严格把活跃 `RegTensor` 压在 32 VReg 以内；
  2. 将 `RegTensor` 数组循环改为 **C++17 `if constexpr` 编译期展开**，消除运行期寄存器索引（零 `-mllvm` 依赖，冷编译零告警）。
