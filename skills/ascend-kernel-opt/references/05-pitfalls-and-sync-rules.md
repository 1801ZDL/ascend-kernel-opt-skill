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

---

## 4. `dav-3510` 深水区硬件、L2 缓存与编译器踩坑（实机验证）

### 坑 13：`MIX_AIC_1_2` + `dynUBufSize` 下 `sub=1` 早退导致「下一个核」延迟报 `rtError=507035`
- **现象**：在带 `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE` 启动的 `KERNEL_TYPE_MIX_AIC_1_2` 融合核中，若 AIV `sub=1` 直接早退（`if (GetSubBlockIdx() != 0) return;`）而 AIC 与 `sub=0` 仍在执行，当前核可能看似通过，但会在**下一个紧随其后的 AIV 核**于 `coreId=1` 触发 `rtError=507035`（`MTE_ERROR_T0_0=0x80000000`）。
- **铁律**：绝不允许 `sub=1` 脱离 AIC+`sub=0` 提前返回；让 AIC 同时通知两路（如 `CrossCoreSetFlag<4, PIPE_FIX>(5 + b)` 与 `(21 + b)`），`sub=1` 走完对称 `CrossCoreWaitFlag<4, PIPE_V>` 并执行 `PipeBarrier<PIPE_ALL>()` 后再返回（零额外耗时）。

### 坑 14：`icache_preload(N)` 越过已映射 `.text` 尾界触发 `SU_ERROR_T0_0=0x8`（`rtError=507035`）
- **现象**：对 `< 20 KiB` 的瘦核调用 `icache_preload(5)` 会预取越过已映射设备 `.text` 尾部，引发异步 `SU_ERROR_T0_0=0x8`（`error 259 / rtError=507035`）。
- **铁律**：先用 `llvm-objdump -h <obj>.o` 查实际 `.text` 字节数，严格钳位 `N <= floor(.text_bytes / 4096)`（例如 `4–8 KiB` 取 `1`、`8–12 KiB` 取 `2`、`12–16+ KiB` 取 `3`）。

### 坑 15：多 SKU 下 `ffts_cross_core_sync` 超过单波物理核数导致 `507014 / 507034` 死锁
- **现象**：使用 `ffts_cross_core_sync` + `wait_flag_dev` 的核在跨多核 SKU（如 56/64/72 AIV、28/32/36 AIC）按全部核数启动时，若无法装进同一硬件 Wave，会直接触发跨核同步死锁（`507014/507034`）。
- **铁律**：优先使用零 FFTS 单遍架构；确需 `ffts_cross_core_sync` 时，对启用跨核同步的核实施单波上限（`sync_core_cap`：AIC 若 `reported >= 36` 限 `reported - 1`；AIV 若 `> 64` 限 `64`、`== 64` 限 `62`），所有分支保持对称 `EVENT_ID` 且前后用 `pipe_barrier(PIPE_ALL)` 包裹；非同步核仍放满物理核数。

### 坑 16：`dav-3510` L2 缓存提示三大铁律（严防静默写坏与 20%–30% 倒退）
1. **严禁使用 `asc_load_l2_cache_mode(6)`（`NOTALLOC_DROP`）**：对非冷刷新（含脏 L2 行）的输入张量会直接丢弃脏行不写回，造成静默零/NaN 损坏！只使用 `0x00/0x01/0x02/0x04/0x05`。
2. **严禁对 `< 160 MiB` 算子使用 `CacheMode::CACHE_MODE_PERSISTENT`（`TStoreL2Hint=2`）**：实测对 `< 160 MiB` 核及超大流式核均带来 `+13..+41 µs` 稳定倒退。
3. **`CacheMode::CACHE_MODE_DISABLE`（`TStoreL2Hint=4` / `NOTALLOC_CLEAN`）仅用于大尺寸连续整缓存行写回**：只对 `>= 16 MiB`（特别是 `>= 128–160 MiB` 超过 L2 容量的流式权重/输出）连续对齐写启用；**切忌用于 `< 4 MiB` 或亚缓存行跨步 `DataCopyPad` 写**（依赖 L2 write-allocate 合并碎写，绕过 L2 会触发非合并 HBM RMW 倒退 `+19%..+31%`）。

### 坑 17：2 的幂核数（`64c / 32c`）与 `8 KB` 步长触发 L2 Bank 锁步冲突
- **现象**：在 56/72 核上表现正常的连续分段搬运核，一迁移到 `64c / 32c`（2 的幂核数），或当每核连续跨度 `cap_bytes = K * tile_bytes` 恰好命中 `8192 B` 整数倍（`32/40/64/128 KB`）时，全核落入同一组 L2 Bank 引发 `+10%..+68%` 尖刺退化。
- **解法**：
  - `<= 44 KB/核`：若 `(cap_bytes & 8191) == 0`，将 `tile_elems` 增加 `128` 打破 8 KB 对齐；
  - `44–256 KB/核`：采用双模分派——一旦检测到 `(eff_cores & (eff_cores - 1)) == 0 || (lc & (lc - 1)) == 0 || (cap_bytes & 8191) == 0`，自动切换 `STRIPED` 交错步进（`e0 = pid * te, step = lc * te`），其余非 2 的幂核数（56c/72c）保持连续分段，可在 64c 上挽回 `7%–24%` 且对 56c/72c 零回退。

### 坑 18：NoC 前置 `MTE2` 活锁、句柄注册上限（`507028`）与 `vexp(bf16)` 硬件边界
- **NoC DMA 活锁**：单核连续前置发射 `5–6` 个未受控 `MTE2` 突发会触发 `100–576 µs` NoC 活锁；严格将单核在途 `MTE2` 突发数控制在 `<= 2`（2-ahead 流水）。
- **句柄上限 `rtError=507028`**：单进程注册超过 `~28–64` 个独立 `rtFunctionRegister` 核句柄可能触发 `rtError=507028`，多变体核库需做按需加载或模块/进程隔离。
- **指令支持边界**：`vexp(bf16)` 在 `dav-3510` 上不可用（属其他代际特性），BF16 指数必须转 FP32 或走受控精度近似。

### 坑 19：标量 `PIPE_S` 读写 UB 同步竞争 & `__simd_vf__` 内标量读 UB `5×` 停顿
- **同步竞争**：`wait_flag(PIPE_V, PIPE_MTE3)` / `WaitFlag<MTE2_V>` **完全不阻塞标量 `PIPE_S` 读写 UB/SSBUF**！任何热/冷分支一旦通过 `PIPE_S` 读或写 UB，必须显式成对配齐 `PIPE_MTE2 <-> PIPE_S` 与 `PIPE_V <-> PIPE_S` 屏障；连续背靠背复用同一输入 UB 的 `MTE2 -> V -> MTE3` 函数末尾也必须同时配对 `V_MTE2`（不能只留 `MTE3_V`）。
- **`5.0×` 停顿杀手**：严禁在 `__simd_vf__` 热循环中直接解引用 `__ubuf__` 标量指针喂给 `vmuls / vaxpy`（即使 LLVM IR 零显式 barrier 也会引发 `5.0×` 流水停顿），一律改用 `LoadAlign<DIST_BRC_B32>` / `LoadAlign<DIST_BLK>` / `LoadAlign<DIST_E2B_B32>` 进向量寄存器。

### 坑 20：BiSheng `dav-3510` AVE / `__VEC_SCOPE__` 编译器陷阱清单（CANN 9.2）
1. **`__VEC_SCOPE__` 内 `if/else` 触发 `errcode 341`**：避免在 `__VEC_SCOPE__` 内写复杂控制流分支，拆为独立 `__aicore__ inline` 函数或拆分 scope；
2. **`vldus` 破坏循环携带 `__ubuf__` 指针**：不要把自增的 `__ubuf__` 指针跨循环携带喂给 `reg::Load` / `vldus`，改为维护标量 `int32_t inOff` 并每次传新鲜右值 `volUb + inOff`；
3. **`UnalignRegForStore` 共享单一 AR SPR 且惧怕 PHI 合并**：仅在无分支直通循环内局部声明并于块尾调用 `StoreUnAlignPost`，切勿交错多路未对齐写或跨 `if/else` PHI 节点复用；
4. **掩码向量指令默认对非活跃通道 ZEROING**：在用 `reg::Gather` + 局部 `outputMask` 做单 VReg 槽内归约时，严禁原地更新源寄存器（`reg::Add(src, src, peer, mask)` 会在首轮把高位活跃源通道清零！），必须累加到独立 `sum` 寄存器；且 64-lane Gather 前必须对尾索引做 UB 范围钳位或补零防止越界读；
5. **Cube 标量栈数组禁用动态栈选项**：含 Cube 标量栈数组的核切勿开启 `-mllvm -cce-dyn-kernel-stack-size=true`（会触发 AIC `errcode 271`）。

### 21. 基准测试清 L2 禁写脏行（Dirty-Write 伪造 `CACHE_MODE_DISABLE` 提速假象）
- 用写操作（如 `fill_()` 或 `add_(1.0)`）冲刷 128 MiB L2 会填满脏缓存行，引入 `2.5–3.0×` 写回干扰并人为惩罚 `CACHE_MODE_NORMAL`，伪造 `CACHE_MODE_DISABLE` 的虚假加速（实际总 I/O `< 96–160 MiB` 时禁用 L2 往往反向退化 `0.77–0.85×`）。
- **正解**：始终用**只读**大缓冲归约（如 `flush.sum()`，缓冲 `>= 160 MiB`）清 L2；且切勿在冷态下盲开 `NOTALLOC_CLEAN`（禁用 L2 写合并在 `dav-3510` 上仍可导致 `46–61%` 退化）。

### 22. 严禁在同一 `__global__` 核内混用 `AscendC::TPipe` 与 `AscendC::Simt::VF_CALL`（`errcode 341`）
- BiSheng `dav-3510` 在同一 `__global__` 核中同时看到 `TPipe` 运行时 UB 分配与 `Simt::VF_CALL` 时，会省略 `.ubuf` ELF 段并把 UB 指针无 `X11` 基址常量折叠，首条 `STS.b32` 立即触发硬件 `errcode 341`（VEC UB 访问越界）。
- **正解**：纯 SIMT/CCEC 路径使用独立静态 UB 布局或拆为独立核；在纯 AscendC 核中，将 `TPipe` 从 Kernel 类成员外提到 `__global__` 入口并以 `TPipe*` 传入，有助于常量传播并缩短 prologue 开销。

### 23. `AscendC::Reg::Cast` b16 掩码律与 `Add` 部分掩码 ZEROING 语义
- `AscendC::Reg::Cast<float, half/bfloat16_t, RegLayout::ONE>` 读取 **b16 奇数位掩码**；若误传 `CreateMask<float>()` 会静默清零所有奇数通道。须对 `Reg::Cast<float, half/bf16, ZERO/ONE>` 传 `CreateMask<DataT>()`（`pset_b16(ALL)`），对 float `Add` 与 `StoreAlign<DIST_INTLV_B32>` 传 `CreateMask<float>()`。
- 部分掩码 `Add(sum, sum, x, partial_mask)` 在 `dav-3510` 上具备 **ZEROING** 语义（未选通道归零）：须改用 `Select` + 全掩码，或在加载后将无效尾部预填 `0` / `-inf`。

### 24. `dav-3510` 32-VPR 溢出悬崖、8-MaskReg 池、VF RAW 冒险与 `OpCommand` 队列序
- **32-VPR 溢出悬崖**：切勿将廉价 1 周期的 `Duplicate`/`Arange` 常量提到行循环外（跨循环钉住 12–18 个 VPR 触发静默 UB 溢出，变慢 `1.7–2.9×`）；用嵌套 `{ ... }` 局部作用域将每阶段峰值活跃 VPR 压在 `<= 14–24`。
- **8-MaskReg 硬池限制**：禁止 `MaskReg` 数组别名，禁止在 `__VEC_SCOPE__` 嵌套循环中使用动态三元表达式 `(k==0)?dm0:dm2`（触发 `5×` 溢出或谓词损坏），避免向 `Muls()` 传右值 `MaskReg`。
- **VF 内 RAW 与主机入队**：避免 VF 内部 `UB Store -> DIST_BRC_B32` 同周期 RAW 冒险；从 PyTorch/`torch_npu` 启动自定义 AscendC 核必须包裹在 `at_npu::native::OpCommand::RunOpApi` 中，防止跨异步 TaskQueue 竞态。

### 25. `Fixpipe` `dualDstCtl=1` 满块高约束（`507015`）与 `copy_matrix_cc_to_ub` 量化模式限制（`errcode 169`）
- `Fixpipe` 启用 `dualDstCtl=1` 时，`fp.mSize` 必须传完整 tile 高度 `BM`（绝不可截断为 `validRows`），否则非对齐边界触发 `rtError 507015`。
- `copy_matrix_cc_to_ub`（直传 `L0C -> UB`）不支持 `QuantMode_t::QF322F32_PRE`（触发 `errcode 169 / subErrType 0x4`，仅 `L0C -> GM` 支持）；`L0C -> UB` FP32 路径必须改用 `QuantMode_t::NoQuant`。

### 26. 全消费者同步律：`MTE2_V` 不阻塞 `PIPE_S` 标量读 UB
- 异步 DMA 填充 UB 后，`wait_flag(PIPE_MTE2, PIPE_V)` 仅保证 `PIPE_V` 顺序，**绝不阻塞任何标量分支（`PIPE_S`）读同一块 UB**，会引发偶发数据竞态与逐位不一致。
- **正解**：凡有标量路径读取异步填充的 UB 缓冲，必须显式配对 `set_flag(PIPE_MTE2, PIPE_S)` + `wait_flag(PIPE_MTE2, PIPE_S)`。

### 27. 3D/4D-DMA `LOOP_SIZE` SPR 跨核残留导致 100% NPU 挂死
- `dav-c310` / `dav-3510` 的硬件特殊寄存器 `LOOP_SIZE_OUTTOUB` 与 `LOOP_SIZE_UBTOOUT` 在同流连续核之间**不会自动清零**，下游 2D DMA 核若直接继承非 2D 值会立即触发 100% NPU 挂死或静默越界读。
- **正解**：凡调用 `set_loop_size_outtoub/ubtoout` 设置非 2D 参数的核，**每条返回路径前**必须复位：`pipe_barrier(PIPE_ALL); set_loop_size_outtoub(0x200001ULL); set_loop_size_ubtoout(0x200001ULL);`，且 2D DMA 核入口应防御性初始化为 `0x200001ULL`。

### 28. `scatter_ubuf_to_gm` 硬件异常（`errcode 259`）与 Clean-L2 `RMode` / `WMode` 精确分级律
- `scatter_ubuf_to_gm` 在 `dav-3510` 上触发 `SU_ERROR_T0_0`（`errcode 259 / rtError=507035`），勿用于写回路径。
- **读缓存模式（`copy_gm_to_ubuf_align_v2` 第 9 参数 `rmode`）**：多核共享读输入**必须用 `rmode=0`**（误传 `rmode=4` 旁路 L2 致 `aiv_mte2_time` 暴涨 **`4.6×–7.6×`**）；但单次消费、永不复用的流式读输入须保留 `rmode=4`（强改 `rmode=0` 反而退化 `0.80–0.89×`）。
- **写缓存模式（Clean-L2 三级 `WMode` 律）**：仅在工作集 `<= 128 KiB` 时使用写回 `WMode=4`（超过 `128 KiB` 开 `WMode=4` 在干净 L2 下可退化达 **`2.09×`**）；`384 KiB .. 3.5 MiB` 用写分配；`>= 4 MiB` 用首驱逐/直写以防 L2 抖动。

### 29. `MIX(1,2)` 启动税、`FASTMEM`/`jumpcmp-opt` 冷态陷阱与 `-enable-misched=false` 误编译
- **`MIX(1,2)` 卸载盈亏线**：`MIX(1,2)` 较纯 AIV 存在 **`+0.865 µs`** 启动税（`2.352` vs `1.487 µs`）；当 Cube 卸载节省的 AIV 耗时 `< 0.5 µs` 时纯 AIV 严格更快，切勿用 `__mix__(1,2)` 做轻量拷贝（慢 `227–4800 ns`）。
- **超短冷态微架构陷阱**：避免在 `< 5 µs` 热核上误开 `FASTMEM`（`+30..104 ns`）、`jumpcmp-opt`（`+642 ns`）或做标量 GM 预读（`+36..340 ns`）。
- **BiSheng 控制流误编译**：在 `__simd_vf__` 含多循环运行期分支的核上切勿加 `-enable-misched=false`（可导致控制流误编译）。

### 30. `icache_preload > 5` 倒灌 32 KiB L1I、`__simd_vf__` 标量 UB 读停顿与超窄 2D `DataCopyPad` 争用
- **`icache_preload` 上限为 `5`（`20 KiB`）**：`dav-3510` 单核 L1I 容量为 `32 KiB`。对 `.text > 32 KiB` 的核若将 `icache_preload` 设到 `> 5`（如 `40–44 KiB`），后半段预取会直接逐出刚载入的热入口指令行，导致 I-cache miss 率显著飙升（如 `22.8% -> 33.8%`）与数微秒回退。
- **严禁在 `__simd_vf__` 内循环中做逐行标量 UB 读**：在 `dav-3510` 的 `__simd_vf__` 内循环读取标量 UB 数组元素（如 `arr[r]`）会引发约 `2×` 向量流水线停顿；务必将缩放因子/标量参数外提为 tile 共享寄存器参数。
- **超窄连续张量禁直接用 2D sub-32B `DataCopyPad`**：当多核（`16+` 核）并发读取行宽 `< 8` 元素的连续张量时，2D sub-32B `DataCopyPad` 会触发严重 MTE2 行争用；应改为单次 1D 连续 DMA 突发读入 UB，再用 `reg::Gather` 在片内解包至 32B 对齐步长。

---

### 坑 31：`__mix__(1,2)` 索引/等待管线静默错与流式 L2（`0x144` / 两段写回）边界

- **`__mix__(1,2)` `GRID_VEC` 索引与等待管线**：在 `__mix__(1,2)` 的 AIV 侧，`GetBlockIdx()` 已直接覆盖 `0..2*grid-1`（绝不可再乘 `2` 加子核号）；AIV 等待 AIC 信号必须使用 `CrossCoreWaitFlag<..., PIPE_V>`，使用 `PIPE_MTE2` 在 AIV 侧是静默 NO-OP。
- **大流式读写 L2 组合模式（`0x144` 与两段写回）及反例禁区**：
  - 对 `>= 16–32 MiB`、单次突发 `>= 256 B` 的连续流式读写，采用组合 L2 模式 `0x144`（`RMode=4` 读旁路 + `WMode=1` Evict-First 写）可提速 `18%–90%`；超大规模输出（`> 256 MiB` 且末维 `>= 128`）可用两段写回（前 `124 MiB` `WMode=1u` + 溢出段 `WMode=4u`）。
  - **严格禁区**：`4–100 MiB` 常规写回禁用 `WMode=1u`（回退 `0.60×–0.71×`）；`<= 128 KiB` 2D 跨步或多核小输出禁用 `WMode=4` / Fixpipe `cacheMode=4`（触发 RFO 回退 `0.81×–0.92×`）；共享或跨步读禁用 `RMode=4`（破坏 `128B/512B` 缓存行共享与硬件预取，回退 `14%–41%`）。
- **单缓存行 `dcci` 配合 `--cce-no-dcache-flush`**：关闭全局 DCache flush 时，可将标量缩放因子读取隐藏在冷 L2 矩阵 DMA 发射之后，并对可能被原地修改的标量显式执行单缓存行 `dcci`，既消除全局刷盘开销又确保数据一致性。

---

### 坑 32：BiSheng `__simd_vf__` 多循环错编、SIMT 8 KiB UB 偏移与编译旗标反例

- **`__simd_vf__` 多循环 `if/else` 触发 fall-through 错编（`errcode 341`）**：单个 `__simd_vf__` 内放置多循环条件分支可能触发编译器 fall-through 错编，应拆分为独立的 `__simd_vf__` 函数；SIMT 写回 UB 的 `STS.b16` 偏移不得超过 `8 KiB`。
- **编译旗标严格分域（勿全局套用）**：
  - 全局加 `-mllvm -cce-dyn-kernel-stack-size=false`（或盲目叠加 `--cce-no-dcache-flush`）会使短/中核回退 `10%–22%`。
  - 在含大量小核或多模板的混合 TU 上加 `-falign-functions=1024` 或 `-fno-jump-tables` 会引发冷 I-Cache 抖动回退 `6%–16%`（仅适用于精简纯 AIV 向量 TU；精简 AIV TU 移除 `-fno-jump-tables` 反而可提速 `8%–11%`）。
  - 同一模块内嵌 ELF 数量明显膨胀会改变 `rtDevBinaryRegister` 布局，给 `2–6 µs` 极短核带来 `15%–28%` 抖动，应通过独立 `.so` 隔离新快路径。

---

### 坑 33：致命 L2/DCache 静默坏数红线（`rmode=6u`、`--cce-no-dcache-flush` 冷路径、`WMode=1` 非对齐写）

- **严禁对调用方输入张量使用 `copy_gm_to_ubuf_align_v2(..., rmode=6u)`（致命静默坏数）**：`rmode=6u` 执行破坏性 L2 失效读（直接丢弃脏缓存行而不回写 HBM）。在干净 H2D 测试中看似全过，但一旦上游 NPU 算子或设备内拷贝使输入张量仍脏驻留在 L2 中，读取即静默损坏调用方数据；**所有外部输入张量必须改用 `rmode=4u`（`NOTALLOC_KEEP`）或 `0u`**。
- **`--cce-no-dcache-flush` 在标量 GM 冷分支上静默丢脏行**：该旗标仅可单独用于**纯 DMA 向量 TU**；用于 SIMT TU 会触发 `507035`，用于含稀有标量 `__gm__` 写回（如极端 tie/回退修复路径）的 AIV TU 会通过常规随机测试、却在冷分支上静默输出全零或旧值（核退出时不刷脏标量 D-Cache 行）。必须将纯 DMA TU 与标量写回/SIMT TU 物理拆分编译。
- **严禁对非 512B 对齐的 64B 写回使用 `WMode=1`（`38–194 µs` 一致性停顿）**：`WMode=1` 仅用于 `512B` 对齐大块写回，非对齐小块或零散尾块必须保持 `WMode=0`（L2 缓存写）；同理 `WMode=4` 禁用于非对齐不规则小元数据写回。

---

### 坑 34：同流混发 ACL/RT 启动污染与 SIMT-VF 禁用动态栈死锁

- **禁止在同一 Stream 内混发 ACL（`dav-3510`）与 RT（`dav-c310-vec`）内核**：同流混发两种启动引擎会引入 `+100–360 ns` 上下文切换惩罚，对 `< 5 µs` 极短核造成显著回退；同一算子快路径应统一启动引擎与目标架构。
- **含 `__simt_vf__` 的模块严禁开启 `-mllvm -cce-dyn-kernel-stack-size=false`**：该选项仅对 Zero-SIMT 核安全，用于任何包含 `__simt_vf__` 的编译单元会直接导致 NPU 设备挂死（hang）。
- **超短延迟核（`< 10 µs`）的 `< 4 KiB` 单页 `.o` 与 4B 对齐 `uint32_t*` MTE3**：热小核 `.o` 严格控制在 `4 KiB` 单页内可消除 `+65–180 ns` 冷 L1I 缺页；GM 偏移与长度满足 4B 对齐时优先用 `uint32_t*` MTE3 写回（避免逐字节写 `+150–350 ns` 惩罚，保留 `uint8_t*` 处理非对齐尾块）。

---

### 坑 35：`vlds` 非对齐 UB 行步长、`plt_b16(POST_UPDATE)` 覆写、跨 ISA 污染与 CANN 9.1 栈破坏

- **`vlds` 非对齐 UB 行步长（`rows >= 2`）触发 `507035 / errcode 340`**：多行向量载入必须保证 UB 行步长满足对齐约束；同时使用 `plt_b16(..., POST_UPDATE)` 后严禁继续复用被自增/覆写的原掩码变量，否则尾掩码清零引发 `inf` 或 `2×` 静默错数。
- **Pure-RT 同流混发 `dav-3510` 与 `dav-c310-vec` ELF 仍触发 `+60–360 ns` ISA 污染**：即使全部统一为 `rtKernelLaunch`，只要同一条 Stream 上交错运行两种目标 ISA 编译的 ELF，仍会污染后续未改动内核的启动耗时；同一 Stream 内所有编译单元须统一单一目标 ISA。
- **CANN 9.1.0 `ccec` 动态 `__ubuf__` 指针算术跨 `__simd_vf__` 触发编译期栈破坏（`exit 134`）**：旧版前端在跨 `__simd_vf__` 调用保留 `(__ubuf__ uint8_t*)base + dyn_off` 时会触发别名/DSE Pass 栈损坏；改用字面量基址做整型加法再强转 `uintptr_t(BASE + dyn_off)` 即可零开销规避（CANN 9.2.0 已修复）。

---

### 坑 36：SIMT `184 KiB` 动态 UB 上限、FP16 无缩放 2-Plane 副规范 FTZ 与手写 `PipeBarrier` 空操作

- **含 `__simt_vf__` 的核 `dynUBufSize` 硬上限为 `184 KiB`（超出报 `EE1017`）**：`__simt_vf__` 需预留 `~64 KiB` SIMT 栈 + `8 KiB` 静态 UB（仅纯 AVE 无 SIMT 核可用 `208–240 KiB`）；同时窄行（`1–2` 向量/行）UB Gather 应走纯 `PIPE_V` 多行 `asc_gather` 而非单行 `VLDI->VSTI`（防 `~18 cyc` RAW 停顿），且无 `>= 256 MiB` L2 多命中读表时禁用 `kStNotAllocCi`（防写带宽回退 `2.29×`）。
- **无缩放 FP16 `hi+lo` 2-Plane Cube 仿真在 `|x| < 0.125` 触发副规范 FTZ 精度崩溃**：IEEE FP16 仅 5-bit 指数（`min_normal = 6.1035e-5`），`|x| < 2^11 * min_normal = 0.125` 时低平面 `half(x - hi)` 会被 FTZ 直接清零，退化回 10-bit 精度；无缩放 2-Plane 仅适用于 BF16（8-bit 指数），FP16 必须采用动态 2 次幂缩放或精确回退路径。
- **自定义 Pure-CCE 封装中 `PipeBarrier<PIPE_MTE2/MTE3>()` 静默折叠为空操作**：若模板屏障仅特化了 `PIPE_ALL`/`PIPE_FIX`/`PIPE_M`，未特化管线会在零编译告警下变成 no-op，导致隐蔽 MTE2/MTE3 竞争与非确定性；所有管线枚举必须显式映射并以 `static_assert` 兜底。

---

### 坑 37：MTE3 `WMode=1` 非 128B 对齐硬件挂死与 `VF0 @ 0x0800` L1I 组冲突

- **严禁对非 128B 对齐的地址或字节长度发射 `WMode=1` MTE3 写回（硬件挂死）**：在质数/奇数尺寸尾块上，只要目标地址或突发长度不满足 128B 对齐，发射 `WMode=1` 会直接导致 MTE3 硬件挂死；必须用 `(((uintptr_t)dst | len_b) & 127u) == 0u` 严格守卫，非对齐尾块回退 `WMode=0`。
- **单入口多循环 VF 核避开 `VF0 @ 0x0800` L1I 冲突 & `< 3 µs` 微核慎用显式 `DCCI`**：将 `VF0` 错开 `0x0800` 偏移可消除 L1I 组冲突；对 `< 3 µs` 纯 DMA 微核，用显式 `DCCI` 替代 `--cce-no-dcache-flush` 会带来显著延迟退化；同时中等行数归约避免盲目跨多簇边界拉大 `blks`（如 `32 → 64` 触发扇出崖）。

---

### 坑 38：256B `vscatter` 128B 半拍 First-Lane-Wins 仲裁与背靠背 UB 写乱序

- **256B `vscatter` 在重复索引覆写（LWW）下存在双重静默错数陷阱**：在 `dav-c310-vec` 上，256B `vscatter` 按两个 128B 半拍执行，半拍内同地址冲突采用 **First-Lane-Wins** 仲裁（而非高 lane 覆盖低 lane），且背靠背发射的多条 `vscatter` 可能在 UB 写队列中乱序。
- **零停顿精确 LWW 解法**：当目标地址可能存在重复索引（尤其块宽超过单 128B 拍：`> 128` 个 16b 元素或 `> 64` 个 32b 元素）且语义为覆盖写（LWW）时，采用 **半拍 XOR rank 反转 + 单 `vscatter` 子步循环** 即可实现 100% 精确 LWW 且零 `VST_VST` 屏障开销（若索引严格无重复或做可交换归约则无需反转）。
- *(注：与坑 33 `rmode=6u` 同源，高层枚举 `asc_load_l2_cache_mode::NOTALLOC_DROP` (`lmode=6`) 同样会在不回写 HBM 的情况下直接丢弃脏 L2 输入行，外部输入张量一律改用 `NOTALLOC_KEEP` (`lmode=4`)。)*

---

### 坑 39：冷 L2 下 `dav-3510 (0x9a0000)` `.ascend.meta` 税、Warm-L2 Pure-RT 幻觉、14 核轮转混叠与 `ffts_cross_core_sync > 62` 死锁

- **`< 2 µs` 微核在冷 L2 ACL 环境下忌切 `bisheng --npu-arch=dav-3510 (0x9a0000)` 且严禁同进程混用 ACL/RT 或 `PF=0/1`**：
  - 在每步 `>= 192 MiB` ACL 冷 L2 冲刷下，`dav-3510`（`0x9a0000`）因 `.ascend.meta` 派发比 `ccec`（`0x990000`）+ 统一 ACL HostArgs（CANN `>= 9.2` 用 `PF=1`，`< 9.2` 用 `PF=0`）多出 `+200–428 ns` 启动税；同进程混用 Pure-RT 与 ACL 或混用 `PF=0/1` 会在 CANN 9.2.0 上触发 `25–650 µs` 切换毛刺。
  - **Warm-L2 幻觉警示**：Pure-RT + L2 分配提示（`l0s1`）在小形状 Warm-L2 下常显得更快，但在真实 `>= 192 MiB` 冷 L2 下反而输给统一 ACL + `NOTALLOC_KEEP`/`NOTALLOC_CLEAN`（`l4s4`），必须以真冷 L2 ABBA 裁决。
- **1-Block AIV 微核 14 核硬件环轮转测量混叠**：
  - 单块（`1-block`）AIV 微核在硬件上按 **14 核环**（`7` 快核 + `7` 慢核，`~0.125 µs` NoC 跳数差）轮转派发；若评测重复次数不是 `14` 的整数倍会产生系统性偏差，单块微基准应固定 `reps = 14 * k`（`warm = 0`）。
- **`>= 64`-AIV 芯片上 `ffts_cross_core_sync` 严格封顶 `<= 62` 块 & `vlds` 扩宽禁 `UNPK_B32`**：
  - 即使在 `64V`/`72V` 芯片上，使用 `ffts_cross_core_sync` 的网格也**严禁超过 `64` 块**（实测触发 `507014/507034` 硬件死锁，安全上限为 `62` 块）。
  - FP16→FP32 的 `vlds` 扩宽**严禁使用 `UNPK_B32`**，必须改用 `UNPK_B16` + `vcvt PART_EVEN MODE_ZEROING`。

---

### 坑 40：`cp312` `torch_npu` 旧 `acl_rt.h` 遮蔽、无 DCCI 双峰抖动、Pure-AIC 标量 `dcci+dsb` 与 `300+ KiB` 胖包污染

- **`cp312` 双 ABI 构建 Unified ACL HostArgs 遭遇 `torch_npu` 捆绑旧 `acl_rt.h` 头文件遮蔽**：
  - 在 `cp312` 下调用 `aclrtLaunchKernelWithHostArgs` 时，若编译选项把 `torch_npu` include 目录排在 CANN 之前，或在源码中先 `#include <torch/...>` 再 `#include <acl/acl.h>`，会被 `torch_npu` 捆绑的旧版 `acl_rt.h` 遮蔽导致编译/链接失败；必须保证 **CANN include 路径优先且 `#include <acl/acl.h>` 置于一切 `torch`/`torch_npu` 头文件之前**。
- **短/中 Cube/MIX 核禁用 DCCI 触发双峰 State-B 毛刺 & Pure-AIC 标量 `GM+dcci+dsb` 慢 `~50×`**：
  - 对部分短/中 Cube/MIX 核，开启 `--cce-no-dcache-flush` 会引入 `0.5–0.9 µs` 双峰 State-B 停顿，恢复默认异步 DCCI 即可消除；同时每通道 scale 打包严禁用 Pure-AIC 标量 `GM + dcci + dsb`（`~46 ns/elem` BIU 串行化）替代 `__mix__(1,2)` AIV SIMD（慢约 `50×`）。
- **精确 FP32 SiLU 勿尝试 `vrec`/`vrsqrt` & 严禁向 `300+ KiB` 胖包追加 `< 5 µs` 短核**：
  - `dav-3510` 缺少精确 FP32 SiLU 所需的 `vrec`/`vrsqrt` 指令，应使用 2 级 `VLOOPV2_V310` 软件流水隐藏 `VEXP.f32`（15 指令）与 `VDIV.f32`（13 指令）延迟，勿退化为 FP16 SFU。
  - 严禁把 `< 5 µs` 短核追加进 `300+ KiB` 大 `.so` 胖包（会给同包兄弟核带来 `+0.08–0.23 µs` 冷 L1I 回退），应隔离到独立 `< 32 KiB` Page-0 `.so`。
