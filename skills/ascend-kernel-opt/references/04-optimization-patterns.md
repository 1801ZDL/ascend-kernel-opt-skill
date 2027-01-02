# 04. Ascend 950PR 八大已验证核心优化范式（附代码骨架）

> 以下 8 个范式均在 Ascend 950PR (`dav-3510`) 实机上反复验证并产出大幅加速（`1.3× ~ 17×`），覆盖 CC（纯 Cube）、CV（Cube+Vector 异构）与 VV（纯 Vector/SIMT）全类型算子。新算子可直接对号入座，避开上百版试错。

---

## 范式 1：FP16/BF16-Pair 残差拆分 Cube（解锁 FP32 矩阵乘 `5.3×–8×` 算力）

### 适用场景
- **Compute-Bound 的 FP32 矩阵乘 / 卷积**（如 `LinearCrossEntropy`、`LSTM`、`Conv3D`、高维投影 `iHC`）。
- **不适用场景**：Vector 逐元素运算（Vector 上 FP16 仅比 FP32 快 `2×`，拆分反而更慢）或 Memory-Bound 小算子。

### 核心数学与硬件原理
950PR 上 FP16/BF16 Cube 峰值（`432.54 TFLOPS`）是原生 FP32 Cube（`27.03 TFLOPS`）的 **16 倍**，且 FP16/BF16 Cube 的累加器（L0C）本身就是 **FP32**！
把 FP32 矩阵拆成高位半精度 + 低位残差半精度：
- **仅拆单侧（如权重 `W` 是 FP32、输入 `X` 已是 BF16）**：
  $$W = W_{\text{hi}} + W_{\text{lo}}, \qquad W_{\text{hi}} = \text{bf16}(W),\quad W_{\text{lo}} = \text{bf16}(W - \text{fp32}(W_{\text{hi}}))$$
  将 `W_hi` 和 `W_lo` 沿 `N` 维拼成 `[2·N, K]`，只需 **1 次 Cube GEMM** 即可在 FP32 累加器里得到近似全 FP32 精度的 `X @ W_hi^T + X @ W_lo^T`（2× 矩阵规模换 16× 吞吐 → **净收益 ~8×**）！
- **双侧均 FP32（`A, B` 都是 FP32）**：
  $$A B \approx A_{\text{hi}} B_{\text{hi}} + A_{\text{hi}} B_{\text{lo}} + A_{\text{lo}} B_{\text{hi}}$$
  省略二次微小项 $A_{\text{lo}} B_{\text{lo}}$（`< 1e-6`），3 次 FP16 Cube 换 16× 吞吐 → **净收益 ~5.3×**！
- **安全护栏（宽指数回退）**：FP16 动态范围有限（最大 `65504`，最小正规数 `~6.1e-5`），在 pack 阶段顺手统计每行/每块 `absmax`，若检测到超大/超小宽指数样本（如 `absmax > 1e4` 或指数跨度过大），自动平滑回退到原生 FP32 路径保证 100% 精度！

> 完整代码骨架见 [examples/fp16_pair_cube_matmul.cpp](../examples/fp16_pair_cube_matmul.cpp)。

---

## 范式 2：AVE SIMD 寄存器级融合（`AscendC::Reg` 消除 UB 反复往返）

### 适用场景
- 几乎所有 **AIV（Vector 核）热循环**（Post 更新、RMSNorm、Softmax、SwiGLU、Quant、激活门控）。

### 为什么传统 AscendC 向量 API 慢？
传统 `Cast(ub_f32, ub_bf16)` → `Axpy(ub_f32, ...)` → `Cast(ub_bf16, ub_f32)` → `Mul(ub_sq, ...)` 每一步都要把整块 14–28 KB 张量**写回 UB 再读出来**，既挤占 256 KB UB 空间，又打满 UB 读写端口。

### 核心做法（`__simd_vf__` + `AscendC::Reg`）
1. 用 `Reg::LoadAlign<bfloat16_t, DIST_UNPACK_B16>` 把 64 个 BF16 直接解包进向量寄存器；
2. 寄存器内连做 `Reg::Cast<float, bfloat16_t, BF16_TO_F32>` → `Reg::Axpy` → `Reg::Cast<bfloat16_t, float, F32_TO_BF16>` → `Reg::Mula`（累积平方和）；
3. 用 `Reg::StoreAlign<bfloat16_t, DIST_PACK_B32>` 一次性打包写回 UB。
4. **零 `V_S` 停顿广播**：RMSNorm / Softmax 中用 `Reg::ReduceSum` → `Sqrt/Div` → **`Reg::Duplicate(vInvRms, invRms, all)`** 在 `PIPE_V` 内部把 0 号槽标量直接广播到全部 64 lane，**全程零 `V_S` 流水排空**！

**实测收益**：在 iHC 算子上把 `aiv_vec_ratio` 从 `0.532` 压至 `0.293`，并省下 56 KB UB 用于双缓冲！
> 完整代码骨架见 [examples/ave_simd_register_fusion.cpp](../examples/ave_simd_register_fusion.cpp)。

---

## 范式 3：6 指令精确 BF16 `tanh` / Soft-Clamp + 双流交错 ILP

### 适用场景
- 输出落回 `bfloat16`（7-bit 尾数，1 ULP = `2^-7 ≈ 0.0078`）的 `limit * tanh(x / limit)` 软截断或 `tanh/sigmoid` 激活。

### 问题与突破
通用 FP32 0.5-ULP `tanh` 通常写成「`Exp(-2|u|)` 分支 + 9 次泰勒多项式分支 + `And/Xor/Compare/Select`」，高达 **25 条向量指令**，在 Prefill 上直接把算子打成 `aiv_vec_ratio = 0.771` 的纯算力瓶颈！
改为单分支恒等式：
$$\text{limit} \cdot \tanh\!\left(\frac{x}{\text{limit}}\right) = \text{limit} + \frac{-2\cdot \text{limit}}{\exp\!\left(\min(2x/\text{limit},\; 18.0)\right) + 1}$$
- **仅 6 条向量指令**（`Muls` → `Mins(18)` → `Exp` → `Adds(1)` → `Div(-2*limit, e)` → `Adds(limit)`）；
- 在全部 **65,536 个 BF16 取值** 上对照 FP64 穷举验证：**0 个超差值**（`max_abs < 1e-6`）；
- **双流交错（2-Stream Interleaving）**：同一份 `x` 加载转换 1 次服务 2 条流，交错发射 `Exp(e0)/Exp(e1)` 和 `Div(e0)/Div(e1)` 隐藏超越函数延迟，同时把 `MTE3` 写突发从 `14 KB` 翻倍到 **`28 KB` 连续乒乓写回**！
- **实测收益**：iHC `clamp=8.0` `prefill_16k` 从 `3067 µs` 直降至 **`2217 µs`（`-28%`，相对 Eager `17.38×`）**！（注意：`fp32` 输出路径仍保留完整 0.5-ULP 双分支 `tanh`。）

---

## 范式 4：三阶段波次流水 + L2 容量精确锁定（128 MiB L2 红利）

### 适用场景
- 中大 Prefill 异构融合算子（如 `Post -> AIC GEMM -> Collapse/Norm` 或 `Producer -> Cube -> Consumer`）。

### 核心要点
1. **核对齐波次大小（`waveSize`）**：将 `waveSize` 对齐到物理 AIV 核数的整数倍（950PR 56 AIV 取 `8 × 56 = 448`；950DT 64 AIV 取 `7 × 64 = 448`），实现 100% 核负载均衡。
2. **三阶段活数据严格锁在 `~75–96 MiB < 128 MiB L2`**：
   - 第 `step` 波：`AIV Collapse(k-2) + AIV Post(k)` **并行于** `AIC Gemm(k-1)`；
   - 此时 L2 中同时活跃 3 个波次的中间张量（`3 × 25 MB = 75 MB < 128 MB`），中间大张量 `next_residual` 写后即被 AIC 与 Collapse 从 L2 直接命中，避免回落 HBM！
3. **双 Bank `mix_ws` + 大 `mTile=64, kSplits=4`**：
   - 将 AIC 的 `mTile` 从 `16` 放大到 `64`（`fn_hilo` 读取次数直接砍 **4×**，`aic_mte2_ratio` 从 `0.613 → 0.302`），同时开 `kSplits = 4`（配对 2 个 ping-pong `mix_ws` bank）保证 28/32 个 AIC 核 100% 满载！
4. **常驻参数区（`dynUBufSize = 240 KB`）**：
   - 将 `norm_weight`、`scale`、`base` 等全局小参数在波次循环**之前**加载并常驻在 UB 高地址段（如 `208..237 KB`），消除每波次 `64×` 重复加载与类型转换。

---

## 范式 5：小 Shape 弃 Cube 改纯 AIV 2D UB 常驻（`Decode2D`）

### 适用场景
- Decode 阶段或小 Batch（`T ≤ 48`）、`OI` 低、存在多次跨核同步或碎块读写的融合算子。

### 核心发现与设计
- 在 950PR 上，1D 按特征维 `H` 切 56 核（如 `H=7168 / 56 = 128` 元素 = **`256 B`** 跨步读）会导致 HBM 突发严重退化（仅 `~145 GB/s`）！
- 改为 **纯 `KERNEL_TYPE_AIV_ONLY` + 二维 `(tGroups × hSplits)` 切分**：
  - `T = 16`（56 AIV）：选 **`4 × 14`**（每核连续 `width = 512` 元素 = **`1 KB` 突发**，100% 56 核满载）；
  - `T = 32`（56 AIV）：选 **`8 × 7`**（每核连续 `width = 1024` 元素 = **`2 KB` 突发**，100% 56 核满载）；
  - 950DT（64 AIV）自动选 **`4 × 16` / `8 × 8`**。
- **中间张量全程驻留 UB 跨 `SyncAll<true>()`**：`next_residual` 留在 UB `0..128 KB`，`outF32` 留在 UB `128..192 KB`，**零 AIC 启动、零权重打包、零中间张量 GM 重读**！
- **实测收益**：iHC `decode_16` 从 `28.76 → 13.76 µs`（**`2.09×`**），`decode_32` 从 `27.28 → 18.23 µs`（**`1.50×`**）。

---

## 范式 6：尾波拆流均衡（Stream-Balanced Split）与多波隐藏

### 适用场景
- 中小 Batch（如 `T = 64` 或 `T = 128` 落在 `56 AIV` 上非整除），导致最慢的少数核比平均核多做 1 倍工作。

### 核心做法
- **`T = 64`（`56 AIV`）**：原本 8 核做 2 token（8 条流）、48 核做 1 token（4 条流）；改为按 `T × n = 256` 条流均分给 56 核 → 每核最多 **5 条流**（最慢核立减 37.5%），局部 `sum_sq` 按 **32B 对齐步长（8 float）** 写出彻底杜绝跨核缓存行覆写！
- **`T = 128`**：拆成 **2 波 `wave = 64`** 重叠流水，把 AIC GEMM 完全藏进 AIV Post/Collapse 背后。

---

## 范式 7：SIMT Warp 级路由与成对异步 Gather（稀疏/哈希/查表算子）

### 适用场景
- `EmbeddingHashTableLookupOrInsert`、`CategoricalEmbeddingBag` 等随机访存、空槽竞争或变长稀疏查表算子。

### 核心要点
1. **片上 Warp 级前缀最小下标归约**：先在单核/Warp 内合并同槽竞争，再发全局 `ATOM.G.MIN`，避免海量线程打爆同一个全局原子地址；单核内融通「路由 → 确定性 Knuth 初始化 → 搬运写回」消除多 kernel launch。
2. **先压紧有效索引 + 双缓冲成对异步 DMA**：在 UB 内提前过滤 `padding_idx` / 无效键，把零散随机 `Gather` 组织成双缓冲成对异步 `MTE2`，让 Gather 等待时间与 `PIPE_V` 累加完全重叠（`CatBag` 隐藏集宽表提速 **`1.53×–2.02×`**）。

---

## 范式 8：分段并行前缀归约 + 状态寄存器锁死（递推/扫描算子）

### 适用场景
- `SelectiveScan`（Mamba SSM）、`Cumsum/Cummin` 等表面时间步串行、但递推运算满足结合律的算子。

### 核心要点
1. **绝不物化高维状态张量**：把 `N = 16` 维隐状态死死锁在向量寄存器中，每个时间步就地更新并立刻缩约输出，避免访存膨胀 `16×`。
2. **Chunked Blelloch 并行前缀扫描**：仿射递推 $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\; a_2 b_1 + b_2)$ 满足结合律！将长序列 `L` 切分给全部 64 个 AIV 核并行扫描，仅对每个 chunk 末尾极小的 `(prod_dA, end_h)` 做跨核前缀合并再回传修补，彻底打破串行锁死。

---

## 范式 9：超 L2 容量（`> 128 MiB`）全局两阶段零别名 L2 切分

### 适用场景
- 输入/输出总流量超过 `128 MiB` 物理 L2 容量的大型流式 AIV 算子（如大张量逐元素激活、归一化、类型转换）。

### 核心做法
1. **满 UB 双缓冲 + 错峰起步**：开启 `dynUBufSize = 240 KB`，采用 `60 KB × 4` 双缓冲块，配合 `(pid * 7) % my_tiles` 起始错峰打破多核 Bank 同步冲突。
2. **全局两阶段 L2 提示（避免单核半切导致的 L2 Set 别名）**：
   - **Phase 0**：全部活跃核协作处理前半段 `[0, 128 MiB)`，写回采用 `TStoreL2Hint=1`（`NormalLastVictim`），充分利用整块 128 MiB L2 吸收写聚合；
   - **Phase 1**：全部活跃核协作处理溢出段 `[128 MiB, N)`，写回切换为 `TStoreL2Hint=4`（`NotAllocClean` / `CACHE_MODE_DISABLE`），避免写分配驱逐热行。
3. **禁忌**：严禁使用 `TStoreL2Hint=2`（`NormalPersistent`，稳定倒退 `+41 µs`）或对每个核各自切半（触发 L2 set aliasing）。实测可将 256 MB 流式逐元素核逼近纯 HBM DMA 下限的 **`99%+`**。

---

## 范式 10：多 SKU 核数自适应裁核 + `MTE2 || MTE3` 重叠下界定量诊断

### 适用场景
- 同一份纯源码需要在多档核数 SKU（如 `56 AIV @ 1.65 GHz`、`64 AIV @ 1.65 GHz`、`72 AIV @ 1.80 GHz`）上同时维持最优性能，或排查看似 MTE2 占满的短流水算子。

### 核心要点
1. **小中 Shape 广播/同步裁核法则**：对小中规模且含 `SyncAll` + 共享 L2 广播读的核，**切忌无脑把 `blockDim` 设成全部 `64/72` 核**——按真实有效工作块上限裁核（如 `<= 56` 或工作量匹配核数），防止多余闲置核放大跨 Die `SyncAll` 延迟与 L2 广播争用。
2. **定量计算 `MTE2 || MTE3` 重叠下界**：在 `msprof op` 对齐同一核函数符号与 block 后，逐核计算：
   $$\text{Overlap}_{\text{lb}} = \frac{\max\!\left(0,\; T_{\text{MTE2}} + T_{\text{MTE3}} - T_{\text{AIV}}\right)}{\min\!\left(T_{\text{MTE2}},\; T_{\text{MTE3}}\right)}$$
   （分母为零时单独标记，跨核取中位数）。当短流水中位重叠下界已达 `> 95%` 时，继续堆缓冲槽位收益极低，应立刻把优化重心转向**缩小读取跨度、合并连续 DMA 突发长度与消除无效搬运字节**。

---

## 范式 11：短时/不规则纯 AIV（VV）核蓝图（单页 Pure-CCE + 多 Flag FFTS 接力 + Early Handoff）

### 适用场景
- `dav-3510` 冷 L2 环境下运行时间处于 `1–60 µs` 的不规则、排序、筛选或同步密集型纯 AIV（VV）算子，当框架封装（`TPipe/SyncAll` `> 2 µs`）或 `.text > 32 KiB` L1I 缺失主导时延时采用（不适用于 `> 300 µs` 的稠密 Cube/AIC 算子）。

### 核心要点
1. **单页 Pure-CCE 剥壳 + 非单调裁核**：将高频热核拆成 `4–20 KiB` 紧致纯 CCE 核函数与静态 UB 偏移布局，消除框架启动与冷 L2 指令缺失；多核阶段按有效并发上限非单调裁核（如在 `64c/72c` SKU 上封顶 `<= 56c`），避免多余核拉长跨核同步与 L2 广播。
2. **多 Flag 硬件 FFTS 非阻塞接力 + Early Handoff**：以多组硬件 FFTS 跨核同步 Flag（`~0.15 µs`）替代全局软件 `SyncAll`（`1.5–2.5 µs`）；主核完成前段状态发布后立即向工作核 Early Handoff，让从核并行过滤后段数据，打破串行临界路径。
3. **无标量回读的向量压缩与投机闭合**：在向量域内完成双缓冲 DMA/VF 重叠与硬件压缩（`vsqz/vstur`），配合低深度投机向量闭合消除 `V -> S` 回读停顿；切忌在输入缺乏主序空间局部性时强行通过 `MIX(1,2)` 卸载粗筛到 Cube（节省不足以抵消 `+0.865 µs` 启动税与 `>= 3 µs` AIC-AIV L2 往返）。

---

## 范式 12：随机 Gather 的 `MTE2 + SIMT` 双引擎混发与 `3×INT8` 高精度矩阵仿真

### 适用场景
- **随机非连续 GM Gather**：`msprof` 显示 `aiv_vec_ratio ~99%`（SIMT LSU 饱和）而 `PIPE_MTE2 < 1%` 严重闲置的场景。
- **FP32 精度敏感的大矩阵乘**：单次 FP16 误差证书不通过、但又希望逼近 `2× FP16` Cube 峰值的宽内维矩阵乘。

### 核心要点
1. **`MTE2 + SIMT` 双引擎按比例分片**：当行宽满足 32B 对齐（如 `128B / 256B` 行）时，将同一 tile 拆为 `MTE2 DataCopy` 搬运行（约 `7/16` 至 `9/16`）与 `SIMT Float4` gather 行并行发射，同时将顺序索引与标志位分别卸载到双缓冲 `MTE2` 与 `MTE3`，使 `PIPE_V` 与 `PIPE_MTE2` 同时饱和至 `> 92%`（典型加速 `1.5×`）。
2. **`3×INT8 MMAD` 15–16 bit FP32 仿真**：将操作数拆为高低 8-bit 两段，在双 L0C int32 累加器上执行 `c_hh = W_hi * X_hi` 与 `c_cross = W_hi * X_lo + W_lo * X_hi` 三次 INT8 `MMAD`，配合外提的 tile 共享缩放因子及严格的 `|raw| <= 127.49 * s` / 离群值（`amax <= 8 * rms`）回退守卫，在保证高精度与安全回退的前提下获得近 `1.5×` 吞吐增益。

---

## 模式 13：1024 线程 L1-Cacheable SIMT（`MLP=4`）与片内 `vgather2` 单突发 NZ 打包

- **高随机性小粒度（`32–64 B`）多角点 Gather — 优先 L1-Cacheable SIMT `2 elem/thread`**：
  - 将原先 L1 `NON_CACHEABLE` 的 512 线程路径升级为 **1024 线程 L1-Cacheable `2 elem/thread` SIMT**，并在连续 4 路标量/向量加载间插入编译器内存屏障以强制生成背靠背 `LDG`（`MLP=4`、零寄存器溢出）。
  - **边界**：对 8 角点随机 `32–64 B` 采样，SIMT 单点延迟显著优于 MTE2 拆分（约 `7×` 差距）；同时避免 `128-bit` 宽载入（指令数膨胀且使非合并缓存行事务翻倍）。
- **片内 `vgather2` 单突发 NZ 打包 + 4-CO1 双矩阵 Ping-Pong**：
  - 避免大量碎裂的 32B Fractal-NZ 写回，改为先在 UB 内用 `vgather2` 完成 NZ 重排再单次连续突发写回；在多阶段 Cube+Vector 流水线中交错使用 4 槽 `CO1` 双矩阵 Ping-Pong 与零额外分配的 GM NZ 重载，可有效隐藏 AIC/AIV 同步延迟。
- **独立精简 `.so` 隔离快路径**：将特化短核/快路径编入独立共享库，保持主模块已有 ELF 镜像 100% 逐字节零漂移，避免向大模板 TU 追加实例导致冷 L1 I-Cache 抖动或 `rtDevBinaryRegister` 布局偏移。

---

## 模式 14：VV 纯向量算子「下沉 Pure-CCE vs 留守高层框架」6 条体检表与超 196 MiB 混合 L2 策略

- **6 条下沉体检表（命中任意 `2–3` 条即应从 AscendC 下沉至 Pure-CCE）**：
  1. 总耗时 `1–50 µs`（框架启动/收尾税占 `10%–50%`）；
  2. 冷 L2 且 `.text > 32 KiB` 触发高 `aiv_icache_miss_rate`；
  3. 需高频跨核接力（硬件 FFTS `~0.15 µs` 替代软件 `SyncAll ~2 µs`）；
  4. 异构子核需独立静态 UB 布局榨干 `248–256 KiB`；
  5. 强依赖 `vsqz+vstur` / `WMODE=4` / `UST0/SPR_AR` 或活跃向量寄存器压至 `<= 24`；
  6. 高层框架持续平台期且非计算税占半。
  - **豁免准则**：耗时 `数百 µs ~ 数 ms` 的常规密集向量算子框架税 `< 1%`，留在 AscendC 或 TileLang + `SimdVF` 即可达到 `95%+` 硬件上限，无需徒增手写 UB/屏障维护成本。
- **超 `196 MiB` 巨型输出混合 L2 写回（前段 `w_pol=0` + 尾段 `w_pol=4`）与精确 `r_pol=4` 边界**：
  - 当输出工作集 `> 196 MiB` 时，全局 `w_pol=4`（`NOTALLOC_CLEAN`）反而回退 `9%–28%`；应采用前段 `w_pol=0` 分配、尾段切 `w_pol=4` 旁路的混合写回。
  - `r_pol=4` 读旁路仅在 `total_bytes >= 16–32 MiB` 或 `(cols * elem_bytes) % 128 == 0 && total_bytes >= 512 KiB` 时启用；在 `<= 16 MiB` 非 128B 对齐张量上开启会因丢失边界缓存行复用而回退 `3%–15%`。

---

## 模式 15：向量双发射调度、标量 `END @ 0x*fc` 零缝隙预取与 `WMode=1` 双工作集区间

- **按模块开启 `-mllvm -cce-aicore-vec-misched=1` + `VLOOP <= 512` 指令**：
  - 默认 `vec-misched=2` 会聚拢同类向量指令破坏 1:1 双发射交替；对已手工交错且活跃累加器 `>= 3`、单 `VLOOP <= 512` 指令（适配 `2 KiB` VF loop buffer）的 Pure-CCE 向量模块单独启用 `-mllvm -cce-aicore-vec-misched=1`，可降低向量周期 `8%–20%`（简单单行小核勿全局开启，单 `VLOOP` 严禁超 512 指令）。
- **尾部冷 NOP 钉住标量 `END @ 0x*fc`（`dNOP=0B`）消除短核 I-Cache 预取悬崖**：
  - 对 `.text < 10 KiB`、耗时 `< 8 µs` 的 Pure-CCE 短核，标量 `END` 与首个 VF 头（`0x*00 SEND / 0x*08 VF0`）之间的死 NOP 缝隙会破坏下一块 I-Cache 预取，使 `icache_miss_rate` 飙升 `5×`（`~2% → 11–13%`）；在核尾部永不执行的冷分支放入对齐 NOP 将标量 `END` 精准钉在 `0x*fc`（`0B` 缝隙），可零热路径代价省去 `0.2–1.1 µs`（严禁放在核顶部早退路径以免把热循环顶出 Page-0）。
- **MTE3 `WMode=1`（`NORMAL_LAST_VICTIM`）双有效工作集区间**：
  - 仅在 **`In+Out >= 160 MiB`**（配流式输入 `RMode=4`）或 **`[512 KiB, 8.5 MiB]`** 两个区间开启 `WMode=1`；中间 `(8.5 MiB, 160 MiB)` L2 复用窗口及 `<= 256 KiB` 极小输出严格禁用（避免挤出可复用输入行或触发非对齐小写回退）。

---

## 模式 16：UB 冲突归约消除（4 行寄存器前递 / 2 轮 SIMT 锦标赛选举）与无循环标量入口 `cold` 瘦身

- **UB 驻留 `vscatter` 更新/归约：4 行顺序寄存器前递（减少 `75%` `VST_VLD` 屏障）**：
  - 当 UB 内 `vscatter` 归约循环受限于每步 `mem_bar(VST_VLD)`（`u_rows >= 4`）时，展开 4 行并在寄存器内完成同索引冲突前递，可消除 `75%` 屏障停顿（最高提速 `2.37×`）。
- **宽行索引归约（`<= 176 KiB` SIMT UB）：2 轮 SIMT 锦标赛 Owner 选举替代 UB `atomicAdd`**：
  - 当宽行索引归约触及 UB `atomicAdd` 吞吐天花板时，用 2 轮无原子 SIMT 锦标赛选出每索引 Owner 并归约，可突破原子瓶颈（典型加速 `~1.62×`）。
- **无循环标量入口标记 `__attribute__((cold))` 将 `HotVf` 拉回 Page-0**：
  - 对 `< 10 µs` 短核，将无循环标量入口桩标记 `__attribute__((cold))` 可把 `HotVf` 前移 `1.8–3.5 KiB` 落入 Page-0；**严禁**对含热点循环的标量 `main` 加 `cold`（会触发 LLVM `-Os` 循环退化）。

---

## 模式 17：短核纯 `__cube__` Page-0 救援、精确 `K` 约数预取与单缓冲 SIMT 大瓦片

- **短 `K` / `~10 µs` 矩阵核改纯 `__cube__` Dual-L0C + 精确 `K` 约数步长**：
  - 对 `~10 µs` 或短 `K`（`K <= 512..1024`）的标量缩放/小 `M` 矩阵计算，将其从 `__mix__(1,2)` 迁移至 `< 22 KiB` 纯 `__cube__`（Dual-L0C）Page-0 核，可消除 `0.8–3.5 µs` AIV 启动与跨核同步底噪。
  - Cube `K` 步长须匹配 `K` 的**精确约数**（例如 `K=288` 取 `step=96` 而非 `step=128` 留下 `K=32` 极短尾步），避免尾步暴露跨面板 `LoadData` 延迟；对非对齐空间步长的 Fixpipe 输出，经 `L0C -> UB -> AIV copy_ubuf_to_gm_align_v2` 流水写回比直接 Fixpipe 写 GM 节省 `3–7 µs`。
- **SIMT 高占比（`vec/simt > 0.85`）且低写回（`mte3 < 0.08`）：单缓冲输出换 `3×–5×` 大瓦片**：
  - 当 `PipeUtilization` 显示 `vec/simt > 0.85`、`mte3 < 0.08` 且单核瓦片数 `> 4` 时，取消输出 UB 双缓冲（省出 `40–66 KiB`）并在 `<= 180 KiB` SIMT UB 预算内将瓦片批量扩大 `3×–5×`（以 `MTE3_V` 同步），可显著摊薄每瓦片 `PipeBarrier` 与 `VF_CALL` 开销，且不引入额外 `.so` 启动表膨胀。
- **从 `> 64 KiB` 单体库剥离 `< 20 KiB` 零溢出（`[X30]=0`）Page-0 热核 & `K <= 128` 去 `SyncAll`**：
  - 将 `< 25 µs` 热路径从 `> 64 KiB` 多变体单体库剥离为 `< 20 KiB` 零栈溢出（`[X30]=0`）Page-0 模块（总活跃设备 ELF 保持 `<= 32`，且**勿拆分**本身已 `<= 32 KiB` 的模块）；向量外联辅助函数应按值返回打包标量而非引用出参；短归约深度（`K <= 128`）直接单核完成以消除跨核 `SyncAll` 与部分和 GM 往返（`K >= 256` 保持 Split-K）。

---

## 模式 18：`VMA % 0x1000 == 0x800` L1I 防冲突链接、单 `.so` 统一 ACL HostArgs 与窄通道零拷贝块对角折叠

- **`VMA % 0x1000 == 0x800` L1 I-Cache 防冲突定律（`< 25 µs` 纯 AIV 与 `__mix__(1,2)` 核通用）**：
  - 在 4 KiB 对齐的 ACL `ReduceMax` 冷 L2 冲刷之后紧邻执行的 `< 25 µs` 短/中核，若入口链接在 `VMA % 0x1000 == 0x000`，会与冲刷核发生直接 L1I 组冲突（损失 `0.35–0.55 µs` / `9%–20%`）。
  - 通过 `-ffunction-sections` + `ld.lld` 链接脚本（`FILL(0x00004041)`）将热核入口确定性放置在 **`VMA % 0x1000 == 0x800`**（`__mix__(1,2)` 核放 `_mix_aic @ 0x0800`、`_mix_aiv @ 0x1800`），可消除组冲突并在短核上获得 `+8%–26%` 加速。
- **单 `.so` 统一 `ccec (0x990000)` + ACL HostArgs（`MIX PF=1` vs `Pure-AIV PF=0`）与差异化 ELF 打包**：
  - 将热微核统一收口到单个 `ccec (0x990000)` + ACL HostArgs 扩展 `.so`（零 `libruntime`/RT 混用、零 `0x9a0000` 热核混用），可降低随机前驱冷启动延迟约 `300 ns`。
  - **按核型实测 `PF`**：`__mix__(1,2)` 核通常偏好 `PF=1`，而 Pure-AIV 核通常偏好 `PF=0`（须在真实 `>= 192 MiB` ACL 冲刷下逐算子消融）；已达最优的独立 `< 17 KiB` Page-0 `.so` 勿强行并入大 `.so`。
  - **差异化 ELF 打包与稀疏 L2 旁路**：高数量微核套件（`20–80` 个短 AIV 核）打包为紧凑 `<= 14 KiB` Super-ELF（活跃总足迹 `<= 128 KiB`），低数量套件用单入口 `<= 3.1 KiB` Page-0 ELF；稀疏流式读取搭配 `__ldg<L2_CACHE_HINT_NOTALLOC_KEEP, NON_CACHEABLE>` 可加速 `1.14×–1.37×`。
- **窄通道卷积零拷贝 Batch→Channel 块对角权重折叠**：
  - 对窄通道（`Ci <= 8, Co <= 8`）且偶数 Batch（`B >= 8`）的卷积，通过零拷贝 `x.view(B // 2, 2 * Ci, H, W)` 配合块对角权重重排，可将 Cube `C0/N` 分形利用率翻倍并保持按位一致（典型加速 `1.14×–1.61×`）。
