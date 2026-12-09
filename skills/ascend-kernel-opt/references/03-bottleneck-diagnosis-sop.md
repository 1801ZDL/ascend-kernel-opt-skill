# 03. 五步性能排障漏斗与 PMU `PipeUtilization` 诊断手册

> 优化一个算子最忌讳“凭直觉猜瓶颈、瞎改十几个版本”。遵循下面这套由粗到细的 **五步排障漏斗**，通常在第 1 次 Profiling 后就能直接锁定头号瓶颈，把迭代次数压缩到 `5–15` 版。

---

## 1. 五步诊断漏斗

第一次接触一个算子时，先按[快速迭代的方法](#3-按真实负载选择最快的迭代路径)选代表输入和计时口径。

```text
Step 1: Roofline + 裸 memcpy 摸底 (5 分钟定大方向: Launch / Mem / Cube / Vec)
   │
   ▼
Step 2: torch_npu.profiler / msprof 采 PipeUtilization (盯紧 7 条管线占比)
   │
   ▼
Step 3: 冷热 L2 对照 (COLD vs WARM) + waveSize 扫参 + DMA 突发字节数检查
   │
   ▼
Step 4: 核数利用率 + 尾波均衡度 (max_core / avg_core) + SyncAll 次数统计
   │
   ▼
Step 5: 同卡单变量 COLD 中位数 A/B 验证 + 精度/确定性回归 + 达墙止损
```

### Step 1：理论底线摸底
- 先算待测 Shape 的 `FLOPs_semantic`、`Bytes_minimal`、`OI = FLOPs / Bytes`、`t_min = max(t_compute, t_memory)`（可直接跑 [check_roofline.py](../scripts/check_roofline.py)）。
- 再用 [probe_hbm_ceiling.py](../scripts/probe_hbm_ceiling.py) 测一次当前卡的**裸 HBM `memcpy` 天花板**（950PR 28-AIC 卡典型值 `~1399 GB/s`，比标称 `1.60 TB/s` 更贴近真实物理底线）。
- 用理论底线提出首轮测量假设：
  - `t_min` 接近同卡启动开销，实测时间线中 launch 或阶段间空档占比较大时，先试融合或减少启动；
  - `OI < OI_ridge` 时，结合有效搬运量和冷热对照检查带宽、重复读写或短突发；
  - `OI > OI_ridge` 时，检查实际 Cube 或 Vector 指令、活跃核数及供数情况，再选择计算侧改写。

### Step 2：采集硬件 `PipeUtilization`（抓头号罪犯）
使用 [profile_pipe_utilization.py](../scripts/profile_pipe_utilization.py)（基于 `torch_npu.profiler` `AiCMetrics.PipeUtilization` + `ProfilerLevel.Level1`）解析 `kernel_details.csv`，重点盯紧 **7 个比率**：

| 管线字段 | 硬件含义 | 警戒阈值 |
| :--- | :--- | :--- |
| `aic_mac_ratio` | AIC Cube 矩阵乘单元活跃比 | `> 0.80` 表示已逼近 Cube 算力墙（好现象）；FP32 原生若高则立刻上 FP16-pair |
| `aic_mte2_ratio` | AIC 从 GM/L2 搬入 L1 活跃比 | `> 0.50` 且 `aic_mac` 低 → 权重复用不够，增大 `mTile/nTile` 或 L1/L2 常驻 |
| `aic_fixpipe_ratio` | L0C 后处理写回活跃比 | 通常极低；过高说明输出分块过碎或频繁写回小块 |
| `aiv_vec_ratio` | AIV Vector 计算单元活跃比 | **`> 0.70`** 且 `mte2/3` 掉低 → **纯 Vector 算力瓶颈**（查 `tanh/exp/div`、换 AVE Reg 融合） |
| `aiv_scalar_ratio` | AIV 标量控制/地址计算活跃比 | **`> 0.25–0.30`** → 标量循环过重或 `V_S` 频繁停顿（查 `GetValue`、批量化向量门控） |
| `aiv_mte2_ratio` | AIV 读入 UB 活跃比 | `> 0.65` 且带宽远低于 `memcpy` → 查碎读突发长度、多遍重读或 L2 溢出 |
| `aiv_mte3_ratio` | AIV 写出 GM/L2 活跃比 | `> 0.55` 且写带宽低 → 合并连续大突发（如 14 KB → 28/56 KB 乒乓写回） |

### Step 3：冷热 L2 对照与突发/工作集诊断
1. **COLD（每次迭代前 `flush_buf.zero_()`，容量 `≥ 160 MiB`）vs WARM 对照**：
   - `WARM ≪ COLD`：工作集放得进 128 MiB L2，瓶颈在首次 HBM 冷读；
   - `WARM ≈ COLD` 且带宽低：要么卡在片内计算/同步，要么**单波工作集过大把 L2 顶爆了（L2 Thrashing）**。
2. **`waveSize` 扫参法**（无需重编译，环境变量 `WAVE_SIZE` 扫一遍）：
   - 典型现象（如 iHC Prefill）：`wave=336 (2126 µs)` → **`wave=448 (2092 µs，三阶段活数据 ~75 MB < 128 MB L2，尖锐最优！)`** → `wave=560 (2177 µs)` → `wave=672 (2345 µs)` → `wave=896 (2526 µs)`。
3. **检查单次 `DataCopy` 突发字节数**：
   - `< 512 B` 跨步碎读在 950PR 上带宽暴跌至 `~145 GB/s`；
   - 尽量重组切分让单次搬运达到 **`1–2 KB+`**（Decode）或 **`28–56 KB`**（Prefill 整 token 突发）。

### Step 4：核间均衡与同步开销检查
- **满核率**：`活跃核数 / 物理核数`（例如 `T = 16` 若只按 `T` 切分，56 个 AIV 核有 40 个在摸鱼！改 2D `(tGroups × hSplits) = 4×14 = 56` 瞬间 100% 满核）。
- **尾波均衡度**：`max_tasks_per_core / avg_tasks_per_core`（例如 56 核跑 64 个 token，8 个核干 2 份、48 个核干 1 份，按 stream 切分 256/56 后最慢核 8 流 → 5 流）。
- **跨核同步 `SyncAll` 次数**：统计单个 kernel 内的 `SyncAll` 次数，尽量合并阶段、在 UB 内常驻中间结果跨阶段复用。

### Step 5：同卡单变量 A/B + 止损判据
- **一次只验证一个假设**，在空闲卡上对比 **COLD 中位数**（注意温升抖动时做交错 A/B：`A-B-A-B`）。
- **止损线**：
  - Cube-Bound `MFU ≥ 83%–95%`（FP32 拆分 `≥ 300%–900%`）；
  - Memory-Bound 持续带宽达裸 `memcpy` 的 **`80%–95%`**（或 L2 命中 `MBU > 100%`）；
  - Vector ALU-Bound（含 `exp`）达 ALU 峰值 **`75%–88%`**；
  - 小 Shape 压至 **`2–6 µs`** Launch 地板（多阶段大融合 `10–15 µs`）。
  到达止损线后立刻停止在主循环内卷，转向边界/隐藏集/长尾用例！

---

## 2. 症状 → 真实瓶颈 → 首选动作 速查矩阵

| Profiler / 基准观察到的症状 | 真实根因 | 首选优化动作 | 实战验证案例 |
| :--- | :--- | :--- | :--- |
| `t_min < 3 µs`，MFU/MBU 双低 | **Launch / 异构同步底噪** | 融合消 launch；小 Shape 弃 Cube 走 `KERNEL_TYPE_AIV_ONLY` | iHC `decode_16`: `28.8 → 13.8 µs` (`2.09×`) |
| `aiv_vec > 0.70`，`mte2/3` 偏低 | **Vector 算力受限** | `AscendC::Reg` 寄存器融合；精简 `tanh/exp/div`；2-stream 交错提 ILP | iHC `clamp=8.0` `prefill_16k`: `3067 → 2217 µs` (`-28%`) |
| `aic_mac > 0.80`（FP32 用例） | **原生 FP32 Cube 算力墙** | **FP16/BF16-pair 残差拆分**（走 16× 吞吐 FP16 Cube） | `LinearCE` FP32 `MFU` 达 `364%–969%`；`LSTM` FP32 `172%` |
| `aic_mte2 > 0.50`，`aic_mac` 低 | **Cube 权重复用不足** | 增大 `mTile`（`16→64`）+ `kSplits` 满核；Fractal-NZ 权重 L1/L2 常驻 | iHC `aic_mte2`: `0.613 → 0.302` |
| `aiv_mte2/3` 高，带宽 `<< memcpy` | **碎读突发 / L2 溢出 / 多遍读** | 合并连续大突发（`≥1–2 KB` / `28–56 KB`）；扫 `waveSize` 锁进 L2；单遍融合 | iHC `prefill_16k`: `2724 → 2036 µs` (`1154 GB/s`) |
| `aiv_scalar > 0.25` | **标量控制 / `V_S` 停顿** | 批量 64-lane 向量化；寄存器内 `Reg::Duplicate` 广播消 `GetValue` | iHC `aiv_scalar`: `0.35 → 0.11` |
| 全管线 `< 0.45`，但整体仍慢 | **同步气泡 / 尾波负载不均** | `MTE2/V/MTE3` 三级乒乓重叠；按 stream/2D 切分拉平最慢核；减 `SyncAll` | iHC `decode_64` Stream-Post: `32.6 → 24.1 µs` |
| 某版本大例快了但 `K > 28672` 精度挂 | **乒乓循环缺 `V_MTE2` 同步** | 查所有 `localIdx >= 2` 的 UB 加载前是否配对 `WaitFlag<V_MTE2>` | `aivPackFnHiLo` 缺 `V_MTE2` 在 `H=8192` 触发覆写 |

## 3. 按真实负载选择最快的迭代路径

1. **先给调用分组**
   - **动作**　选高频输入、最影响耗时或吞吐的输入，以及分派边界输入。按 shape、dtype、stride、缓存状态和并行度分组，合并重合项。
   - **判定**　缺少流量分布时，用目标范围内的小、中、大规模做对照。统一工作量、精度、布局和设备资源，以部署关注的指标验收。把入口所需的预处理、转换、拆分和归约计入端到端时间。
2. **算清当前改动的收益上限**
   - **动作**　沿时间线找决定最终写回的依赖链，用 PMU 核对算术、搬运、同步和最慢核。
   - **判定**　可独立缩短的串行段若占总耗时 20%，耗时降到零也最多让整例缩时 20%。流水有重叠时，检查消费者和最终写回能否提前。上限低于目标时，转向减少阶段或中间落盘、增加复用或重划并行任务。
3. **每轮用最小 A/B 区分一个原因**
   - **动作**　写明假设、最小改动、预期变化和转向条件。在少量代表输入上同卡交错复测。例如只移一个缓冲槽的预取，检查 MTE2 及其消费者是否提前。
   - **判定**　预期变化未出现，先查分派与实际指令。变化已出现而整例收益仍处于测量波动内，重查尾波、写回或资源反压。
4. **把实测收益扩到真实覆盖**
   - **动作**　整例收益超出重复测量波动后，补分派边界、尾块、非连续和数值边界，复验精度及确定性。通过正常入口按部署缓存和并发条件测量，大张量保留冷热对照。
   - **反例**　同一调度在不同组稳定出现快慢反转时，验证分组分派的收益和额外开销。生产 BF16 iHC 的短序列走纯 AIV，长序列走 Cube 与 L2 分波。 [iHC 生产负载案例](./06-case-studies.md)
