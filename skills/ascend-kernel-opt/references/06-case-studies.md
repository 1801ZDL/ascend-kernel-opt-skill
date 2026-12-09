# 06. 实战案例复盘：11 个 Ascend 950PR 标杆算子调优精华

> 本手册浓缩了 **10 个 CANNBench 950PR 竞赛算子**（覆盖四大物理瓶颈族群）以及 **1 个端到端客户生产算子（iHC L3 融合 V1→V10）** 的核心瓶颈、杀手级手段与最终硬件逼近度，供快速类比检索。

---

## 一、快速类比索引（拿到新算子先找“最像的亲戚”）

| 新算子特征 | 对标标杆案例 | 直接复用的核心打法 | 预期迭代版数 |
| :--- | :--- | :--- | :---: |
| 大词表/大权重投影 + 归约（如 Loss / Classifier） | `LinearCrossEntropy` | 在线融合不落大 logits + FP16-pair Cube + 宽指数回退 | `8–12` 版 |
| 3D/2D 卷积反向或大复用 GEMM | `Conv3DBackpropFilter` | 大 `mTile/nTile` + `Dn2Nz/Nd2Nz` 批量搬运 + 分形双缓冲 | `10–15` 版 |
| 注意力（GQA / MHA / FlashAttention） | `GQA` | Group-Packing 拼头进 `M` 维 + Decode 专有 Vector-PV + 因果剪枝 | `8–15` 版 |
| 小流数残差混合 / 反向（`n ≤ 8` BMM） | `MhcPostGrad` | **弃 Cube 改纯 AIV 单遍全融合** + 沿 `D` 轴 64-lane 向量化 | `4–6` 版 |
| 逐元素融合 + 量化 / Norm / 激活 | `DequantSwigluQuant` | 三合一单遍 HBM + UB 整行常驻 + AVE SIMD 寄存器融合 | `3–6` 版 |
| 哈希表 / 稀疏随机 Gather + 池化 | `EmbeddingHashTable`、`CatEmbBag` | SIMT Warp 前缀去冲突 + 索引压紧 + 双缓冲成对异步 DMA | `5–8` 版 |
| 带隐状态广播的序列扫描（SSM / Mamba） | `SelectiveScan` | 隐状态锁死向量寄存器 + Chunked Blelloch 并行前缀扫描 | `6–10` 版 |
| 时间步强串行 RNN / LSTM | `LSTM` | 预合并输入大 GEMM + 权重 L1/L2 Fractal-NZ 常驻 + 单核闭环 1-hop 同步 | `8–12` 版 |
| 跨层超连接融合（Post + Pre + RMSNorm） | **iHC（V1→V10）** | `T≤48` 纯 AIV 2D 突发 Decode + `T≥49` 核对齐 L2 锁波 CubeMix + 6 指令 BF16 tanh | **`10` 版** |

---

## 二、代表案例深度复盘

### 案例 A（新范式 10 版典范）：iHC L3 融合算子（`post + pre + rmsnorm`，V1 → V10）

- **目标 Shape**：7 个生产 Shape `(1, 4, T, 7168)` BF16（Decode `T ∈ {16, 32, 64, 128}`，Prefill `T ∈ {4096, 8192, 16384}`），含 `clamp=None` 与 `clamp=8.0`。
- **实测物理底线**：NPU 2（28 AIC / 56 AIV）裸 `memcpy` 天花板 `1398.8 GB/s`（`prefill_16k` 2.349 GB 绝对拷贝底线 `1679 µs`）。
- **10 版关键跃迁路径**：
  1. **V1–V5**：打通 L3 单核融合框架（`MIX_AIC_1_2`），消除 Eager 多核落盘（Prefill 16k `27506 → 2724 µs`）。
  2. **V6（AVE SIMD 寄存器融合 + UB 常驻 `normW`）**：重写 Post & Collapse 为 `AscendC::Reg` 寄存器融合 + 56 KB 整 token 乒乓 + `Reg::Duplicate` 零 `V_S` RMSNorm，`aiv_vec_ratio` 从 `0.532 → 0.293`。
  3. **V7（L2 锁波 `wave=448` + 大 `mTile=64, kSplits=4`）**：`aic_mte2_ratio` 腰斩（`0.613 → 0.302`），`prefill_16k` 降至 `2092 µs`（In-place `2036 µs` / **`1154 GB/s`，达裸 `memcpy` 82.5%**）。
  4. **V8–V9（纯 AIV `Decode2D` + `decode_64` Stream-Split + `decode_128` 双波隐藏）**：`T≤48` 放弃 Cube 改 2D `(4×14 / 8×7)` 1–2 KB 突发纯 AIV，`decode_16` **`28.76 → 13.76 µs`（`2.09×`）**，`decode_32` **`27.28 → 18.23 µs`（`1.50×`）**，`decode_64` **`32.61 → 24.13 µs`**。
  5. **V10（6 指令精确 BF16 soft-clamp + 2-stream 交错 28 KB 乒乓写回）**：根据 Profiler 发现 `clamp=8.0` 的 `aiv_vec_ratio = 0.771`，砍掉 19 条 `tanh` 指令并双流交错，`prefill_16k (clamp=8.0)` 从 `3067 → 2217 µs`（**`-28%`，相对 Eager `17.38×`**）！

---

### 案例 B：10 个 CANNBench 950PR 算子最终硬件逼近全景

| 族群 | 算子 | 主导瓶颈 | 实测硬件逼近度（大例 / 峰值） | 决定胜负的一招 |
| :--- | :--- | :--- | :--- | :--- |
| **类① 跨拐点混合型** | `LinearCrossEntropy` | `T≤256` Mem / `T≥512` Cube | FP16 MFU **`87%–97.4%`**；FP32 **`364%–969%`**；MBU **`96.8%`** | 在线融合不落 logits + FP16-pair 残差拆分 + 宽指数安全回退 |
| **类① 跨拐点混合型** | `Conv3DBackpropFilter` | 14 Cube / 6 Mem | 顶 4 例 MFU **`83%–86.2%`**；总计 `79.9%` | 大分形 Tile + `Dn2Nz/Nd2Nz` 批量搬运 + 消除每平面 `M_MTE1` 刷新 |
| **类② 全量访存墙型** | `GQA` | 20/20 Mem (`L2-FIT`) | Decode MBU **`85%–113.4%`**；大例中位 **`85.0%`** | Group-Packing 拼头复用 KV + 单 token Decode Vector-PV + 因果块剪枝 |
| **类② 全量访存墙型** | `MhcPostGrad` | 20/20 Mem (`OI≈2.9`) | 大例 MBU **`122.9%–128.6%`**；总计 **`105.1%`** | **弃 Cube 改纯 AIV 四梯度单遍全融合**，砍掉 65%+ 显存搬运 |
| **类② 全量访存墙型** | `DequantSwigluQuant` | 20/20 Mem (`OI=1.4–1.8`) | 大例 MBU **`96.9%`**（顶例 `106.8%`）；剩余 **`1.03×`** | 反量化+SwiGLU+动态量化三合一单遍 HBM + 整行驻留 UB |
| **类② 全量访存墙型** | `EmbeddingHashTable` | 20/20 Mem (`OI=0`) | HBM MBU **`111.6%–263.3%`**；L2 口径 **`98.5%–119.9%`** | SIMT Warp 前缀去冲突 + 单核融通路由/Knuth 初始化/搬运 |
| **类② 全量访存墙型** | `CategoricalEmbeddingBag` | 20/20 Mem (`OI=0.2–0.4`) | 6 大例 MBU **`77.7%–115.8%`**；14 小例压至 `2.1–3.4 µs` | UB 提前过滤 `padding_idx` 压紧索引 + 双缓冲成对异步 DMA |
| **类③ Vector 算力墙** | `SelectiveScan` | 20/20 Vec-ALU (`OI=9–18`) | Vector ALU 大例 **`76.3%–88.0%`**（剩余 `1.14–1.31×`） | 隐状态 `N=16` 锁死寄存器 + Chunked Blelloch 并行前缀扫描 |
| **类④ 串行/Launch 特例** | `LSTM` | 时间步强串行依赖 | FP32 MFU **`171.6%`**；已大幅领先同类实现 | 输入投影预合并大 GEMM + 权重 Fractal-NZ 常驻 L1/L2 + 1-hop 单核闭环 |
| **类④ 串行/Launch 特例** | `CompressedSparseAttentionCore` | 20/20 Launch-Floor (`t_min` 合计 `10.7 µs`) | 标准集领先第一 `+4.72` 分 | 消除多 launch + 物理核成对共享窗口/字典 + 寄存器保键 |

---

> **欢迎继续贡献**：如果你或你的 Agent 在其他算子（如 `MoE Gating/Dispatch`、`MLA`、`FlashAttention Grad`、`GroupedMatmul`、`TopK/Sort`、`RoPE`、`QuantMatmul` 等）上沉淀出了新的 950PR 调优案例，请直接复制 [case-studies/_TEMPLATE.md](./case-studies/_TEMPLATE.md) 放入 `references/case-studies/` 并提交 PR！
