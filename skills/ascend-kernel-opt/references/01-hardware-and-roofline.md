# 01. Ascend 950PR (`dav-3510`) 硬件规格、实测天花板与分层 Roofline 手册

> 本手册给出 Ascend 950PR（架构代号 `dav-3510`，标准参考型号 `ascend950pr_9589` 及常见 28/32/36 AIC 变体，兼容 950DT）的完整理论峰值、上机实测持续天花板，以及从黑盒 Roofline 到分级缓存/PMU 精细模型的全套计算公式。

---

## 1. Ascend 950PR 核心架构与理论峰值表

以 CANNBench 950PR 标准参考芯片 **`ascend950pr_9589`**（`32 AIC + 64 AIV @ 1.65 GHz`，AIC:AIV 固定 1:2 配比）作为统一理论分母（注：实际机器上可能遇到 `28 AIC / 56 AIV` 或 `36 AIC / 72 AIV` 变体，**算子代码必须运行时动态查询核数，严禁硬编码**）：

| 硬件维度 | 标称规格（32 AIC / 64 AIV @ 1.65 GHz） | 28 AIC / 56 AIV 折算 | 工程关键含义 |
| :--- | :---: | :---: | :--- |
| **Cube FP16 / BF16** | **`432.54 TFLOPS`** | `378.47 TFLOPS` | 每核每周期 `16×16×16` MAC（8192 FLOPs） |
| **Cube INT8 / FP8** | **`865.08 TOPS`** | `756.94 TOPS` | 8-bit 共用矩阵通路，吞吐为 FP16 的 **2×** |
| **Cube 原生 FP32** | **`27.03 TFLOPS`** | `23.65 TFLOPS` | **核心硬件特性**：FP16/BF16 Cube 吞吐是原生 FP32 的 **16×**！这是「FP16-pair 残差拆分」优化的物理根源 |
| **Vector FP32 (FMA)** | **`27.03 TFLOPS`** | `23.65 TFLOPS` | 64 AIV × 128 lanes × 2 FLOP/FMA × 1.65 GHz |
| **Vector FP32 (ALU)** | **`13.52 TOPS`** | `11.83 TOPS` | 64 AIV × 128 ops/cycle × 1.65 GHz；含 `exp/div/tanh/rsqrt` 等超越函数时真实上限贴近 ALU 口径 |
| **Vector FP16 (FMA / ALU)** | `54.07 TFLOPS` / `27.03 TOPS` | `47.31` / `23.65` | Vector 侧 FP16 相对 FP32 仅 **2×**（非 Cube 的 16×），**不要在 Vector 侧做 FP32 拆分！** |
| **HBM 带宽** | 标称 **`1.60 TB/s`** | 实测裸 `memcpy` **`~1.40 TB/s`** | 28-AIC 卡上实测持续 HBM `memcpy` 天花板约 `1398.8 GB/s`（约标称的 87.4%） |
| **L2 Cache** | **`128 MiB`**（片上共享） | 实测 Copy **`~2.84 TB/s`**（理论 `6.40 TB/s`） | 活数据工作集控制在 `~75–96 MiB` 内可稳锁 L2；跨波次/热键命中时按 HBM 口径计算的 MBU 可合法超过 `100%` |
| **片上 Buffer** | **AIC L1: `512 KB`**<br>**AIV UB: `256 KB`** | 单核可用动态 UB 达 **`240 KB`** | 通过 `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE` 申请最高 `240 * 1024`（预留少量给运行时） |
| **Launch / 同步地板** | **`~2–6 µs`** | 异构 `SyncAll` 额外 `~1–2 µs` | 小 Shape（`t_min < 2 µs`）受发射地板支配，纯 `KERNEL_TYPE_AIV_ONLY` 明显优于异构核 |

### 关键术语辨析（汇报与评审高频考点）
1. **`TFLOPS` vs `TOPS`**：`FLOP` 仅指浮点运算（FP16/BF16/FP32）；INT8 为整数须标 `TOPS`，FP8 因与 INT8 共用 8-bit 矩阵通路规格书常合标 `TOPS`；Vector 单操作口径涵盖整数与非乘加也常记 `TOPS`。注意 **`FLOPs`（小写 s）= 总计算量**，**`TFLOPS`（全大写）= 每秒计算速度**。
2. **Vector `FMA` vs `ALU`（为何差 2 倍）**：1 条 FMA 指令（`a*b+c`）单周期完成 2 个浮点运算；含 `exp / div / cmp / select` 的循环无法全走 FMA，真实峰值贴近单操作 ALU 口径（`13.52 TOPS`）。

---

## 2. 经典 Roofline 与黄金恒等式

### 2.1 基础公式

$$
t_{\text{compute}} = \frac{\text{FLOPs}_{\text{semantic}}}{\text{Peak Compute}}, \qquad
t_{\text{memory}} = \frac{\text{Bytes}_{\text{minimal}}}{\text{Peak Bandwidth}}, \qquad
t_{\text{min}} = \max(t_{\text{compute}},\; t_{\text{memory}})
$$

$$
\text{OI} = \frac{\text{FLOPs}_{\text{semantic}}}{\text{Bytes}_{\text{minimal}}}, \qquad
\text{OI}_{\text{ridge}} = \frac{\text{Peak Compute}}{\text{Peak Bandwidth}}
$$

$$
\text{MFU} = \frac{\text{FLOPs}_{\text{semantic}}}{T_{\text{actual}} \times \text{Peak Compute}}, \qquad
\text{MBU} = \frac{\text{Bytes}_{\text{minimal}}}{T_{\text{actual}} \times \text{Peak Bandwidth}}
$$

### 2.2 四者黄金恒等式（`OI`、`OI_ridge`、`MFU`、`MBU`）

$$
\frac{\text{MFU}}{\text{MBU}} = \frac{\text{OI}}{\text{OI}_{\text{ridge}}}
\qquad \Longleftrightarrow \qquad
\text{MFU} = \text{MBU} \times \frac{\text{OI}}{\text{OI}_{\text{ridge}}}, \quad
\text{MBU} = \text{MFU} \times \frac{\text{OI}_{\text{ridge}}}{\text{OI}}
$$

### 2.3 Ascend 950PR 硬件拐点速查表（`OI_ridge` 只取决于硬件与数据类型，与算子/Shape 无关）

| 硬件管道与数据类型 | 峰值算力 | HBM 峰值带宽 | **`OI_ridge`（FLOP/Byte）** | 含义 |
| :--- | :---: | :---: | :---: | :--- |
| **Cube FP16 / BF16** | `432.54 TFLOPS` | `1.60 TB/s` | **`270.3`** | 每搬 1 字节须做 `≥ 270` 次运算才能喂饱 FP16 Cube |
| **Cube INT8 / FP8** | `865.08 TOPS` | `1.60 TB/s` | **`540.7`** | 极高算术强度需求 |
| **Cube 原生 FP32** | `27.03 TFLOPS` | `1.60 TB/s` | **`16.9`** | 复用 `≥ 17` 次即撞上原生 FP32 Cube 墙 |
| **Vector FP32 FMA** | `27.03 TFLOPS` | `1.60 TB/s` | **`16.9`** | 纯乘加向量循环拐点 |
| **Vector FP32 ALU** | `13.52 TOPS` | `1.60 TB/s` | **`8.45`** | 含 `exp/div/tanh` 向量循环的实际拐点 |

**关键推论**：
- 若某用例 `OI < OI_ridge`（Memory-Bound），即使把 HBM 跑到 `MBU = 100%`，其 `MFU` 物理上限也被锁死在 `OI / OI_ridge`（如 `MhcPostGrad` 在 `n=4` 时 `OI ≈ 2.9`，MBU `128.6%` 时 MFU 也只能是 `~1.38%`）。
- 判定是否逼近硬件基线，必须看主导瓶颈利用率 **`max(MFU, MBU) = t_min / T_actual`**（VV 算子等价看理论剩余加速倍数 **`T_actual / t_min`**，越接近 `1.0×` 越逼近极限）。

---

## 3. 超越黑盒：四层精细化性能衡量模型

标准 MFU/MBU 上机实测只用到 `T_actual`，适合**无水分端到端验收**；在深度调优阶段，需结合以下三层白盒/PMU 指标打开黑盒：

### 3.1 分级存储 Roofline（Cache-Aware / Hierarchical Roofline）
结合硬件 PMU 测得的 L2 请求量 $\text{Bytes}_{\text{L2\_req}}$ 与 L2 命中率 $h_{\text{L2}}$：

$$
\text{Bytes}_{\text{HBM, actual}} = \text{Bytes}_{\text{L2\_req}} \times (1 - h_{\text{L2}}), \qquad
\text{访存放大系数} = \frac{\text{Bytes}_{\text{HBM, actual}}}{\text{Bytes}_{\text{minimal}}}
$$

$$
t_{\text{mem, hier}} = \max\!\left(
\frac{\text{Bytes}_{\text{HBM, actual}}}{\text{BW}_{\text{HBM}}},\;
\frac{\text{Bytes}_{\text{L2\_req}}}{\text{BW}_{\text{L2}}},\;
\frac{\text{Bytes}_{\text{UB/L1}}}{\text{BW}_{\text{UB/L1}}}
\right)
$$

- **放大系数 `< 1`**：有效利用了 L2 复用（如热键查表、多波次驻留），允许 HBM 口径 MBU `> 100%`（此时应同步对照 L2 `2.84 TB/s` 口径）；
- **放大系数 `> 1`**：发生了 L2 Thrashing 溢出或未融合多遍读写，需缩小 `waveSize` 或加深融合。

### 3.2 有效算力（MFU）vs 硬件算力（HFU）

$$
\text{HFU} = \frac{\text{FLOPs}_{\text{hardware}}}{T_{\text{actual}} \times \text{Peak Compute}}, \qquad
\text{计算放大系数} = \frac{\text{HFU}}{\text{MFU}} = \frac{\text{FLOPs}_{\text{hardware}}}{\text{FLOPs}_{\text{semantic}}}
$$

- 用于直接量化 **Cube `16×16×16` 补零浪费**（如 `[4, D]×[D, 4]` 放大 16×）、**激活重计算**、以及 **FP16-pair 拆分**（1 次 FP32 拆成 2–3 次 FP16）。

### 3.3 延迟感知与核间负载均衡模型（小 Shape & 尾波专用）

$$
t_{\text{min, realistic}} = t_{\text{launch}} + \max(t_{\text{compute}},\; t_{\text{mem, hier}}), \qquad
\eta_{\text{balance}} = \frac{\overline{T_{\text{core}}}}{\max_i T_{\text{core}, i}}
$$

- 小 Shape 必须计入 $t_{\text{launch}} \approx 2\text{–}6\ \mu\text{s}$；
- 非整除核数（如 56 核跑 64 个 token）或因果三角掩码会导致 $\eta_{\text{balance}} \approx 0.5\text{–}0.6$，必须通过拆流 / 2D 切分 / 动态区间负载均衡拉平最慢核。
