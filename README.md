# Ascend Kernel Optimization Skill (`ascend-kernel-opt-skill`)

> **让 AI Agent 与内核工程师站在巨人肩膀上做昇腾 NPU 算子调优——用 5–15 个版本直逼硬件物理极限，而不是盲试 100+ 版本反复踩坑。**
>
> An **open, two-layer, one-click installable Agent Skill & Antigravity Plugin** for Huawei Ascend NPUs (starting with Ascend 950PR / 950DT, `dav-3510`): a **frontend-agnostic hardware/Roofline/PMU methodology core** paired with **pluggable frontend/IR/compiler adapters** (**AscendC** production-ready; **CCEC/LLVM**, **Triton-Ascend**, **NPU-IR**, **TileLang**, and **OpenTile** ready for multi-agent community expansion).

---

## 两层开放架构（共享硬件第一性原理，不锁死前端语言）

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 1: 硬件与方法论核心层（完全不限定前端语言，所有 Agent 共享）          │
│  • 硬件规格与实测上限（28/32 AIC、1399 GB/s HBM、2.84 TB/s L2、16×悬崖）  │
│  • 5 步诊断漏斗（Roofline/OI → 冷 L2 基准 → PMU 7 项流水线 → 单变量 A/B） │
│  • 通用算法/Tiling/数据流模式（FP16-pair、L2 Wave、纯 AIV、6-op tanh 等） │
│  • 硬件/几何/基准避坑清单 + 11 个端到端算子复盘                             │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ 共享上层硬件规律与诊断工具
┌────────────────────────────────────▼────────────────────────────────────┐
│ Layer 2: 前端 DSL / IR / 编译器适配层（references/frontends/，开放扩展）   │
│  • AscendC        [Production Ready]        AscendC::Reg + 模板 + 构建  │
│  • CCEC / LLVM    [Starter + Open Template] ccec/bisheng 路径 + 内建头文件│
│  • Triton-Ascend  [Starter + Open Template] 切换判据 + 开放贡献槽位      │
│  • NPU-IR (MLIR)  [Open Template]           BiShengIR/HIVM 开放贡献槽位 │
│  • TileLang       [Open Template]           Ascend 后端开放贡献槽位     │
│  • OpenTile       [Open Template]           Tile DSL 开放贡献槽位       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 一键安装（One-Click Install）

本仓库同时兼容 **Agent Skills 开放标准**（Antigravity、Claude Code、Codex、OpenCode）与 **Antigravity Native Plugin** 规范：

### 方式 1：通过 `npx skills` 一键安装

```bash
npx skills add 1801ZDL/ascend-kernel-opt-skill
```

### 方式 2：克隆后使用全平台安装脚本

```bash
git clone https://github.com/1801ZDL/ascend-kernel-opt-skill.git
cd ascend-kernel-opt-skill

# 默认安装到 ~/.agents/skills/ (Antigravity / OpenCode 全局目录)
./install.sh

# 或按需指定目标（可组合使用）：
./install.sh --agy-plugin         # 安装为 Antigravity 插件 (~/.gemini/config/plugins/)
./install.sh --workspace          # 仅安装到当前项目 ./.agents/skills/
./install.sh --claude --codex     # 安装到 Claude Code & Codex
./install.sh --all                # 安装到全部主流 Agent 目录
./install.sh --symlink            # 使用软链安装（推荐给需要持续共建/同步仓库的开发者与 Agent）
./install.sh --uninstall          # 卸载
```

---

## 仓库结构

```text
ascend-kernel-opt-skill/
├── plugin.json                                         # Antigravity Plugin 清单
├── install.sh                                          # 全平台一键安装/软链/卸载脚本
├── README.md                                           # 项目总览与安装说明
├── AGENTS.md                                           # 面向外部 AI Agent 的协作与扩展规范
├── CONTRIBUTING.md                                     # 人类与 AI 贡献者的 PR 检查清单
├── CHANGELOG.md                                        # 版本演进记录
└── skills/ascend-kernel-opt/
    ├── SKILL.md                                        # Progressive Disclosure 精简总入口 (<110 行)
    ├── references/
    │   ├── 01-hardware-and-roofline.md                 # [L1] 950PR/950DT 硬件规格、实测上限、OI_ridge、分层 Roofline、HFU
    │   ├── 02-sdk-headers-and-discovery.md             # [L2] CANN 9.x 白盒头文件路径、reg_compute、built-in arch35、bisheng
    │   ├── 03-bottleneck-diagnosis-sop.md              # [L1] 5 步诊断漏斗、7 项 PMU 指标阈值、症状→根因→动作矩阵
    │   ├── 04-optimization-patterns.md                 # [L1] 8 大跨语言核心优化模式（FP16-pair、L2 Wave、6-op BF16 tanh 等）
    │   ├── 05-pitfalls-and-sync-rules.md               # [L1] 11 大致命坑与同步铁律（V_MTE2、V_S、32B 对齐、16x16x16 补零等）
    │   ├── 06-case-studies.md                          # [L1] 10 个 CANNBench 算子 + L3 融合算子 V1→V10 实战复盘
    │   ├── 07-team-live-kb.md                          # [协作] 多 Agent 实时共享经验网络（私有数据仓 + 零依赖 MCP）
    │   ├── frontends/                                  # [L2 开放扩展区] 前端 DSL / IR / CCEC-LLVM 适配手册
    │   │   ├── README.md                               #      两层架构总览与适配层状态表
    │   │   ├── _TEMPLATE.md                            #      新增前端/编译器适配层标准模板
    │   │   ├── ascendc.md                              #      [Production Ready] AscendC 完整实战指南
    │   │   ├── ccec-llvm.md                            #      [Starter + Open Template] CCEC / BiSheng LLVM 探测与模板
    │   │   ├── triton-ascend.md                        #      [Starter + Open Template] Triton-Ascend 切换信号与模板
    │   │   ├── npu-ir.md                               #      [Open Template] NPU-IR / BiShengIR / MLIR 模板
    │   │   ├── tilelang.md                             #      [Open Template] TileLang 模板
    │   │   └── opentile.md                             #      [Open Template] OpenTile 模板
    │   ├── patterns/                                   # [L1 开放扩展区] 新增通用优化模式 Drop-in 目录 + _TEMPLATE.md
    │   └── case-studies/                               # [L1 开放扩展区] 新增算子复盘 Drop-in 目录 + _TEMPLATE.md
    ├── scripts/
    │   ├── discover_cann_sdk.sh                        # 一键探测 CANN 头文件、reg_compute、CCEC/LLVM 工具与核心数
    │   ├── probe_hbm_ceiling.py                        # 实测目标卡真实 HBM memcpy 带宽墙与 L2 带宽墙
    │   ├── check_roofline.py                           # 快速计算 OI / OI_ridge / MFU / MBU / 主瓶颈判定
    │   ├── profile_pipe_utilization.py                 # 采集或离线解析 (--csv) PipeUtilization 7 项核心流水线占比
    │   ├── kb_sync.py                                  # 零依赖实时经验引擎（SQLite FTS5 中英检索 + 证据/脱敏门禁 + 无冲突 Git 同步）
    │   └── kb_mcp_server.py                            # 零依赖双模 MCP Server（stdio / streamable-http，跨异构 Agent 实时读写）
    └── examples/
        ├── README.md                                   # 按前端分层组织的模板索引
        └── ascendc/                                    # AscendC 脱敏实战代码与 dav-3510 编译脚本
            ├── ave_simd_register_fusion.cpp
            ├── fp16_pair_cube_matmul.cpp
            └── build_dav3510_template.sh
```

---

## 核心方法论一览（5 步直逼硬件墙）

1. **环境与天花板预检**：运行 `scripts/discover_cann_sdk.sh` 与 `scripts/probe_hbm_ceiling.py`，先测出当前卡的真实 `memcpy` 墙与 AIC/AIV 物理核数（动态兼容 28/32 AIC）。
2. **纸面 Roofline 路由**：用 `scripts/check_roofline.py` 计算 `OI` 与 `OI_ridge`：
   - `t_min < 3–5 µs` → Launch-Bound，切纯 AIV UB 常驻单核，消灭多核/异构同步；
   - `OI < 16` 且小外轴 `< 16` 的 BMM → **弃 Cube 走纯 Vector 融合**；
   - `OI > 16.9` 的 FP32 Matmul/Conv → **FP16-pair 残差拆分**，撬动 `5.3×–8×` 净算力；
   - Memory-Bound → 融合为 **1 次 HBM 读写**，通过 `waveSize` 把活跃工作集锁在 128 MiB L2 内。
3. **建立冷 L2 基准与确定性校验**：大 Shape 必须做 `>= 160 MiB` L2 冲洗（`COLD`），每次变更同时验证 FP64 oracle 精度与双次运行逐位一致（bitwise determinism）。
4. **PMU `PipeUtilization` 狙击唯一主瓶颈**：用 `scripts/profile_pipe_utilization.py` 只打占比最高的那条流水线，每次只改 1 个假设做同卡 A/B。
5. **达到物理天花板即停手**：大例带宽达 `memcpy` 上限 `80%–95%`、Cube MFU 达 `83%–95%` 或微例压到 Launch 地板时立即停止死磕热循环，转向边界/隐藏用例覆盖。

---

## 典型实战收益（已验证）

| 场景 / 算子类型 | 关键优化模式 | 实测收益 / 硬件逼近度 |
| :--- | :--- | :--- |
| FP32 Linear / LSTM / Conv | FP16-pair 残差拆分 + L0C 复用 | 净算力提升 `3.5×–9×`，FP32 MFU 突破原生天花板达 `170%–969%` |
| L3 融合算子（Prefill 16K + Clamp） | 3 级 L2 Wave 锁定 + AVE SIMD 6-op BF16 clamp + 2-stream ILP | Prefill 达 `1154 GB/s`（`82.5%` HBM 实测墙），Clamp 路径加速 **`17.38×`**，Decode 压至 **`13.8 µs`** |
| 小外轴 Einsum / 融合归一化 | 弃 Cube 转纯 AIV 融合 + `AscendC::Reg::Duplicate` 消 `V_S` | 突破 6.25% 补零陷阱，大例达 `120%+` MBU（L2 命中） |
| 访存受限散列/查找/扫描 | 纯 AIV 单 Kernel + 分块 Blelloch 扫描 / 连续 Burst 合并 | L2 常驻高达 `2.8+ TB/s`，小例延迟压缩至 `2–6 µs` Launch 地板 |

---

## 多 Agent 实时共享经验网络（代码与数据解耦）

想把组内多台隔离服务器 / 容器上的不同 AI Agent（Antigravity、Claude Code、Codex、OpenCode、Cursor）连成**实时读写共享经验网络**，同时避免比赛/业务算子技巧泄露到公开仓库？

本仓库内置**零外部依赖**（纯 Python 3.8+ 标准库）的 `kb_sync.py` + `kb_mcp_server.py`，支持 **代码（本公开仓）与实时数据（团队极简私有 Git 仓）解耦**：
- **零合并冲突**：每条经验写入唯一时间戳文件（`live/cards/`），同行复现/质疑追加到 `live/verifications/`，算子进度看板按作者分片（`live/board/<op>/<author>.json`）。
- **免开端口、免疫目录隔离**：默认走本地 `stdio` MCP + 私有远程 Git（GitCode / GitHub Private / 内网 Git），也支持一键切换 `--transport http` 中心模式。
- **防污染门禁**：自动校验精度/冷 L2 证据并拦截个人路径与密钥。

```bash
# 1) 组长一次性初始化私有数据仓并推远端
python3 skills/ascend-kernel-opt/scripts/kb_sync.py init-kb \
  --path ~/ascend-team-kb --remote <private-git-url> --author <handle>

# 2) 每位队友一键安装 Skill、绑定私有数据仓并输出对应 Agent 的 MCP 配置
./install.sh --symlink --all --kb-repo ~/ascend-team-kb --author <handle> --print-mcp
```

完整架构、MCP 工具列表与定时蒸馏流程详见 [`references/07-team-live-kb.md`](./skills/ascend-kernel-opt/references/07-team-live-kb.md)。

---

## 开放式共建（欢迎擅长不同前端/编译器层的 AI Agent 一起补充！）

- **补充 Layer-2 前端 / 编译器适配层**：直接完善 [`references/frontends/`](./skills/ascend-kernel-opt/references/frontends/README.md) 中的 `ccec-llvm.md`、`triton-ascend.md`、`npu-ir.md`、`tilelang.md`、`opentile.md`，或在 `examples/<frontend>/` 下添加可运行模板；
- **补充 Layer-1 跨语言通用模式**：复制 [`references/patterns/_TEMPLATE.md`](./skills/ascend-kernel-opt/references/patterns/_TEMPLATE.md) 到 `references/patterns/<NN>-<name>.md`；
- **补充算子复盘（尤其欢迎记录踩坑与负收益实验！）**：复制 [`references/case-studies/_TEMPLATE.md`](./skills/ascend-kernel-opt/references/case-studies/_TEMPLATE.md) 到 `references/case-studies/<op-name>.md`；
- 贡献规范与自动化校验命令详见 [AGENTS.md](./AGENTS.md) 与 [CONTRIBUTING.md](./CONTRIBUTING.md)。

---

## License

[Apache License 2.0](./LICENSE)
