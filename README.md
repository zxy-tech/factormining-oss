<div align="center">

# FactorMining OSS

**开源 LLM 驱动的量化因子研究框架 —— 以 `Data · Memory · Backtest` 与 Barra 风险归因为核心**

[![License: MIT](https://img.shields.io/badge/License-MIT-1B365D.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2B6CB0.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg?logo=fastapi&logoColor=white)](generation_two/server/oss_app.py)
[![OpenCode LLM](https://img.shields.io/badge/LLM%20闭环-OpenCode%20API-0F766E.svg)](research/opencode_iterate_10rounds.py)
[![Barra CNE5/CNE6](https://img.shields.io/badge/风险模型-Barra%206风格%20%2B%2031行业-B91C1C.svg)](research/stage2_barra_analysis.py)
[![学术汇报 PPT](https://img.shields.io/badge/Beamer%20PPT-PDF-6D28D9.svg)](reports/beamer/FactorMining_OSS_Beamer.pdf)

[设计哲学](#设计哲学data--memory--backtest) · [Baseline 与模型定义](#baseline-与核心模型定义) · [因子迭代与实证结果](#因子迭代与实证结果冻结-oos) · [30秒快速上手](#30-秒快速上手零数据开箱即用) · [API 与部署](#rest-api-速查) · [研究报告与 PPT](#研究报告与-beamer-ppt)

</div>

---

## 项目概览

**FactorMining OSS** 是一套平台无关、严格防前视泄露的开源量化因子研究与 AlphaLens Modified 分析框架。它将**统一符号中间表示（`Template IR`）**、**开源修改版 `AlphaLens` 回测引擎**、**Barra CNE5/CNE6 截面风险归因**以及 **OpenCode LLM 闭环假设演进**整合为可审计、可复现的完整流水线。

无需准备外部行情数据即可 **30 秒本地启动交互式 AlphaLens 因子分析台**，同时提供基于全市场 A 股（3,710–5,316 只股票）的端到端实证主线：

> **Round 1 静态基准 → 10 轮 OpenCode 闭环搜索 → 深度 OOS 诊断 → Barra 归因揭露伪 Alpha → 升级 Memory Harness（Barra-Aware Agent）实现纯特质 Alpha 跃升。**

![AlphaLens Modified 因子分析台预览](docs/images/alphalens-console.png)

> 上图为默认内置演示面板（`demo_multifactor_panel`，90 交易日 × 30 标的）下的实时渲染效果：零 CDN / 零前端构建依赖，支持表达式即时求值、多周期 RankIC / ICIR 统计、分组平均收益、RankIC 时序图与多空累计收益曲线。

---

## 设计哲学：`Data · Memory · Backtest`

```mermaid
flowchart LR
    D["<b>1. Data（数据底座）</b><br/>日频量价（开源范围）<br/>基本面 · 分析师 · 舆情 · 另类"] --> M["<b>2. Memory（核心护城河）</b><br/>广义奖励函数（风控/相关性门控）<br/>因子库增删与进化/退化维护<br/>表达式 · 代码 · Skill · Critic 协同演进"]
    M --> B["<b>3. Backtest（回测引擎）</b><br/>AlphaLens 修改版适配器<br/>Template IR 数值一致校验<br/>Barra CNE5/CNE6 截面归因"]
    B -- "闭环反馈进化<br/>（正/负指标 · 风格泄露 · 池相关性）" --> M
```

- **Data（信息边界）**：完整量化研究涵盖量价、基本面、分析师预期、舆情与另类数据；本开源版本聚焦**日频量价 Parquet/CSV 面板**，使纯 Alpha 的信息上限清晰可复现。
- **Memory（Agent 挖因子的真正护城河）**：基座 LLM 本身是可替换的通用推理引擎，真正构成研究复利的是 Harness 内的 **Memory 系统**：
  1. **广义奖励函数**：综合跨样本稳定性 $\min(\text{Train}, \text{Val})$、扣费净 Sharpe、增量残差 IC、Barra 风格暴露惩罚与纯 Alpha 池相关性门控；
  2. **演化数据库维护**：持续执行因子库增添/删减、拥挤信号退化淘汰与高效字段算子探索；
  3. **回测驱动协同进化**：归因教训不仅更新因子表达式，还推动特征代码（如新增 `vwap_dev`、`turn`、`ind_rank`）、Critic 诊断与研究 Skill 升级。
- **Backtest（严格防泄露引擎）**：基于 `AlphaLensModifyAdapter` 与 `LocalBacktestAdapter` 数值一致性校验（`rtol=8e-4`），支持边界 purge、0–30 bp 成本压力测试与每日 $\sqrt{\text{流通市值}}$（`float_cap`）加权 Barra WLS 归因。

---

## Baseline 与核心模型定义

### 1. Baseline 基准因子与防泄露实验协议

* **Round 1 静态基准（同时作为阶段一增量残差控制项）**：
  * `LowVol20`：`-ts_std(ret, 20)`（20 日低波动基准）
  * `Rev20`：20 日短期反转基准
  * `DollarVol20`：20 日成交额流动性基准
* **严格防前视回测协议**：

| 实验阶段 | 数据集与股票池 | 切分协议（严格防前视） | 回测与风控口径 |
| :--- | :--- | :--- | :--- |
| **Round 1 基准** | `staged_hist`（3,806 股，2017–2026） | Train 18–21 / Val 22–23 / Test 24–26（边界 6 日 purge） | `t` 日收盘算信号、`t+1` 收盘建仓、`C[t+2]/C[t+1]-1`，五分位等权多空，单边 10 bp |
| **Rounds 2–11（朴素 Agent）** | 发现集：1/3 确定性哈希（1,290 股）；冻结 OOS：全市场 3,710 股 | 全部 10 轮生成与选优仅看 2018–2023，锁定 `selection_lock.json` 后评估 2024–2026 | 60/60 候选表达式 100% 通过 `Template IR` + `LocalBacktestAdapter` 数值对齐校验 |
| **Stage 2（Barra 归因）** | `multifactor-data`（5,316 股，2021–2024） | 全样本 2021–2024（887 日）+ 冻结 2024 OOS（239 日） | 剔除 ST/停牌/零量；6 大 Barra 风格 + 31 申万一级行业；每日 $\sqrt{\text{流通市值}}$（`float_cap`）加权截面 WLS（中位数 $R^2 = 30.4\%$） |
| **Stage 2.5（Barra-Aware Agent）** | `multifactor-data`（5,316 股，剔除 ST/停牌） | Train 21–22（401 日）/ Val 23（237 日）选优锁定 → **冻结 2024 OOS（239 日）** | 奖励直指 **Full-Barra 中性化后 5 日重叠 10 bp 净 Sharpe** + 纯 Alpha 池相关性门控；开放 `vwap_dev`、`turn`、影线与行业内排名 `ind_rank(x)` |

### 2. Barra 风险模型与两代广义奖励函数定义

* **Barra CNE5/CNE6 风险模型**：包含 6 大量价风格（`Size`、`NLSize`、`Beta`、`Momentum`、`ResVol`、`Liquidity`，3×MAD 去极值标准化）与 31 个申万一级行业哑变量。
* **阶段一广义奖励函数（Rounds 2–11，仅在 Train/Val 上计算）**：

$$
\text{Score}_{\text{R2-R11}} = 100 \cdot \min(\text{IC}_{\text{tr}}, \text{IC}_{\text{va}}) + 0.5 \cdot \min(\text{NetSh}_{\text{tr}}, \text{NetSh}_{\text{va}}) + 40 \cdot \min(\text{IncIC}_{\text{tr}}, \text{IncIC}_{\text{va}})
$$

  > 其中 $\min(\text{Train}, \text{Val})$ 抑制过拟合，$\text{NetSh}$ 为扣 10 bp 成本后净夏普（压制高换手陷阱），$\text{IncIC}$ 为截面 OLS 剔除 `LowVol20`、`Rev20`、`DollarVol20` 后的增量残差 RankIC。

* **阶段 2.5 升级版 Barra-Aware 奖励函数（消除低波风格 Reward Hacking）**：

$$
\text{Score}_{\text{Barra}} = 100 \min(\text{IC}_{\text{tr}}^{\text{FB}}, \text{IC}_{\text{va}}^{\text{FB}}) + 1.5 \min(\text{NetSh}_{\text{tr}}^{\text{FB}}, \text{NetSh}_{\text{va}}^{\text{FB}}) - 1.5\max(0, \rho_{\text{pool}} - 0.55) - 0.5\max(0, |\text{Exp}_{\text{RV}}| - 0.5)
$$

  > 先对候选因子做全 Barra 中性化（$\text{FB}$），叠加纯 Alpha 池最大相关性门控 $\rho_{\text{pool}}$ 与 `ResVol` 暴露惩罚 $\text{Exp}_{\text{RV}}$。

---

## 因子迭代与实证结果（冻结 OOS）

### 1. 代表性迭代演进公式一览（FastExpr）

| 轮次与因子名 | FastExpr 精确表达式（已乘训练集方向） | 经济直觉与演进定位 |
| :--- | :--- | :--- |
| R1 基准 `LowVol20` | `-ts_std(ret, 20)` | 经典 20 日低波动基准（高风格暴露） |
| R2 `MultiLowVol` | `-(ts_std(ret, 10) + ts_std(ret, 60))` | 短长结合多尺度低波，超越单窗口基准 |
| **R4 `SemiVarGap`** | `ts_std(dnret, 20) - ts_std(upret, 20)` | **上下行半方差差**：尾部不对称反转，天然低 Beta，纯 Alpha 占比 **56.0%** |
| **R7 `IntraVW-Rev`** | `-ts_sum(intraday*volume,20)/(ts_sum(volume,20)+1e-4)` | **20 日量加权日内反转**：捕捉日内筹码派发压力，纯 Alpha 占比 **61.4%** |
| R8 跨族交互 | `rank(-(ts_std(ret,10)+ts_std(ret,60))) * rank(IntraVW20)` | 非线性截面秩乘积，OOS IC 跃升至 `0.060` |
| **R11 `Flagship50`** | `rank(-(ts_std(ret,10)+ts_std(ret,60))) * rank(-ts_sum(intraday*volume,50)/(ts_sum(volume,50)+1e-4))` | **十轮单因子旗舰**：拉长窗口至 50 日将日换手压至 `15.6%`，行业市值中性净 Sharpe **2.06** |
| **Barra-Agent B1/B2** | `-ind_rank(ts_mean(vwap_dev, 20))` | **行业内 VWAP 偏离反转**：`ResVol` 暴露仅 `-0.06`，2023 Val Full-Barra 净 Sharpe **+1.01** |
| **Barra-Agent B5** | `-ind_rank(ts_mean(vwap_dev - ts_mean(vwap_dev, 30), 30))` | **行业内 VWAP 偏离均值回归**：`ResVol` 暴露 `+0.05`，2023 Val Full-Barra 净 Sharpe **+1.12** |
| **Barra-Agent B2 (隔夜/日内)** | `+ind_rank(ts_mean(gap - intraday, 10))` | **隔夜-日内收益背离**：2023 Val **+0.79**，冻结 2024 OOS **+0.58** |

### 2. 冻结 2024–2026 OOS 核心绩效（全市场 3,710 只 A 股，单边 10 bp）

| 策略 / 因子 | 来源 | OOS IC (NW $t$) | 增量 IC ($t$) | 5D IC | 20D IC | 10 bp 净 Sharpe | Sortino | 最大回撤 | 日换手 | 盈亏平衡 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base: LowVol20` | Round 1 | 0.0493 (5.08) | 0.0205 (2.66) | 0.0671 | 0.0820 | 0.53 | 0.88 | -16.28% | 13.1% | 31.4 bp |
| `Base: Rev20` | Round 1 | 0.0397 (5.10) | 0.0023 (1.10) | 0.0632 | — | 0.33 | 0.48 | -18.77% | 35.4% | 14.0 bp |
| **`R11: Flagship50`** | OpenCode R11 | **0.0600** (8.02) | **0.0257** (**8.86**) | **0.0876** | **0.1057** | **1.03** | 1.70 | -12.78% | 15.6% | 39.8 bp |
| **`R4: SemiVarGap`** | OpenCode R4 | 0.0451 (7.70) | 0.0056 (1.97) | 0.0688 | 0.0771 | **1.15** | 1.72 | -11.31% | 26.0% | 24.7 bp |
| **`Hold5 Top3 Blend`** | 锁定 Pre-2024 | **0.0607** (8.35) | 0.0225 (7.70) | **0.0873** | **0.1069** | **1.04** | 1.75 | -11.94% | **8.7%** | **63.6 bp** |
| **`Combo: Hold5 + R4`** | 正交 50/50 | 0.0529 | 0.0140 | — | — | **1.36** | **2.23** | **-11.22%** | 17.4% | — |

### 3. Barra 风格归因与中性化验真（2021–2024，5,316 只 A 股）

| 因子 | Beta / ResVol / Liq 暴露 | 纯 Alpha 占比（21–24） | 纯 Alpha Sharpe ($t$) | 行业+市值中性 5d 净 Sharpe | 全 Barra 中性 5d 净 Sharpe（21–24 / 2024 OOS） |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `Base: LowVol20` | -0.52 / **-0.95** / **-0.99** | **16.7%** | 0.65 (1.21, 不显著) | 1.63 | **-0.70** / +0.70 |
| `R11: Flagship50` | -0.37 / **-1.02** / **-0.96** | 21.8% | 1.05 (1.95) | **2.06** | **-0.06** / +0.78 |
| `Top3 Blend` | -0.38 / -0.97 / -0.96 | 24.8% | 1.17 (2.23) | **2.10** | +0.10 / +0.62 |
| `Top3 + R4 (50/50)` | -0.25 / -0.73 / -0.77 | 36.7% | 1.84 (3.48) | **2.19**（MDD -4.97%） | +0.23 / +0.98 |
| **`R4: SemiVarGap`** | **-0.04** / -0.27 / -0.35 | **56.0%** | **2.35 (4.40)** | **1.98**（MDD -3.10%） | **+0.85** / **+2.05** |
| **`R7: IntraVW-Rev`** | **-0.03** / -0.31 / -0.46 | **61.4%** | **2.52 (4.86)** | **1.96**（MDD -3.99%） | **+0.68** / **+1.09** |

### 4. Barra-Aware Agent 5 轮强化：全风格中性纯 Alpha 端到端跃升

| 演进阶段 | 2023 Val（最难纯 Alpha 年） | 冻结 2024 OOS | 全样本 2021–2024 | 全样本最大回撤 | 盈亏平衡 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| R1 基准：`LowVol20` | -1.89 | +0.72 | **-0.66** | -6.91% | 5.6 bp |
| 朴素 10 轮 Agent：`R11` | -1.49 | +0.79 | **-0.10** | -4.36% | 9.2 bp |
| **Barra-Aware Agent 纯 Alpha 池（R4+R7+B2）** | **+0.49** | **+1.28** | **+0.95** | **-4.07%** | **17.6 bp** |

### 5. 核心实证图表总览

<table>
  <tr>
    <td><img src="reports/figures/fig1_evolution_10rounds.png" alt="10 轮闭环演进"/></td>
    <td><img src="reports/figures/fig2_oos_nav_drawdown.png" alt="冻结样本外净值与回撤"/></td>
  </tr>
  <tr>
    <td align="center"><b>图 1.</b> 10 轮 OpenCode 闭环演进（60/60 合法 IR）</td>
    <td align="center"><b>图 2.</b> 冻结 2024–2026 OOS 净值与回撤（10 bp）</td>
  </tr>
  <tr>
    <td><img src="reports/figures/fig7_barra_return_attribution.png" alt="Barra 截面收益归因"/></td>
    <td><img src="reports/figures/fig9_barra_aware_agent_upgrade.png" alt="Barra-Aware Agent 纯 Alpha 跃升"/></td>
  </tr>
  <tr>
    <td align="center"><b>图 7.</b> Barra CNE5/CNE6 收益归因（纯 Alpha vs 风格）</td>
    <td align="center"><b>图 9.</b> 朴素 Agent vs Barra-Aware Agent 纯 Alpha 跃升</td>
  </tr>
</table>

> **分场景实盘配置建议**：A 股指数增强（仅控行业+市值中性）可主配 `Top3 + R4`（5d 净 Sharpe **`2.19`**，MDD `-4.97%`，盈亏平衡 `44.2 bp`）；严格全 Barra 中性对冲可主配 `Barra-Agent 纯 Alpha 池`（全样本净 Sharpe **`0.95`**、2024 OOS **`1.28`**、MDD `-4.07%`）。

---

## 30 秒快速上手（零数据开箱即用）

### 1. 启动独立 AlphaLens 因子分析台（内置演示面板）

不传 `--data-dir` 时，服务会自动加载内置合成多因子面板（`demo_multifactor_panel`），无需任何外部数据即可启动体验：

```bash
# 1. 创建虚拟环境并安装核心依赖
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. 构建独立静态前端（零 Node.js / 零外部打包器依赖）
.venv/bin/python frontend/alphalens/build.py --out frontend/alphalens/dist

# 3. 启动本地服务（默认加载内置演示面板；挂载真实数据可加 --data-dir /path/to/multifactor-data）
.venv/bin/python run_server.py
# 浏览器打开 http://127.0.0.1:8765/
```

### 2. 自定义数据集格式约定

通过 `--data-dir` 或环境变量 `FACTORMINING_MULTIFACTOR_DATA_DIR` 指定数据目录，加载器（[multifactor_data.py](generation_two/adapters/multifactor_data.py)）按以下顺序自动识别：

| 模式 | 文件约定 | 结构说明 |
| :--- | :--- | :--- |
| **Parquet 模式（推荐）** | `closepricehfq.parquet`、`daily_data.parquet` | `closepricehfq.parquet` 为宽表（索引=日期，列=标的）；`daily_data.parquet` 为二级 MultiIndex `(date, asset)`，自动加载 OHLCV、`amount`、`float_cap`、`total_cap` 及 `l1_indus`（映射为 `industry` 分组）。 |
| **CSV 轻量模式** | `examples/price_data.csv`（可选 `examples/factor_data.csv`） | 仅需 Python 标准库（零 `pandas`/`pyarrow` 依赖），需含 `date` 与标的列（`instrument`/`asset`/`code`），其余数值列自动作为逻辑字段加载。 |
| **内置演示模式（默认）** | 无需配置 | 自动生成 90 交易日 × 30 标的合成面板（含 `close`、`volume`、`amount`、`total_cap` 与 5 个 `industry` 分组）。 |

### 3. 复现 OpenCode LLM + Barra 完整研究流水线

```bash
.venv/bin/pip install -r research/requirements-research.txt
export OPENCODE_API_KEY="your_opencode_api_key"

# (1) 10 轮 OpenCode 闭环挖掘 + 冻结 OOS 评估
.venv/bin/python research/opencode_iterate_10rounds.py \
  --data /path/to/staged_hist --out ./outputs/rounds_2_11_opencode --model deepseek-v4.1-flash

# (2) 阶段一深度 OOS 诊断与出图（fig1–fig5）
FACTORMINING_HIST_DIR=/path/to/staged_hist FACTORMINING_OUTPUTS_DIR=./outputs \
  .venv/bin/python research/stage1_deep_analysis.py

# (3) 阶段二 Barra CNE5/CNE6 风格归因与中性化（fig6–fig8）
FACTORMINING_MULTIFACTOR_DIR=/path/to/multifactor-data FACTORMINING_OUTPUTS_DIR=./outputs \
  .venv/bin/python research/stage2_barra_analysis.py

# (4) 阶段 2.5 Barra-Aware Agent 5 轮纯 Alpha 强化（fig9）
FACTORMINING_MULTIFACTOR_DIR=/path/to/multifactor-data FACTORMINING_OUTPUTS_DIR=./outputs \
  .venv/bin/python research/stage2_5_barra_aware_agent.py
```

---

## 内置因子示例、算子与 REST API 速查

### 内置控制台预设因子（`ALPHALENS_PRESETS`）

| ID | 名称 | 表达式 | 说明 |
| :--- | :--- | :--- | :--- |
| `mom_5` | 5日均价动量排名 | `rank(ts_mean(close, 5))` | 短周期价格均值截面百分位排名 |
| `rev_5` | 5日短期反转 | `-rank(ts_delta(close, 5))` | 5日价格变动反向排名 |
| `vol_corr_10` | 10日量价相关性 | `rank(ts_corr(close, volume, 10))` | 收盘价与成交量 10 日滚动相关性排名 |
| `ind_neutral_mom` | 行业中性化动量 | `group_neutralize(zscore(ts_delta(close, 10)), industry)` | 按行业中性化的 10 日动量 Z-Score |

**支持的核心算子**：截面/分组（`rank`、`zscore`、`group_neutralize`）、时序窗口（`ts_mean`、`ts_std`、`ts_delta`、`ts_delay`、`ts_corr`、`ts_sum`、`ts_min`、`ts_max`）、数学运算（`+` `-` `*` `/` `pow` `abs` `log` `sign` `signed_power`）。

### REST API 速查

服务端提供版本化 JSON 接口（见 [api_alphalens.py](generation_two/server/api_alphalens.py)），便于脚本或 LLM Agent 直接集成：

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /api/v1/health` | 健康检查，返回服务状态与 API 版本 |
| `GET /api/v1/alphalens/meta` | 返回当前适配器引擎、数据源、起止日期、支持算子与可用字段 |
| `GET /api/v1/alphalens/presets` | 获取内置因子预设列表 |
| `POST /api/v1/alphalens/evaluate` | 提交因子表达式（或 `template_ir` JSON），返回完整 Tear-Sheet 评估结果 |

```bash
curl -s -X POST http://127.0.0.1:8765/api/v1/alphalens/evaluate \
  -H "Content-Type: application/json" \
  -d '{"expression": "-rank(ts_delta(close, 5))", "periods": [1, 5, 10, 20], "quantiles": 5, "delay": 1, "truncation": 0.08}'
```

---

## 私有部署、安全鉴权与插件扩展

仓库已内置 Docker Compose、Nginx 配置与环境变量模板（见 [deploy/private/](deploy/private/)）：

```bash
cp deploy/private/.env.example deploy/private/.env
# 编辑 deploy/private/.env，填入真实 Token 与挂载路径（切勿提交 .env）
docker compose -f deploy/private/docker-compose.yml up -d --build
```

| 核心环境变量 | 作用 |
| :--- | :--- |
| `FACTORMINING_MULTIFACTOR_DATA_DIR` | 指定本地多因子数据目录（等价于 `--data-dir`） |
| `FACTORMINING_AUTH_TOKENS` | 启用多角色 RBAC 鉴权，格式 `token1:admin,token2:operator,token3:viewer`（未配置时默认关闭） |
| `FACTORMINING_API_TOKEN` | 单 Token 快捷鉴权（支持 `Authorization: Bearer`、`X-API-Key` 或 `?token=`） |
| `FACTORMINING_PLUGIN_PATHS` | 挂载外部私有插件目录（自定义策略、Prompt 或适配器，核心零反向依赖） |
| `FACTORMINING_HOME` / `FACTORMINING_PROFILE` | 运行期数据根目录与多环境 Profile 隔离 |
| `FACTORMINING_CORS_ORIGINS` | 独立前端跨域部署时允许的 Origin 列表 |

---

## 研究报告与 Beamer PPT

- **学术汇报 PPT（Beamer PDF）**：[`reports/beamer/FactorMining_OSS_Beamer.pdf`](reports/beamer/FactorMining_OSS_Beamer.pdf)（[XeLaTeX 源码](reports/beamer/FactorMining_OSS_Beamer.tex)）
- **端到端总报告**：[`reports/Project_Final_Report.md`](reports/Project_Final_Report.md)
- **分阶段详细报告**：[Round 1 基准](reports/FactorMining_Round1.md) · [Rounds 2–11 闭环演进](reports/FactorMining_Rounds2_11_OpenCode.md) · [Stage 1 深度 OOS 诊断](reports/Stage1_Data_Analysis.md) · [Stage 2 Barra 归因](reports/Stage2_Barra_Analysis.md)

---

## 仓库目录结构

```text
factormining-oss/
├── generation_two/                  # 开源核心引擎
│   ├── ir/                          # Template IR 与 FastExpr AST 解析器
│   ├── adapters/                    # LocalBacktestAdapter、AlphaLensModifyAdapter 与数据加载器
│   ├── plugins/                     # 版本化外部私有插件契约与注册表
│   ├── security/ & infra/           # RBAC 鉴权、0600 凭证隔离、Profile 与崩溃恢复
│   └── server/                      # FastAPI 后端（oss_app.py 与 /api/v1/alphalens/*）
├── frontend/alphalens/              # 独立零 CDN AlphaLens 因子分析前端
├── research/                        # 端到端 OpenCode LLM + Barra 归因研究脚本
├── reports/                         # 实证报告、9 张高清图表、CSV 结果、锁定文件与 Beamer PPT
├── deploy/private/                  # 私有化部署 Dockerfile、docker-compose.yml 与 nginx.conf
├── run_server.py                    # 启动独立 AlphaLens 因子分析服务
└── requirements.txt
```

---

## 免责声明与开源协议

本仓库所有回测与归因结果仅用于**量化研究方法论验证**，不构成任何投资建议。实盘 A 股交易摩擦（涨跌停排队成交、融券券源成本、市场冲击与印花税）不在当前研究口径范围内，原始行情 Parquet 数据文件均未提交至本仓库。

本项目基于 [MIT License](LICENSE) 开源。
