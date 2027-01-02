# FactorMining OSS：基于 OpenCode LLM 闭环与 Barra 风险归因的 A 股量价 Alpha 因子挖掘研究报告

> **项目仓库**：`zxy-tech/factormining-oss`（Template IR + Modified AlphaLens + OpenCode LLM Harness + Barra CNE5/CNE6）  
> **核心主线**：**系统架构设计（Data · Memory · Backtest）→ 严格字段/算子数学定义与本地迭代机制 → 10 轮闭环实证与 OOS 诊断 → Barra 风险归因与三大改进闭环（Barra-Aware Agent 纯 Alpha 跃升）**

---

## 1. 整体框架设计（System Architecture & Philosophy）

### 1.1 设计哲学：`Data · Memory · Backtest` 三大支柱
- **Data（数据底座）**：完整量化研究涵盖量价、基本面、分析师预期、舆情与另类数据；本开源版聚焦日频量价面板（`staged_hist` 3,806 股 / `multifactor-data` 5,316 股），明确界定日频量价的信息天花板。
- **Memory（核心护城河）**：基座 LLM 是可替换的通用推理算力，真正构成研究壁垒的是 Harness 内的 **Memory 系统**，体现在三个维度：
  1. **广义奖励函数**：综合跨样本稳定性、扣费净夏普、增量残差 IC、Barra 风格惩罚与池相关性门控；
  2. **因子与经验数据库维护**：增删改、进化/退化淘汰拥挤因子、去重集合与错误记忆；
  3. **回测驱动的协同进化**：不仅迭代因子表达式，更推动特征代码、算子库、Critic 诊断与研究 Skill 升级。
- **Backtest（回测引擎）**：基于开源 `AlphaLens` 修改版（`AlphaLensModifyAdapter`）与 `LocalBacktestAdapter`，严格执行防前视协议与 Barra 截面归因。

### 1.2 `factormining-oss` 四层工程架构
1. **数据接入层（`generation_two/adapters/multifactor_data.py`）**：
   - 统一抽象为 `PanelDataset(dates, assets, fields, groups)`，支持 Parquet 宽表/MultiIndex（自动映射申万行业 `l1_indus`）、零依赖 CSV 与内置演示面板三种模式。
2. **符号中间表示与编译层（`generation_two/ir/template_ir.py`）**：
   - 将 FastExpr 字符串解析为强类型 AST（`FieldRef` / `Literal` / `Call`），分离逻辑字段、规范算子名与窗口语义，在编译期拦截非法算子、越界窗口与语法错误。
3. **双引擎回测与服务层（`generation_two/adapters/`、`server/`、`frontend/alphalens/`、`plugins/`、`security/`）**：
   - **参考引擎 + 向量化加速双校验**：所有 LLM 生成的表达式先在观测子样本上用 `LocalBacktestAdapter` 逐点求值，与 pandas/numpy 向量引擎做数值一致校验（`rtol=8e-4, atol=3e-6`），确保零语义漂移；
   - **独立交互分析台**：FastAPI REST 接口（`/api/v1/alphalens/*`）+ 零 CDN 静态前端控制台，支持版本化外部私有插件契约（`plugins/`）、RBAC 鉴权与 0600 凭证隔离（`security/`）。
4. **Memory Harness 与 LLM 闭环层（`research/`）**：
   - 串联 OpenCode API（`deepseek-v4.1-flash`）、防泄露 Train/Val 评估、广义奖励与 Critic 反馈、Selection Lock 冻结与全市场 OOS / Barra 检验。

---

## 2. 本地迭代机制、字段与算子精确定义

### 2.1 本地到底在迭代什么？（四层闭环状态）
每一轮本地迭代（Round $k \to k+1$）并非盲目随机生成表达式，而是在持续更新 **4 类结构化 Memory 状态**：
1. **表达式 AST 与窗口结构**：单特征探索（R2–R7）→ 跨族非线性秩乘积（R8）→ 拉长平滑窗口降换手（R9–R11：$20\to30\to40\to50$日）→ 行业内微观结构纯 Alpha（B1–B5）；
2. **正/负反馈排行榜记忆**：每轮自动汇总 `Top-10` 综合高分因子、`Top-5` 最高增量 IC 因子（正反馈），以及高换手陷阱与高风格泄露因子（负反馈）喂给 LLM；
3. **约束与去重记忆**：维护表达式归一化去重集合 `seen_exprs`、IR/对齐错误列表（触发单次自动修复）以及纯 Alpha 池收益序列 `pool_net_pre24`（用于相关性门控）；
4. **Harness 自身演进（代码/特征/奖励迭代）**：阶段二 Barra 归因暴露朴素奖励的 Reward Hacking 后，主动迭代升级特征库（新增 `vwap_dev`/`turn`/影线）、算子库（新增 `ind_rank`）与奖励函数（$\text{Score}_{\text{R2-R11}} \to \text{Score}_{\text{Barra}}$）。

### 2.2 精确字段定义（全部严格 $t$ 日收盘可观测，无前视）

| 字段名 | 所属阶段 | 精确数学定义（基于原始 OHLCV / `amount` / `float_cap`） | 金融含义 |
|---|---|---|---|
| `ret` | R1–R11, B1–B5 | $r_{i,t} = C_{i,t}^{\text{adj}} / C_{i,t-1}^{\text{adj}} - 1$（过滤 $|r|<0.35$） | 后复权日收益率 |
| `upret` / `dnret` / `abret` | R2–R11, B1–B5 | $\max(r_{i,t}, 0)$ / $\min(r_{i,t}, 0)$ / $|r_{i,t}|$ | 上行收益、下行收益、绝对收益 |
| `intraday` / `gap` | R2–R11, B1–B5 | $C_{i,t}^{\text{raw}}/O_{i,t}^{\text{raw}} - 1$ ； $O_{i,t}^{\text{adj}}/C_{i,t-1}^{\text{adj}} - 1$ | 日内收益、隔夜跳空收益 |
| `range` / `clv` | R2–R11, B1–B5 | $(H_t - L_t)/C_t$ ； $(2C_t - H_t - L_t)/(H_t - L_t)$ | 日内振幅、收盘价位置值（CLV） |
| `dollarvol` | R2–R11 | $C_{i,t}^{\text{adj}} \cdot V_{i,t}^{\text{adj}}$ | 成交额代理 |
| `vwap_dev` | **Barra-Agent (B1–B5)** | $C_{i,t}^{\text{raw}} / (\text{Amount}_{i,t} / \text{Vol}_{i,t}) - 1$（$|x|<0.25$） | **收盘相对日内均价（VWAP）偏离** |
| `turn` | **Barra-Agent (B1–B5)** | $\text{Amount}_{i,t} / \text{FloatCap}_{i,t}$ | **日换手率** |
| `upper_shadow` / `lower_shadow` / `shadow_asym` | **Barra-Agent (B1–B5)** | $(H_t - \max(O_t,C_t))/C_t$ ； $(\min(O_t,C_t)-L_t)/C_t$ ； $\text{lower}-\text{upper}$ | 上影线、下影线与影线不对称度 |

### 2.3 规范 FastExpr 算子数学定义

| 算子类别 | 算子签名 | 精确数学与工程定义 |
|---|---|---|
| **截面算子** | `rank(x)` (`cs_rank`) | 截面百分位排名：$\frac{\text{rank}_i(x_{t,i}) - 1}{N_t - 1} \in [0, 1]$（仅在当日有效股票集上计算） |
| | `zscore(x)` (`cs_zscore`) | 截面标准化：$(x_{t,i} - \mu_t) / \sigma_t$ |
| | **`ind_rank(x)`** | **申万一级行业内百分位排名**：按 `l1_indus`（31 行业）分组独立计算 $\text{pct\_rank}$，原生行业中性 |
| **时序算子**（$n\in[2,120]$，严格因果 `min_periods=n`） | `ts_delay(x, n)` / `ts_delta(x, n)` | $x_{t-n}$ ； $x_t - x_{t-n}$ |
| | `ts_mean` / `ts_std` / `ts_sum` | 过去 $n$ 日滚动均值、样本标准差、滚动求和 |
| | `ts_min` / `ts_max` / `ts_corr(x, y, n)` | 过去 $n$ 日滚动极值、两序列滚动皮尔逊相关系数 |
| **元素算子** | `+`, `-`, `*`, `/`, `-x`, `abs(x)`, `log(x)` | 逐元素运算；`log` 仅对 $x>0$ 定义；除法加 $+10^{-4}$ 防除零 |

### 2.4 交易时间轴与广义奖励函数（阶段一）
- **严格防前视时间轴**：$t$ 日收盘计算信号 $s_{i,t}$ → $t+1$ 日收盘按五分位等权建仓（Q5 多 50%、Q1 空 50%，或 5 日重叠持仓 $w_t^{\text{hold5}}=\frac{1}{5}\sum_{k=0}^{4} w_{t-k}$）→ 目标收益 $y_{i,t}=C_{i,t+2}/C_{i,t+1}-1$，单边换手成本 $c \cdot \|w_t - w_{t-1}\|_1$（默认 $c=10\text{ bp}$）。
- **阶段一奖励函数（Rounds 2–11，仅在 Train 18–21 / Val 22–23 计算）**：
  $$\text{Score}_{\text{R2--R11}} = 100\cdot\min(\text{IC}_{\text{tr}}, \text{IC}_{\text{va}}) + 0.5\cdot\min(\text{NetSh}_{\text{tr}}, \text{NetSh}_{\text{va}}) + 40\cdot\min(\text{IncIC}_{\text{tr}}, \text{IncIC}_{\text{va}})$$

---

## 3. 实证一：10 轮 OpenCode 闭环演进与冻结 OOS 诊断

- **具体演进案例解剖**：`R1 LowVol20`（`-ts_std(ret,20)`，OOS 净 Sharpe `0.53`）→ `R2 MultiLowVol`（`-(ts_std(ret,10)+ts_std(ret,60))`，引入短长结合多尺度）→ `R7 IntraVW20`（量加权日内反转）→ `R8 RankProd`（跨族非线性秩乘积，Val IC 跃升至 `0.0645`）→ `R9–R11 Flagship50`（拉长量加权日内反转窗口 `20→30→40→50d`，日换手压降至 `15.6%`，OOS 净 Sharpe 翻倍至 **`1.03`**）→ `Hold5 Top3 + R4`（5 日重叠持仓 + 正交 `R4 SemiVarGap`，日换手降至 `8.7%`~`17.4%`，OOS 净 Sharpe 跃升至 **`1.36`**，Sortino **`2.23`**，最大回撤 `-11.22%`）。
- **深度诊断暴露的核心隐患**：
  1. **五分位多头改善但极低波尾部拥挤**：`R11` 与 `R4` 将 Q5 多头超额从 `LowVol20` 的 `+1.87%`（占比 9.1%）提升至 `+8.06%~+9.72%`（占比 26%–30%），但 `R11` 的 Q4 (`+9.88%`) 略高于 Q5 (`+8.06%`)；
  2. **市场状态暴露严重分化**：`LowVol20` 与 `R11` 在下跌日 Sharpe 极高（`+9.7~+10.5`），上涨日回撤显著（`-6.3~-8.1`），暴露强负 Beta；而 `R4` 在上涨日（`+1.79`）与下跌日（`+0.32`）均为正。

---

## 4. 实证二与实证三：Barra 风险模型构建、归因诊断与三大实质性改进

### 4.1 Barra CNE5/CNE6 风险模型精确构建（5,316 只 A 股，剔除 ST/停牌）
1. **6 大量价风格因子（按标准正交化顺序，3×MAD 去极值 + 截面标准化）**：
   - `Size` $= \ln(\text{FloatCap})$；
   - `NLSize` $= \text{orth}(\text{Size}^3 \mid \text{Size})$；
   - `Beta` $= \text{Cov}_{60}(r_i, r_m)/\text{Var}_{60}(r_m)$（$r_m$ 为流通市值加权市场收益）；
   - `Momentum` $= C_{t-20}/C_{t-120} - 1$（跳过近 20 日剔除短期反转）；
   - `ResVol` $= \text{orth}(\sigma_{60}(r_i - \beta_i r_m) \mid \text{Beta}, \text{Size})$；
   - `Liquidity` $= \text{orth}(\ln\overline{\text{turn}}_{20} \mid \text{Size})$。
2. **每日截面 $\sqrt{\text{FloatCap}}$ 加权 WLS 回归与收益归因恒等式**（中位数 $R^2 = 30.4\%$）：
   $$r_{i,t+1} = \sum_{k=1}^{6} X_{i,t}^{(k)} f_{k,t+1} + \sum_{j=1}^{31} I_{i,t}^{(j)} g_{j,t+1} + \varepsilon_{i,t+1}$$
   $$w_t^\top r_{t+1} = \underbrace{\sum_{k=1}^{6}(w_t^\top X_t^{(k)}) f_{k,t+1}}_{\text{风格收益}} + \underbrace{\sum_{j=1}^{31}(w_t^\top I_t^{(j)}) g_{j,t+1}}_{\text{行业收益}} + \underbrace{w_t^\top \varepsilon_{t+1}}_{\text{纯特质 Alpha}}$$
3. **归因揭露的真相**：
   - `Base: LowVol20` **83.3%** 收益来自风格敞口（纯 Alpha `t=1.21` 不显著），全 Barra 中性后净 Sharpe 跌至 **`-0.70`**；
   - `R11: Flagship50` 在**行业+市值中性**下高达 **`2.06`**（`Top3+R4` 达 **`2.19`**），但全 Barra 中性后降至 **`-0.06`**（约 75% 来自 `ResVol`/`Liquidity` 风格）；
   - `R4` 与 `R7` 含 **56.0%–61.4% 纯特质 Alpha**（纯 Alpha Sharpe `2.35–2.52`, `t=4.40–4.86`），全 Barra 中性后仍稳健存活（`+0.85` / `+0.68`，2024 OOS `+2.05` / `+1.09`）。

### 4.2 基于 Barra 诊断实施的三大实质性改进（Before vs. After）

| 改进维度 | 改进前（朴素 10 轮 Agent） | 改进后（Barra-Aware Agent） | 解决的核心痛点 |
|---|---|---|---|
| **① 评估架构改进**<br/>（事后检验 → 环内前置投影） | 候选先按原始信号回测打分，全流程结束后才做 Barra 归因 | 每日预计算投影算子 $P_t = (X_t^\top X_t + \lambda I)^{-1} X_t^\top$，**每个候选在打分前强制剥离全部 6 风格 + 31 行业** | 彻底堵死“靠低波/低换手刷高分”的 Reward Hacking 漏洞 |
| **② 奖励与 Critic 改进**<br/>（原始 IC → 纯 Alpha + 双门控） | 原始 IC 权重（100）主导，仅用 3 个简单控制项，无风格暴露惩罚 | 升级为 $\text{Score}_{\text{Barra}}$：直指 Full-Barra 5d 10bp 净 Sharpe，叠加 $|\text{Exp}_{\text{RV}}|>0.5$ 惩罚与 $\rho_{\text{pool}}>0.55$ 相关性门控，每轮向 Critic 通报风格泄露 | 强制 Agent 放弃低波拥挤区，转向正交纯 Alpha 探索 |
| **③ 特征与算子空间改进**<br/>（波动率空间 → 微观结构空间） | 仅开放基础 OHLCV 衍生特征与全市场 `rank` | 定向新增 `vwap_dev`、`turn`、上下影线与申万行业内排名算子 **`ind_rank(x)`** | 为 Agent 提供与 Barra 风格天然正交的微观结构武器 |

### 4.3 改进后的实证跃升（Full-Barra 6 风格 + 31 行业全中性化，5d 重叠，10bp 扣费）
- 新挖出零 `ResVol` 暴露微观结构纯 Alpha：`-ind_rank(ts_mean(vwap_dev, 20))`（ResVol `-0.06`，2023 Val **`+1.01`**）、`-ind_rank(ts_mean(vwap_dev - ts_mean(vwap_dev, 30), 30))`（ResVol `+0.05`，2023 Val **`+1.12`**）、`+ind_rank(ts_mean(gap - intraday, 10))`（2023 Val **`+0.79`**，冻结 2024 OOS **`+0.58`**）。
- **端到端对比**：Full-Barra 中性净 Sharpe 从 **`-0.66`**（R1 基准）→ **`-0.10`**（朴素 10 轮 Agent）跃升至 **`+0.95`**（Barra-Aware 纯 Alpha 池，MDD `-4.07%`，BE `17.6 bp`），最难年份 2023 Val 由 `-1.49` 翻正至 **`+0.49`**，冻结 2024 OOS 达 **`+1.28`**！

---

## 5. 核心洞见与落地建议
1. **大模型泛化能力决定假设上限**：参数量更大、推理更强的基座模型在复杂算子组合与金融直觉抽象上优势显著；
2. **Harness 的 Memory 才是 Agent 挖因子的真正护城河**：大模型本身可随时替换，真正沉淀下来并拉开 `-0.10 → +0.95` 代差的，是广义奖励函数、数据库优胜劣汰与回测反馈驱动的代码/特征/Skill 协同进化；
3. **双引擎配置与数据破局**：指数增强（行业+市值中性）主配 `Top3+R4`（净 Sharpe **`2.19`**）；严格全中性对冲主配 `Barra-Agent 纯 Alpha 池`（全样本 **`0.95`** / 2024 OOS **`1.28`**）；突破纯日频量价天花板需进一步引入高频订单流、基本面、分析师与另类数据。
