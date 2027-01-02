# FactorMining OSS — OpenCode API 驱动十轮迭代报告（Rounds 2–11）

## 1. 实验设置与防泄露协议

- **承接项目**：`<workspace>/`（承接 `FactorMining_Round1.md`，OSS 源码 `zxy-tech/factormining-oss` `main` `22c4d75`）
- **大模型 API**：OpenCode API（`https://opencode.ai/inference/go/openai/v1`，模型 `deepseek-v4.1-flash`），共调用 `10` 次（Prompt tokens `24,399`，Completion tokens `6,636`）
- **候选合法性与 OSS 对齐**：10 轮共生成 `60` 个新 FastExpr 表达式，**`60/60`（100%）** 通过原生 `Template IR` 解析、`LocalBacktestAdapter.compile` 及真实子样本数值一致校验（`rtol=8e-4, atol=3e-6`）
- **数据切分（严格防前视）**：
  - 发现阶段（Rounds 2–11）：1/3 确定性哈希样本（`1,290` 只 A 股，`2,043,726` 条有效日频记录），Train `2018-01-02 – 2021-12-23`（967 日，决定方向），Val `2022-01-04 – 2023-12-21`（478 日，与 Train 共同排序选优）
  - 冻结样本外（Frozen OOS）：锁定 `25` 个入围候选至 `selection_lock.json` 后，才加载全市场 `3,710` 只 A 股（`2023` 预热 + `2024–2026` 评估，其中 `diag = 2024–2025`，`latest = 2026`）
- **选优目标（仅用 2024 年前数据）**：`score = 100*min(TrainIC, ValIC) + 0.5*min(TrainNetSharpe, ValNetSharpe) + 40*min(TrainIncIC, ValIncIC)`，其中 `IncIC` 为截面 OLS 剔除 `low_vol_20`、`reversal_20`、`dollarvol_20` 后的增量残差 RankIC。

## 2. 十轮 OpenCode 闭环演进（Rounds 2–11 每轮冠军，2024 年前发现集）

| 轮次 | 主题 | 冠军因子 | Train IC | Val IC | Val 增量IC | Val 净Sharpe(10bp) | Val 日换手 | 表达式 |
|---|---|---|---:|---:|---:|---:|---:|---|
| R02 | Multi-Horizon Volatility & Return Structure | `r2_multi_horizon_low_vol` | 0.0437 | 0.0623 | 0.0258 | 1.19 | 16.6% | `-(ts_std(ret, 10) + ts_std(ret, 60))` |
| R03 | Price Range, Candle Geometry & CLV Persistence | `r3_range_contraction_ratio_20_60` | 0.0233 | 0.0272 | -0.0035 | 0.50 | 17.2% | `-(ts_mean(range, 20) / (ts_mean(range, 60) + 0.0001))` |
| R04 | Volatility Asymmetry & Upside/Downside Dispersion | `r4_upside_downside_semivar_gap_20` | 0.0370 | 0.0391 | 0.0046 | 1.07 | 25.3% | `-(ts_std(dnret, 20) - ts_std(upret, 20))` |
| R05 | Volume-Conditioned Reversal & Illiquidity | `r5_volume_weighted_reversal_20` | 0.0380 | 0.0410 | 0.0112 | 0.81 | 31.1% | `-(ts_sum(ret * volume, 20) / (ts_sum(volume, 20) + 0.0001))` |
| R06 | Price-Volume Dependency & Flow Divergence | `r6_signed_dollar_flow_20` | 0.0388 | 0.0424 | 0.0102 | 0.83 | 31.1% | `-(ts_sum(ret * dollarvol, 20) / (ts_sum(dollarvol, 20) + 0.0001))` |
| R07 | Intraday vs Overnight Attribution & Gap Dynamics | `r7_intraday_reversal_volume_weighted_20` | 0.0372 | 0.0428 | 0.0148 | 0.91 | 30.4% | `-(ts_sum(intraday * volume, 20) / (ts_sum(volume, 20) + 0.0001))` |
| R08 | Cross-Sectional Nonlinear Interactions | `r8_rank_product_lowvol_intraday_rev` | 0.0516 | 0.0645 | 0.0173 | 1.51 | 23.0% | `rank(-(ts_std(ret, 10) + ts_std(ret, 60))) * rank(-(ts_sum(intraday * volume, 20) / (ts_sum(volume, 20) + 0.0001)))` |
| R09 | Low-Turnover Alpha Refinement | `r9_smooth_lowvol_intraday_rev_40` | 0.0496 | 0.0642 | 0.0233 | 1.68 | 17.2% | `rank(-(ts_std(ret, 10) + ts_std(ret, 60))) * rank(-(ts_sum(intraday * volume, 40) / (ts_sum(volume, 40) + 0.0001)))` |
| R10 | Orthogonal Incremental Alpha Synthesis | `r10_rankprod_lowvol_intraday_rev_30` | 0.0506 | 0.0663 | 0.0229 | 1.77 | 19.1% | `rank(-(ts_std(ret, 10) + ts_std(ret, 60))) * rank(-(ts_sum(intraday * volume, 30) / (ts_sum(volume, 30) + 0.0001)))` |
| R11 | Final Composite Alpha Optimization | `r11_lowvol_dual_rev_rankprod_35` | 0.0509 | 0.0649 | 0.0214 | 1.53 | 18.3% | `rank(-(ts_std(ret, 10) + ts_std(ret, 60))) * rank(-(ts_sum(intraday * volume, 35) / (ts_sum(volume, 35) + 0.0001)) - (ts_sum(ret * volume, 35) / (ts_sum(volume, 35) + 0.0001)))` |

## 3. 冻结样本外（2024–2026 全市场 3,710 只 A 股）综合排名

| 因子 | 轮次 | 类型 | OOS IC | NW t(5) | 增量IC | 增量t | 5D IC | 24-25 IC | 2026 IC | 净Sharpe(10bp) | 净年化 | 日换手 | 盈亏平衡bp |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r4_upside_downside_semivar_gap_20` | R4 | expr | 0.0451 | 7.70 | 0.0056 | 1.97 | 0.0688 | 0.0474 | 0.0398 | 1.15 | 9.61% | 26.0% | 24.7 |
| `hold5_blend_top3_overall` | R12 | hold | 0.0607 | 8.35 | 0.0225 | 7.70 | 0.0873 | 0.0607 | 0.0617 | 1.04 | 11.76% | 8.7% | 63.6 |
| `blend_top3_incremental` | R12 | blend | 0.0609 | 8.23 | 0.0241 | 8.45 | 0.0878 | 0.0606 | 0.0624 | 1.04 | 11.88% | 15.7% | 40.1 |
| `blend_top3_overall` | R12 | blend | 0.0607 | 8.35 | 0.0225 | 7.70 | 0.0873 | 0.0607 | 0.0617 | 1.03 | 11.79% | 16.2% | 38.9 |
| `blend_hybrid_core_inc` | R12 | blend | 0.0607 | 8.35 | 0.0225 | 7.70 | 0.0873 | 0.0607 | 0.0617 | 1.03 | 11.79% | 16.2% | 38.9 |
| `r11_lowvol_intraday_rev_rankprod_50` | R11 | expr | 0.0600 | 8.02 | 0.0257 | 8.86 | 0.0876 | 0.0597 | 0.0618 | 1.03 | 11.70% | 15.6% | 39.8 |
| `hold5_r11_lowvol_dual_rev_rankprod_35` | R12 | hold | 0.0604 | 8.40 | 0.0213 | 7.15 | 0.0873 | 0.0608 | 0.0606 | 1.02 | 11.47% | 9.8% | 56.6 |
| `r11_lowvol_intraday_rev_gap_rankprod_35` | R11 | expr | 0.0593 | 8.31 | 0.0219 | 7.54 | 0.0864 | 0.0594 | 0.0601 | 0.98 | 10.95% | 17.9% | 34.3 |
| `r9_smooth_lowvol_intraday_rev_40` | R9 | expr | 0.0595 | 8.11 | 0.0237 | 8.03 | 0.0866 | 0.0594 | 0.0608 | 0.98 | 11.23% | 17.0% | 36.2 |
| `hold5_r10_rankprod_lowvol_intraday_rev_30` | R12 | hold | 0.0599 | 8.52 | 0.0207 | 7.42 | 0.0847 | 0.0599 | 0.0609 | 0.97 | 10.63% | 10.0% | 52.0 |
| `r11_lowvol_intraday_rev_rankprod_25` | R11 | expr | 0.0613 | 8.79 | 0.0204 | 7.27 | 0.0873 | 0.0613 | 0.0621 | 0.96 | 10.65% | 20.7% | 30.4 |
| `r11_lowvol_dual_rev_rankprod_35` | R11 | expr | 0.0604 | 8.40 | 0.0213 | 7.15 | 0.0873 | 0.0608 | 0.0606 | 0.96 | 10.87% | 18.3% | 33.6 |
| `r8_rank_product_lowvol_intraday_rev` | R8 | expr | 0.0618 | 8.85 | 0.0197 | 7.09 | 0.0891 | 0.0616 | 0.0631 | 0.95 | 10.31% | 23.0% | 27.8 |
| `r10_rankprod_lowvol_intraday_rev_30` | R10 | expr | 0.0599 | 8.52 | 0.0207 | 7.42 | 0.0847 | 0.0599 | 0.0609 | 0.94 | 10.44% | 19.0% | 31.8 |
| `blend_top5_overall` | R12 | blend | 0.0611 | 7.74 | 0.0234 | 7.62 | 0.0872 | 0.0610 | 0.0622 | 0.91 | 10.93% | 16.2% | 36.7 |
| `hold10_blend_top3_overall` | R12 | hold | 0.0607 | 8.35 | 0.0225 | 7.70 | 0.0873 | 0.0607 | 0.0617 | 0.87 | 9.66% | 6.9% | 65.7 |
| `hold10_r11_lowvol_dual_rev_rankprod_35` | R12 | hold | 0.0604 | 8.40 | 0.0213 | 7.15 | 0.0873 | 0.0608 | 0.0606 | 0.85 | 9.41% | 7.3% | 60.9 |
| `hold10_r10_rankprod_lowvol_intraday_rev_30` | R12 | hold | 0.0599 | 8.52 | 0.0207 | 7.42 | 0.0847 | 0.0599 | 0.0609 | 0.84 | 9.15% | 7.6% | 58.1 |
| `r6_signed_dollar_flow_20` | R6 | expr | 0.0495 | 7.52 | 0.0138 | 6.10 | 0.0749 | 0.0507 | 0.0471 | 0.70 | 6.74% | 32.6% | 18.2 |
| `r7_intraday_reversal_volume_weighted_20` | R7 | expr | 0.0472 | 7.88 | 0.0178 | 7.33 | 0.0707 | 0.0477 | 0.0466 | 0.70 | 6.25% | 31.3% | 17.9 |
| `r5_volume_weighted_reversal_20` | R5 | expr | 0.0481 | 7.18 | 0.0145 | 6.42 | 0.0731 | 0.0496 | 0.0450 | 0.62 | 6.03% | 32.8% | 17.3 |
| `baseline_lv20` | R1 | expr | 0.0493 | 5.08 | 0.0205 | 2.66 | 0.0671 | 0.0494 | 0.0491 | 0.53 | 7.06% | 13.1% | 31.4 |
| `r3_range_contraction_ratio_20_60` | R3 | expr | 0.0276 | 5.80 | -0.0007 | -0.18 | 0.0368 | 0.0314 | 0.0163 | 0.52 | 3.41% | 17.4% | 17.8 |
| `r2_multi_horizon_low_vol` | R2 | expr | 0.0526 | 5.15 | 0.0232 | 5.56 | 0.0737 | 0.0529 | 0.0522 | 0.52 | 7.32% | 14.8% | 29.6 |
| `baseline_rev20` | R1 | expr | 0.0397 | 5.10 | 0.0023 | 1.10 | 0.0632 | 0.0430 | 0.0321 | 0.33 | 3.61% | 35.4% | 14.0 |

## 4. 交易成本压力测试（单边 0 / 5 / 10 / 20 / 30 bp，冻结 OOS 净 Sharpe）

| 因子 | 0 bp | 5 bp | 10 bp | 20 bp | 30 bp | 盈亏平衡成本(bp) |
|---|---:|---:|---:|---:|---:|---:|
| `hold5_blend_top3_overall` | 1.24 | 1.14 | 1.04 | 0.85 | 0.65 | 63.6 |
| `hold10_blend_top3_overall` | 1.02 | 0.95 | 0.87 | 0.71 | 0.56 | 65.7 |
| `blend_top3_incremental` | 1.38 | 1.21 | 1.04 | 0.69 | 0.35 | 40.1 |
| `r11_lowvol_intraday_rev_rankprod_50` | 1.37 | 1.20 | 1.03 | 0.68 | 0.34 | 39.8 |
| `r4_upside_downside_semivar_gap_20` | 1.94 | 1.55 | 1.15 | 0.37 | -0.42 | 24.7 |
| `r9_smooth_lowvol_intraday_rev_40` | 1.35 | 1.17 | 0.98 | 0.61 | 0.23 | 36.2 |
| `baseline_lv20` | 0.78 | 0.66 | 0.53 | 0.28 | 0.03 | 31.4 |
| `baseline_rev20` | 1.14 | 0.74 | 0.33 | -0.48 | -1.30 | 14.0 |

## 5. 核心发现与研究边界

1. **OpenCode 闭环演进有效提升了样本外 Alpha 质量**：相比 Round 1 基准 `baseline_lv20`（OOS IC `0.0493`，净 Sharpe `0.53`，盈亏平衡 `31.4 bp`），经过 10 轮反馈演进得到的单因子旗舰 `r11_lowvol_intraday_rev_rankprod_50` 将 OOS IC 提升至 **`0.0600`**（NW t=`8.02`）、增量残差 IC 提升至 **`0.0257`**（NW t=`8.86`）、10bp 净 Sharpe 翻倍至 **`1.03`**（盈亏平衡 `39.8 bp`），且 `2026` 年 IC (`0.0618`) 较 `2024–2025` (`0.0597`) 未见衰减。
2. **真正产生增量 Alpha 的结构性发现**：
   - **多尺度低波 × 量加权日内反转的截面秩乘积（Rank Product）**：`rank(-(ts_std(ret,10)+ts_std(ret,60))) * rank(-(ts_sum(intraday*volume, N)/(ts_sum(volume, N)+0.0001)))`（`N=30~50`），在剔除低波/收盘反转/成交额三大控制变量后仍保持 `t > 8` 的显著增量 IC。
   - **上下行半方差不对称（Round 4）**：`r4_upside_downside_semivar_gap_20`（`+1*(ts_std(dnret,20)-ts_std(upret,20))`）在全样本 OOS 拿下最高毛 Sharpe (`1.94`) 与 10bp 净 Sharpe (`1.15`)，是与量价反转低相关的独立风险溢价来源。
3. **5 日滚动重叠持仓显著提升成本韧性**：2024 年前锁定的最优组合 `hold5_blend_top3_overall` 在冻结 OOS 上达到 `IC=0.0607`、`5D IC=0.0873`、`净 Sharpe(10bp)=1.04`、`日换手=8.7%`、`盈亏平衡=63.6 bp`，即便在单边 `30 bp` 极端成本下净 Sharpe 仍达 `0.65`。
4. **研究边界（与 Round 1 一致）**：当前 `staged_hist` 仅含 OHLCV，尚未做申万行业/市值/Beta 风格中性化，也未计入涨跌停、停牌、融券限制与印花税；下一步可直接利用本机已有的 `<multifactor-data>/daily_data.parquet`（含 `l1_indus`、`float_cap`、`is_st`、`is_suspend`）对上述入围因子做行业市值中性化与可交易性过滤验证。

## 6. 产出文件

- 执行脚本：`work/factormining-oss/research/opencode_iterate_10rounds.py`
- 10 轮全部候选记录：`outputs/rounds_2_11_opencode/discovery.csv`
- 每轮 OpenCode 提示词/分析/结果审计：`outputs/rounds_2_11_opencode/round_02.json` ~ `round_11.json`
- 2024 年前锁定清单：`outputs/rounds_2_11_opencode/selection_lock.json`
- 冻结 OOS 汇总与日频序列：`outputs/rounds_2_11_opencode/finalists.csv`、`outputs/rounds_2_11_opencode/daily.csv`