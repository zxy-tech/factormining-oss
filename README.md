<div align="center">

# FactorMining OSS

**An Open-Source LLM-Driven Quantitative Factor Research Framework — Built Around `Data · Memory · Backtest` & Barra Risk Attribution**

[![License: MIT](https://img.shields.io/badge/License-MIT-1B365D.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2B6CB0.svg)](https://www.python.org/)
[![OpenCode LLM](https://img.shields.io/badge/LLM%20Loop-OpenCode%20API-0F766E.svg)](research/opencode_iterate_10rounds.py)
[![Barra CNE5/CNE6](https://img.shields.io/badge/Risk%20Model-Barra%206%20Styles%20%2B%2031%20Ind-B91C1C.svg)](research/stage2_barra_analysis.py)
[![Research Slides](https://img.shields.io/badge/Academic%20Slides-Beamer%20PDF-6D28D9.svg)](reports/beamer/FactorMining_OSS_Beamer.pdf)

[Design Philosophy](#-design-philosophy-data--memory--backtest) · [Empirical Benchmarks](#-empirical-benchmarks-frozen-oos) · [Key Visuals](#-key-empirical-visuals) · [Quick Start](#-quick-start) · [Reports & Slides](#-research-reports--beamer-deck)

</div>

---

## Overview

**FactorMining OSS** is a platform-agnostic, strictly leak-free quantitative alpha research framework. It bridges **symbolic factor IR (`Template IR`)**, a **modified open-source `AlphaLens` backtest engine**, **Barra CNE5/CNE6-style cross-sectional risk attribution**, and **closed-loop LLM hypothesis generation (OpenCode API)**.

Rather than treating LLM alpha mining as a black-box prompt script, this repository demonstrates a complete, auditable empirical arc on China A-share daily panels (3,710–5,316 stocks):

> **Round 1 Static Baselines → 10-Round OpenCode Closed-Loop Search → Deep OOS Diagnostics → Barra Attribution Exposing Style Beta → Upgrading the Memory Harness (Barra-Aware Agent) for Pure Idiosyncratic Alpha.**

---

## Design Philosophy: `Data · Memory · Backtest`

```mermaid
flowchart LR
    D["<b>1. Data</b><br/>Price-Volume (OSS)<br/>Fundamentals · Analysts<br/>Sentiment · Alternative"] --> M["<b>2. Memory (Core Moat)</b><br/>Generalized Reward Function<br/>Evolutionary Factor DB<br/>Code, Skill & Critic Evolution"]
    M --> B["<b>3. Backtest</b><br/>Modified AlphaLens Engine<br/>Template IR Parity Check<br/>Barra CNE5/CNE6 Attribution"]
    B -- "Closed-Loop Feedback<br/>(Pos/Neg Metrics, Style Leakage, Pool Corr)" --> M
```

- **Data (Information Boundary)**: Complete quant research spans price-volume, fundamentals, analyst estimates, sentiment, and alternative data. This OSS release focuses on **daily price-volume Parquet panels** (making the pure-alpha information ceiling transparent and reproducible).
- **Memory (The True Moat of Agentic Factor Mining)**: Base LLMs are interchangeable compute; durable alpha comes from what the **Harness Memory** accumulates:
  1. **Generalized Reward System**: Multi-objective scoring combining cross-split stability $\min(\text{Train}, \text{Val})$, post-cost Net Sharpe, incremental residual IC, Barra style exposure penalties, and pool correlation gating.
  2. **Evolutionary Database Maintenance**: Continuous addition/pruning, evolution/degradation of crowded signals, and efficient field/operator exploration.
  3. **Feedback-Driven Co-Evolution**: Backtest attribution upgrades not only factor expressions, but also **feature code** (e.g., `vwap_dev`, `turn`, `ind_rank`), **Critic diagnostics**, and **research skills**.
- **Backtest (Strict Anti-Leakage Engine)**: Built on a modified open-source `AlphaLens` adapter (`AlphaLensModifyAdapter`) + `LocalBacktestAdapter` numerical parity verification (`rtol=8e-4`), chronological purge boundaries, 0–30 bp cost stress tests, and daily $\sqrt{\text{float\_cap}}$-weighted Barra WLS attribution.

---

## Empirical Benchmarks (Frozen OOS)

### 1. Frozen 2024–2026 OOS (3,710 A-Shares, 10 bp One-Way Cost)

| Strategy / Factor | Source | OOS IC (NW $t$) | Inc. Residual IC ($t$) | 5D IC | 20D IC | Net Sharpe (10bp) | Max DD | Daily TO | Break-Even |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base: LowVol20` | Round 1 | 0.0493 (5.08) | 0.0205 (2.66) | 0.0671 | 0.0820 | 0.53 | -16.28% | 13.1% | 31.4 bp |
| `Base: Rev20` | Round 1 | 0.0397 (5.10) | 0.0023 (1.10) | 0.0632 | — | 0.33 | -18.77% | 35.4% | 14.0 bp |
| `R11: Flagship50` | OpenCode R11 | **0.0600** (8.02) | **0.0257** (**8.86**) | **0.0876** | **0.1057** | **1.03** | -12.78% | 15.6% | 39.8 bp |
| `R4: SemiVarGap` | OpenCode R4 | 0.0451 (7.70) | 0.0056 (1.97) | 0.0688 | 0.0771 | **1.15** | -11.31% | 26.0% | 24.7 bp |
| `Hold5 Top3 Blend` | Locked Pre-2024 | **0.0607** (8.35) | 0.0225 (7.70) | **0.0873** | **0.1069** | **1.04** | -11.94% | **8.7%** | **63.6 bp** |
| **`Combo: Hold5 + R4`** | Orthogonal 50/50 | 0.0529 | 0.0140 | — | — | **1.36** | **-11.22%** | 17.4% | — |

### 2. Barra CNE5/CNE6 Neutralization & Barra-Aware Agent Upgrade (5,316 A-Shares, ST/Suspend Filtered, 5d Hold, 10bp)

| Evolution Stage | Pure Alpha Share | Ind+Size Neut Net Sharpe | **Full-Barra Neut (2023 Val)** | **Full-Barra Neut (Frozen 2024 OOS)** | **Full-Barra Neut (2021–2024)** | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| `Base: LowVol20` (R1) | 16.7% ($t=1.21$) | 1.63 | -1.89 | +0.72 | **-0.66** | -6.91% |
| `Naive Agent: R11` (R2–R11) | 21.8% ($t=1.95$) | **2.06** | -1.49 | +0.79 | **-0.10** | -4.36% |
| `Stage 2 Hero: R4 SemiVarGap` | **56.0%** ($t=4.40$) | **1.98** | -0.09 | **+2.06** | +0.82 | **-3.50%** |
| `Stage 2 Hero: R7 IntraVW-Rev` | **61.4%** ($t=4.86$) | **1.96** | -0.12 | +1.10 | +0.65 | -3.76% |
| **`Barra-Agent Pure-Alpha Pool`** | **Pure Microstructure** | **2.19** (`Top3+R4`) | **+0.49** | **+1.28** | **+0.95** | **-4.07%** |

> **Core Takeaway**: Upgrading the Memory Harness from a naive IC reward to a **Barra-Aware Reward** (Full-Barra neutralization inside the loop + pool correlation gating + `vwap_dev`/`turn`/`ind_rank`) lifted Full-Barra Neutralized Net Sharpe from **`-0.66` (baseline) → `-0.10` (naive agent) → `+0.95` (Barra-Aware agent)**, turning the hardest pure-alpha year (2023) from `-1.49` to `+0.49` and delivering **`+1.28`** on Frozen 2024 OOS.

---

## Key Empirical Visuals

<table>
  <tr>
    <td><img src="reports/figures/fig1_evolution_10rounds.png" alt="10-Round OpenCode Evolution"/></td>
    <td><img src="reports/figures/fig2_oos_nav_drawdown.png" alt="Frozen OOS NAV and Drawdown"/></td>
  </tr>
  <tr>
    <td align="center"><b>Fig 1.</b> 10-Round OpenCode Closed-Loop Evolution</td>
    <td align="center"><b>Fig 2.</b> Frozen 2024–2026 OOS Net NAV & Drawdown (10bp)</td>
  </tr>
  <tr>
    <td><img src="reports/figures/fig7_barra_return_attribution.png" alt="Barra Return Attribution"/></td>
    <td><img src="reports/figures/fig9_barra_aware_agent_upgrade.png" alt="Barra-Aware Agent Upgrade"/></td>
  </tr>
  <tr>
    <td align="center"><b>Fig 7.</b> Barra CNE5/CNE6 Return Attribution (Pure Alpha vs Styles)</td>
    <td align="center"><b>Fig 9.</b> Naive Agent vs. Barra-Aware Agent Pure-Alpha Upgrade</td>
  </tr>
</table>

---

## Repository Structure

```text
factormining-oss/
├── generation_two/                # Core OSS engine
│   ├── ir/                        # Template IR & FastExpr AST parser
│   ├── adapters/                  # LocalBacktestAdapter & AlphaLensModifyAdapter
│   ├── plugins/                   # Versioned external plugin contract
│   ├── security/ & infra/         # RBAC auth, 0600 credential isolation, checkpoints
│   └── server/                    # FastAPI tear-sheet backend
├── frontend/alphalens/            # Standalone zero-CDN AlphaLens tear-sheet UI
├── research/                      # End-to-end LLM + Barra research pipeline
│   ├── mine_alpha.py              # Round 1 baseline & OSS evaluator parity check
│   ├── opencode_iterate_10rounds.py  # 10-round OpenCode closed-loop discovery
│   ├── stage1_deep_analysis.py    # OOS risk, quintiles, IC decay, regime & plots
│   ├── stage2_barra_analysis.py   # Barra 6-style + 31-industry WLS attribution
│   ├── stage2_5_barra_aware_agent.py # Barra-Aware OpenCode Agent (5 pure-alpha rounds)
│   └── requirements-research.txt  # matplotlib, scipy, requests
├── reports/                       # Empirical reports, figures, CSVs & Beamer PPT
│   ├── Project_Final_Report.md    # End-to-end executive research report
│   ├── FactorMining_Round1.md     # Round 1 baseline report
│   ├── FactorMining_Rounds2_11_OpenCode.md
│   ├── Stage1_Data_Analysis.md
│   ├── Stage2_Barra_Analysis.md
│   ├── beamer/                    # Academic Frankfurt-theme Beamer PDF & XeLaTeX source
│   ├── figures/                   # 9 publication-grade figures (300-DPI PNG + vector PDF)
│   └── results/                   # Summary CSVs & frozen pre-2024 selection locks
├── run_server.py                  # Launch standalone AlphaLens tear-sheet web server
└── requirements.txt
```

---

## Quick Start

### 1. Standalone AlphaLens Tear-Sheet Web UI
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python frontend/alphalens/build.py --out frontend/alphalens/dist
.venv/bin/python run_server.py --data-dir /path/to/multifactor-data
# Open http://127.0.0.1:8765/
```

### 2. Reproduce the OpenCode LLM + Barra Research Pipeline
```bash
.venv/bin/pip install -r research/requirements-research.txt
export OPENCODE_API_KEY="your_opencode_api_key"

# (1) 10-round OpenCode closed-loop factor mining + frozen OOS evaluation
.venv/bin/python research/opencode_iterate_10rounds.py \
  --data /path/to/staged_hist \
  --out ./outputs/rounds_2_11_opencode \
  --model deepseek-v4.1-flash

# (2) Stage 1 deep OOS diagnostics & figures (fig1-fig5)
FACTORMINING_HIST_DIR=/path/to/staged_hist \
FACTORMINING_OUTPUTS_DIR=./outputs \
.venv/bin/python research/stage1_deep_analysis.py

# (3) Stage 2 Barra CNE5/CNE6 style attribution & neutralization (fig6-fig8)
FACTORMINING_MULTIFACTOR_DIR=/path/to/multifactor-data \
FACTORMINING_OUTPUTS_DIR=./outputs \
.venv/bin/python research/stage2_barra_analysis.py

# (4) Stage 2.5 Barra-Aware OpenCode Agent (5 pure-alpha rounds, fig9)
FACTORMINING_MULTIFACTOR_DIR=/path/to/multifactor-data \
FACTORMINING_OUTPUTS_DIR=./outputs \
.venv/bin/python research/stage2_5_barra_aware_agent.py
```

---

## Research Reports & Beamer Deck

- **Academic Beamer Presentation (PDF)**: [`reports/beamer/FactorMining_OSS_Beamer.pdf`](reports/beamer/FactorMining_OSS_Beamer.pdf) ([XeLaTeX Source](reports/beamer/FactorMining_OSS_Beamer.tex))
- **Executive End-to-End Report**: [`reports/Project_Final_Report.md`](reports/Project_Final_Report.md)
- **Detailed Stage Reports**: [Round 1](reports/FactorMining_Round1.md) · [Rounds 2–11 (OpenCode)](reports/FactorMining_Rounds2_11_OpenCode.md) · [Stage 1 Deep OOS](reports/Stage1_Data_Analysis.md) · [Stage 2 Barra Attribution](reports/Stage2_Barra_Analysis.md)

---

## Disclaimer & License

All backtests are for **quantitative research diagnostics only** and do not constitute investment advice. Real-world A-share trading frictions (limit-up/down queue fills, short-selling borrow availability, market impact, stamp duty) are outside the scope of these research tear sheets. Raw market Parquet datasets are never committed to this repository.

Released under the [MIT License](LICENSE).
