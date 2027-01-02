"""Stage 1: Deep Quantitative Data Analysis & Academic Visualization (Beamer-ready).

Computes:
1. 10-round OpenCode closed-loop evolution metrics (Rounds 2-11)
2. Full OOS (2024-2026, 3,710 A-shares) risk metrics: MDD, Calmar, Sortino, Monthly win rate
3. Yearly (2024/2025/2026) and Market-Regime (Up/Down, High/Low Vol) robustness
4. Pairwise daily Net PnL & IC correlation matrices + R11+R4 orthogonal diversification test
5. Quintile monotonicity (Q1-Q5, Long-Only excess vs Short-Leg) and 1D/3D/5D/10D/20D IC decay
6. 5 publication-grade academic charts saved as both 300-DPI PNG and vector PDF
"""

from __future__ import annotations

import gc
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from generation_two.ir.template_ir import parse_fastexpr_to_ir, FieldRef, Literal


def finite(x: pd.DataFrame) -> pd.DataFrame:
    return x.where(np.isfinite(x))


def rank(x: pd.DataFrame) -> pd.DataFrame:
    count = x.count(axis=1)
    return ((x.rank(axis=1, method="average") - 1).div((count - 1).where(count > 1), axis=0)).where(count.ne(1), 0.5, axis=0).where(x.notna())


def panel_rank(s: pd.DataFrame) -> pd.DataFrame:
    return rank(finite(s)).astype("float32")


def row_corr(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    x = a.to_numpy(dtype="float32")
    z = b.to_numpy(dtype="float32")
    nx = np.isfinite(x).sum(axis=1, keepdims=True)
    nz = np.isfinite(z).sum(axis=1, keepdims=True)
    x = x - np.nansum(x, axis=1, keepdims=True) / np.maximum(nx, 1)
    z = z - np.nansum(z, axis=1, keepdims=True) / np.maximum(nz, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.nansum(x * z, axis=1) / np.sqrt(np.nansum(x * x, axis=1) * np.nansum(z * z, axis=1))
    return pd.Series(c, index=a.index)


def calc(node, F):
    if isinstance(node, FieldRef):
        return F[node.name]
    if isinstance(node, Literal):
        return node.value
    a = calc(node.args[0], F)
    op = node.op
    if op == "neg":
        return -a
    if op == "abs":
        return abs(a)
    if op == "log":
        return np.log(a.where(a > 0))
    if op == "cs_rank":
        return rank(a)
    if op == "cs_zscore":
        return a.sub(a.mean(axis=1), axis=0).div(a.std(axis=1), axis=0)
    if op == "ts_delay":
        return a.shift(node.args[-1].value)
    if op == "ts_delta":
        return a - a.shift(node.args[-1].value)
    if op.startswith("ts_"):
        n = node.args[-1].value
        if op == "ts_corr":
            return a.rolling(n, min_periods=n).corr(calc(node.args[1], F))
        return getattr(a.rolling(n, min_periods=n), {"ts_mean": "mean", "ts_std": "std", "ts_sum": "sum", "ts_min": "min", "ts_max": "max"}[op])()
    b = calc(node.args[1], F)
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "div":
        return a / b
    raise ValueError(op)


def ret_stats(x: pd.Series):
    x = x.dropna()
    if len(x) < 2:
        return np.nan, np.nan
    sd = float(x.std())
    return float(x.mean()), float(x.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan


def nw_tstat(x: pd.Series, L: int = 5) -> float:
    z = x.dropna().to_numpy(dtype="float64")
    n = len(z)
    if n < 5:
        return np.nan
    mu = z.mean()
    z = z - mu
    v = (z @ z) / n + 2.0 * sum((1.0 - k / (L + 1.0)) * (z[k:] @ z[:-k]) / n for k in range(1, min(L + 1, n)))
    return float(mu / np.sqrt(v / n)) if v > 0 else np.nan


def load_panel(data_dir: str, discovery: bool = False):
    import datetime as dt
    import pyarrow as pa
    import pyarrow.dataset as ds

    paths = sorted(Path(data_dir).glob("*.parquet"))
    cols = ["date", "symbol", "open", "high", "low", "close", "volume"]
    source = ds.dataset([str(p) for p in paths], format="parquet")
    lower = dt.date(2023, 1, 1)
    filt = ds.field("date") >= pa.scalar(lower, type=source.schema.field("date").type)
    d = source.to_table(columns=cols, filter=filt, use_threads=False).to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].str.fullmatch(r"(SH6\d{5}|SZ[03]\d{5}|BJ[489]\d{5})") & (d["date"] >= "2023-01-01")]
    F = {k: d.pivot(index="date", columns="symbol", values=k).astype("float32") for k in cols[2:]}
    del d
    gc.collect()
    trad = (F["volume"] > 0) & (F["close"] > 0) & (F["open"] > 0)
    for k in F:
        F[k] = F[k].where(trad)
    F["ret"] = finite(F["close"] / F["close"].shift(1) - 1).where(lambda a: a.abs() < 0.35)
    F["upret"] = F["ret"].clip(lower=0)
    F["dnret"] = F["ret"].clip(upper=0)
    F["abret"] = F["ret"].abs()
    F["range"] = finite((F["high"] - F["low"]) / F["close"])
    F["intraday"] = finite(F["close"] / F["open"] - 1)
    F["gap"] = finite(F["open"] / F["close"].shift(1) - 1)
    F["dollarvol"] = finite(F["close"] * F["volume"])
    F["clv"] = finite((2 * F["close"] - F["high"] - F["low"]) / (F["high"] - F["low"]))
    y = finite(F["close"].shift(-2) / F["close"].shift(-1) - 1).where(lambda a: a.abs() < 0.35)
    y5 = finite(F["close"].shift(-6) / F["close"].shift(-1) - 1).where(lambda a: a.abs() < 1.5)
    eligible = trad & F["close"].rolling(20, min_periods=20).count().eq(20)
    return F, y, y5, eligible

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Academic plotting style (clean, Beamer-ready)
plt.rcParams.update({
    "font.sans-serif": ["Heiti SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#CCCCCC",
})

PALETTE = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "crimson": "#B91C1C",
    "green": "#15803D",
    "amber": "#D97706",
    "purple": "#6D28D9",
    "gray": "#64748B",
    "light_gray": "#CBD5E1",
}

OUT_ROOT = Path(os.environ.get("FACTORMINING_OUTPUTS_DIR", str(REPO_ROOT / "outputs")))
R211_DIR = OUT_ROOT / "rounds_2_11_opencode"
STAGE1_DIR = OUT_ROOT / "stage1_analysis"
FIG_DIR = STAGE1_DIR / "figures"
DATA_DIR = Path(os.environ.get("FACTORMINING_HIST_DIR", str(REPO_ROOT / "data" / "staged_hist")))


def max_drawdown(cum_nav: pd.Series) -> float:
    peak = cum_nav.cummax()
    dd = cum_nav / peak - 1.0
    return float(dd.min())


def compute_risk_metrics(net_ret: pd.Series, ic: pd.Series, inc_ic: pd.Series, to: pd.Series) -> Dict[str, float]:
    r = net_ret.dropna()
    nav = (1.0 + r).cumprod()
    ann_ret = float(r.mean() * 252)
    ann_vol = float(r.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    downside = r[r < 0]
    down_vol = float(downside.std() * np.sqrt(252)) if len(downside) > 1 else np.nan
    sortino = ann_ret / down_vol if (down_vol and down_vol > 0) else np.nan
    mdd = max_drawdown(nav)
    calmar = ann_ret / abs(mdd) if mdd < 0 else np.nan
    monthly = (1.0 + r).resample("ME").prod() - 1.0
    return {
        "days": int(len(r)),
        "ic_mean": float(ic.dropna().mean()),
        "ic_nw_t": nw_tstat(ic),
        "inc_ic_mean": float(inc_ic.dropna().mean()),
        "inc_ic_nw_t": nw_tstat(inc_ic),
        "ann_net_ret": ann_ret,
        "ann_vol": ann_vol,
        "net_sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
        "daily_win_rate": float((r > 0).mean()),
        "monthly_win_rate": float((monthly > 0).mean()),
        "avg_turnover": float(to.dropna().mean()),
        "skew": float(r.skew()),
        "kurt": float(r.kurt()),
    }


def save_fig(fig: plt.Figure, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def main():
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    disc = pd.read_csv(R211_DIR / "discovery.csv")
    fin = pd.read_csv(R211_DIR / "finalists.csv")
    daily = pd.read_csv(R211_DIR / "daily.csv", parse_dates=["date"])
    lock = json.loads((R211_DIR / "selection_lock.json").read_text())

    # Filter daily to exact frozen OOS window (2024-01-01 .. last-6)
    all_dates = sorted(daily["date"].unique())
    oos_dates = [d for d in all_dates if d >= pd.Timestamp("2024-01-01")][:-6]
    daily_oos = daily[daily["date"].isin(oos_dates)].copy()
    daily_oos["net_pnl_10bp"] = daily_oos["pnl"] - 0.001 * daily_oos["turnover"]

    # 1. 10-round evolution summary
    evo_rows = []
    for r in range(2, 12):
        sub = disc[disc["round"] == r].copy()
        best = sub.sort_values("score", ascending=False).iloc[0]
        evo_rows.append({
            "round": r,
            "theme": best["theme"],
            "n_valid": int(len(sub)),
            "best_name": best["name"],
            "best_score": float(best["score"]),
            "best_train_ic": float(best["train_ic"]),
            "best_val_ic": float(best["val_ic"]),
            "best_val_inc_ic": float(best["val_inc_ic"]),
            "best_val_net_sharpe": float(best["val_net_sharpe"]),
            "best_val_turnover": float(best["val_turnover"]),
            "median_val_ic": float(sub["val_ic"].median()),
            "median_val_net_sharpe": float(sub["val_net_sharpe"].median()),
            "median_val_turnover": float(sub["val_turnover"].median()),
        })
    evo_df = pd.DataFrame(evo_rows)
    evo_df.to_csv(STAGE1_DIR / "evolution_summary.csv", index=False)

    # 2. Full OOS risk metrics + yearly breakdown
    risk_rows = []
    yearly_rows = []
    piv_net = daily_oos.pivot(index="date", columns="name", values="net_pnl_10bp")
    piv_ic = daily_oos.pivot(index="date", columns="name", values="ic")
    piv_inc = daily_oos.pivot(index="date", columns="name", values="incremental_ic")
    piv_to = daily_oos.pivot(index="date", columns="name", values="turnover")

    # Add diagnostic 50/50 orthogonal portfolio: hold5_blend_top3_overall + r4_upside_downside_semivar_gap_20
    if "hold5_blend_top3_overall" in piv_net.columns and "r4_upside_downside_semivar_gap_20" in piv_net.columns:
        piv_net["combo_hold5_plus_r4"] = 0.5 * piv_net["hold5_blend_top3_overall"] + 0.5 * piv_net["r4_upside_downside_semivar_gap_20"]
        piv_ic["combo_hold5_plus_r4"] = 0.5 * piv_ic["hold5_blend_top3_overall"] + 0.5 * piv_ic["r4_upside_downside_semivar_gap_20"]
        piv_inc["combo_hold5_plus_r4"] = 0.5 * piv_inc["hold5_blend_top3_overall"] + 0.5 * piv_inc["r4_upside_downside_semivar_gap_20"]
        piv_to["combo_hold5_plus_r4"] = 0.5 * piv_to["hold5_blend_top3_overall"] + 0.5 * piv_to["r4_upside_downside_semivar_gap_20"]

    for name in piv_net.columns:
        m = compute_risk_metrics(piv_net[name], piv_ic[name], piv_inc[name], piv_to[name])
        m["name"] = name
        risk_rows.append(m)
        for yr in [2024, 2025, 2026]:
            mask = piv_net.index.year == yr
            ym = compute_risk_metrics(piv_net.loc[mask, name], piv_ic.loc[mask, name], piv_inc.loc[mask, name], piv_to.loc[mask, name])
            ym["name"] = name
            ym["year"] = yr
            yearly_rows.append(ym)

    risk_df = pd.DataFrame(risk_rows).sort_values("net_sharpe", ascending=False)
    risk_df.to_csv(STAGE1_DIR / "oos_risk_metrics.csv", index=False)
    yearly_df = pd.DataFrame(yearly_rows)
    yearly_df.to_csv(STAGE1_DIR / "oos_yearly_metrics.csv", index=False)

    # 3. Pairwise Correlation Matrix (representative distinct factors)
    rep_factors = [
        ("baseline_lv20", "Base: LowVol20"),
        ("baseline_rev20", "Base: Rev20"),
        ("r2_multi_horizon_low_vol", "R2: MultiLowVol"),
        ("r3_range_contraction_ratio_20_60", "R3: RangeRatio"),
        ("r4_upside_downside_semivar_gap_20", "R4: SemiVarGap"),
        ("r5_volume_weighted_reversal_20", "R5: VW-Rev20"),
        ("r6_signed_dollar_flow_20", "R6: DollarFlow"),
        ("r7_intraday_reversal_volume_weighted_20", "R7: IntraVW-Rev"),
        ("r11_lowvol_intraday_rev_rankprod_50", "R11: Flagship50"),
        ("hold5_blend_top3_overall", "Hold5: Top3Blend"),
    ]
    rep_cols = [k for k, _ in rep_factors if k in piv_net.columns]
    rep_labels = [lbl for k, lbl in rep_factors if k in piv_net.columns]
    pnl_corr = piv_net[rep_cols].corr()
    ic_corr = piv_ic[rep_cols].corr()
    pnl_corr.to_csv(STAGE1_DIR / "pnl_corr_matrix.csv")
    ic_corr.to_csv(STAGE1_DIR / "ic_corr_matrix.csv")

    # 4. Load full OOS panel for Quintile Monotonicity, Long-Only Excess, IC Decay (1/3/5/10/20D), and Market Regimes
    print("Loading full 2024-2026 OOS panel for Quintile, IC Decay & Regime analysis...", flush=True)
    F, y1, y5, E = load_panel(str(DATA_DIR), discovery=False)
    oos_idx = F["close"].index[F["close"].index >= "2024-01-01"][:-6]

    # Equal-weighted A-share market daily return on OOS (for regime breakdown)
    mkt_ret = y1.where(E).mean(axis=1).loc[oos_idx]
    mkt_vol20 = mkt_ret.rolling(20, min_periods=10).std()
    vol_med = mkt_vol20.median()

    regime_rows = []
    key_regime_names = [
        "baseline_lv20", "r4_upside_downside_semivar_gap_20",
        "r11_lowvol_intraday_rev_rankprod_50", "hold5_blend_top3_overall", "combo_hold5_plus_r4"
    ]
    regimes = {
        "Up_Market (Mkt>=0)": mkt_ret >= 0,
        "Down_Market (Mkt<0)": mkt_ret < 0,
        "High_Vol (Vol>=Med)": mkt_vol20 >= vol_med,
        "Low_Vol (Vol<Med)": mkt_vol20 < vol_med,
    }
    for name in key_regime_names:
        if name not in piv_net.columns:
            continue
        for rname, mask in regimes.items():
            idx = mask.index[mask.fillna(False)]
            sub_r = piv_net.loc[piv_net.index.isin(idx), name]
            sub_ic = piv_ic.loc[piv_ic.index.isin(idx), name]
            ann, sh = ret_stats(sub_r)
            regime_rows.append({
                "name": name,
                "regime": rname,
                "days": int(len(sub_r)),
                "ic_mean": float(sub_ic.mean()),
                "ann_net_ret": ann * 252,
                "net_sharpe": sh,
                "win_rate": float((sub_r > 0).mean()),
            })
    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv(STAGE1_DIR / "oos_regime_metrics.csv", index=False)

    # Forward returns for IC Decay: 1D, 3D, 5D, 10D, 20D (all starting from t+1 close!)
    horizons = {
        1: finite(F["close"].shift(-2) / F["close"].shift(-1) - 1).where(lambda a: a.abs() < 0.35),
        3: finite(F["close"].shift(-4) / F["close"].shift(-1) - 1).where(lambda a: a.abs() < 0.90),
        5: finite(F["close"].shift(-6) / F["close"].shift(-1) - 1).where(lambda a: a.abs() < 1.50),
        10: finite(F["close"].shift(-11) / F["close"].shift(-1) - 1).where(lambda a: a.abs() < 2.50),
        20: finite(F["close"].shift(-21) / F["close"].shift(-1) - 1).where(lambda a: a.abs() < 4.00),
    }

    quintile_targets = [
        ("baseline_lv20", "Base: LowVol20"),
        ("r4_upside_downside_semivar_gap_20", "R4: SemiVarGap"),
        ("r7_intraday_reversal_volume_weighted_20", "R7: IntraVW-Rev"),
        ("r11_lowvol_intraday_rev_rankprod_50", "R11: Flagship50"),
        ("blend_top3_overall", "Blend: Top3 Overall"),
    ]
    defs = lock["definitions"]
    signs = lock["signs"]
    sig_cache: Dict[str, pd.DataFrame] = {}

    def get_sig(name: str) -> pd.DataFrame:
        if name in sig_cache:
            return sig_cache[name]
        q = defs[name]
        if q["kind"] == "expr":
            ir = parse_fastexpr_to_ir(q["expr"])
            s = finite(calc(ir.root, F)).astype("float32")
        elif q["kind"] == "blend":
            parts = [panel_rank(get_sig(b).where(E) * signs[b]) for b in q["bases"]]
            s = sum(parts) / len(parts)
        else:
            s = get_sig(q["base"])
        sig_cache[name] = s
        return s

    q_rows = []
    decay_rows = []
    ew_mkt_daily = y1.where(E).mean(axis=1)

    for name, label in quintile_targets:
        s = get_sig(name)
        sign = signs[name]
        x = finite(s).where(E) * sign
        r = panel_rank(x)

        # Quintile daily returns on OOS
        q_ann = {}
        q_ex_ann = {}
        for qi in range(5):
            lo_b = qi / 5.0
            hi_b = (qi + 1) / 5.0
            mask = r.ge(lo_b) & (r.lt(hi_b) if qi < 4 else r.le(1.0))
            q_ret = y1.where(mask).mean(axis=1).loc[oos_idx]
            q_ex = (q_ret - ew_mkt_daily.loc[oos_idx])
            q_ann[f"Q{qi+1}_ann"] = float(q_ret.mean() * 252)
            q_ex_ann[f"Q{qi+1}_excess_ann"] = float(q_ex.mean() * 252)
        q_row = {
            "name": name,
            "label": label,
            **q_ann,
            **q_ex_ann,
            "LS_spread_ann": q_ann["Q5_ann"] - q_ann["Q1_ann"],
            "Long_excess_ann": q_ex_ann["Q5_excess_ann"],
            "Short_excess_ann": -q_ex_ann["Q1_excess_ann"],
            "Long_share_of_LS": q_ex_ann["Q5_excess_ann"] / (q_ann["Q5_ann"] - q_ann["Q1_ann"]) if (q_ann["Q5_ann"] - q_ann["Q1_ann"]) != 0 else np.nan,
            "Monotonic": bool(q_ann["Q1_ann"] < q_ann["Q2_ann"] < q_ann["Q3_ann"] < q_ann["Q4_ann"] < q_ann["Q5_ann"]),
        }
        q_rows.append(q_row)

        # IC decay across horizons (1, 3, 5, 10, 20 days)
        for h, yh in horizons.items():
            h_idx = F["close"].index[F["close"].index >= "2024-01-01"][:-(h + 1)]
            pair = x.notna() & yh.notna()
            ic_h = row_corr(panel_rank(x.where(pair)), panel_rank(yh.where(pair))).where(pair.sum(axis=1) >= 50).loc[h_idx]
            decay_rows.append({
                "name": name,
                "label": label,
                "horizon_days": h,
                "ic_mean": float(ic_h.mean()),
                "icir": float(ic_h.mean() / ic_h.std()) if ic_h.std() > 0 else np.nan,
                "ic_per_day": float(ic_h.mean() / h),
            })

    q_df = pd.DataFrame(q_rows)
    q_df.to_csv(STAGE1_DIR / "quintile_oos.csv", index=False)
    decay_df = pd.DataFrame(decay_rows)
    decay_df.to_csv(STAGE1_DIR / "ic_decay_oos.csv", index=False)

    del F, y1, y5, E, sig_cache
    gc.collect()

    # =========================================================================
    # GENERATE 5 ACADEMIC BEAMER-READY FIGURES
    # =========================================================================
    print("Generating 5 academic Beamer-ready figures...", flush=True)

    # --- FIG 1: 10-Round OpenCode Closed-Loop Evolution ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    r_x = evo_df["round"]

    ax = axes[0]
    ax.plot(r_x, evo_df["best_val_ic"], "o-", color=PALETTE["navy"], lw=2.2, label="Val RankIC (Round Winner)")
    ax.plot(r_x, evo_df["best_train_ic"], "s--", color=PALETTE["blue"], lw=1.6, alpha=0.85, label="Train RankIC (Round Winner)")
    ax.plot(r_x, evo_df["best_val_inc_ic"], "^-", color=PALETTE["green"], lw=2.0, label="Val Incremental Residual IC")
    ax.axhline(0.0595, color=PALETTE["gray"], ls=":", lw=1.2, label="R1 Baseline Val IC (LowVol20)")
    ax.set_title("A. 10-Round Signal Quality Evolution (Pre-2024)")
    ax.set_xlabel("OpenCode Iteration Round")
    ax.set_ylabel("Daily RankIC")
    ax.set_xticks(r_x)
    ax.set_xticklabels([f"R{int(i)}" for i in r_x])
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1]
    ax2 = ax.twinx()
    bars = ax.bar(r_x, evo_df["best_val_net_sharpe"], width=0.55, color=PALETTE["navy"], alpha=0.82, label="Val Net Sharpe (10bp)")
    ax2.plot(r_x, evo_df["best_val_turnover"] * 100, "D-", color=PALETTE["crimson"], lw=2.0, label="Val Daily Turnover (%)")
    ax2.spines["top"].set_visible(False)
    ax.set_title("B. Net Sharpe (10bp) vs. Daily Turnover Across Rounds")
    ax.set_xlabel("OpenCode Iteration Round")
    ax.set_ylabel("Val Net Sharpe (10bp)", color=PALETTE["navy"])
    ax2.set_ylabel("Daily Turnover (%)", color=PALETTE["crimson"])
    ax.set_xticks(r_x)
    ax.set_xticklabels([f"R{int(i)}" for i in r_x])
    ax.set_ylim(0, 2.1)
    ax2.set_ylim(0, 42)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig1_evolution_10rounds")

    # --- FIG 2: Frozen OOS (2024-2026) Cumulative Net NAV & Drawdown ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})
    nav_specs = [
        ("combo_hold5_plus_r4", "Orthogonal 50/50 (Hold5-Top3 + R4 SemiVar)", PALETTE["purple"], 2.3, "-"),
        ("hold5_blend_top3_overall", "Hold5 Top3 Blend (Locked Pre-2024)", PALETTE["navy"], 2.1, "-"),
        ("r11_lowvol_intraday_rev_rankprod_50", "R11 Flagship Single Alpha (50d)", PALETTE["blue"], 1.8, "-"),
        ("r4_upside_downside_semivar_gap_20", "R4 SemiVar Asymmetry (20d)", PALETTE["crimson"], 1.7, "-."),
        ("baseline_lv20", "R1 Baseline: LowVol20", PALETTE["gray"], 1.4, "--"),
        ("baseline_rev20", "R1 Baseline: Rev20", "#94A3B8", 1.2, ":"),
    ]
    for col, lbl, clr, lw, ls in nav_specs:
        if col not in piv_net.columns:
            continue
        r = piv_net[col].dropna()
        nav = (1.0 + r).cumprod()
        dd = (nav / nav.cummax() - 1.0) * 100.0
        sh = risk_df.loc[risk_df["name"] == col, "net_sharpe"].values[0]
        ax1.plot(nav.index, nav.values, color=clr, lw=lw, ls=ls, label=f"{lbl} (Sh={sh:.2f})")
        ax2.plot(dd.index, dd.values, color=clr, lw=max(1.1, lw - 0.3), ls=ls)
    ax1.axhline(1.0, color="black", lw=0.8, alpha=0.5)
    ax1.set_title("Frozen Out-of-Sample Cumulative Net NAV & Drawdown (2024–2026, Full 3,710 A-Shares, 10bp One-Way Cost)")
    ax1.set_ylabel("Cumulative Net NAV")
    ax1.legend(fontsize=8.5, loc="upper left", ncol=2)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    fig.tight_layout()
    save_fig(fig, "fig2_oos_nav_drawdown")

    # --- FIG 3: Daily Net PnL Correlation Heatmap ---
    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    mat = pnl_corr.to_numpy()
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(rep_labels)))
    ax.set_yticks(range(len(rep_labels)))
    ax.set_xticklabels(rep_labels, rotation=38, ha="right", fontsize=9)
    ax.set_yticklabels(rep_labels, fontsize=9)
    for i in range(len(rep_labels)):
        for j in range(len(rep_labels)):
            val = mat[i, j]
            txt_color = "white" if val > 0.65 or val < -0.25 else "#111827"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Daily Net PnL Correlation (2024–2026 OOS)")
    ax.set_title("Factor Return Correlation Structure Across Discovered Families (Frozen OOS)")
    ax.grid(False)
    fig.tight_layout()
    save_fig(fig, "fig3_correlation_heatmap")

    # --- FIG 4: Quintile Monotonicity & Multi-Horizon IC Decay ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ax = axes[0]
    qs = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    x_pos = np.arange(len(qs))
    bar_targets = [
        ("baseline_lv20", "Base: LowVol20", PALETTE["gray"]),
        ("r4_upside_downside_semivar_gap_20", "R4: SemiVarGap", PALETTE["crimson"]),
        ("r11_lowvol_intraday_rev_rankprod_50", "R11: Flagship50", PALETTE["blue"]),
        ("blend_top3_overall", "Top3 Blend", PALETTE["navy"]),
    ]
    w = 0.20
    for idx, (col, lbl, clr) in enumerate(bar_targets):
        row = q_df[q_df["name"] == col].iloc[0]
        vals = [row[f"{q}_excess_ann"] * 100 for q in qs]
        ax.bar(x_pos + (idx - 1.5) * w, vals, width=w, color=clr, alpha=0.88, label=lbl)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(qs)
    ax.set_ylabel("Annualized Excess Return vs. EW Market (%)")
    ax.set_title("A. Quintile Monotonicity & Long/Short Asymmetry (OOS)")
    ax.legend(fontsize=8.5, loc="upper left")

    ax = axes[1]
    for col, lbl, clr in bar_targets:
        sub = decay_df[decay_df["name"] == col].sort_values("horizon_days")
        ax.plot(sub["horizon_days"], sub["ic_mean"], "o-", color=clr, lw=2.1, label=lbl)
    ax.set_xlabel("Forward Holding Horizon (Trading Days)")
    ax.set_ylabel("Cumulative Forward RankIC")
    ax.set_xticks([1, 3, 5, 10, 20])
    ax.set_title("B. Multi-Horizon Cumulative RankIC Profile (1D–20D OOS)")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig4_quintile_and_decay")

    # --- FIG 5: Cost Stress Frontier (0-30bp) & Yearly OOS Stability ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ax = axes[0]
    bps = [0, 5, 10, 20, 30]
    cost_targets = [
        ("hold5_blend_top3_overall", "Hold5 Top3 Blend (TO=8.7%)", PALETTE["navy"], "-"),
        ("hold10_blend_top3_overall", "Hold10 Top3 Blend (TO=6.7%)", PALETTE["green"], "--"),
        ("r11_lowvol_intraday_rev_rankprod_50", "R11 Flagship50 (TO=15.6%)", PALETTE["blue"], "-"),
        ("r4_upside_downside_semivar_gap_20", "R4 SemiVarGap (TO=26.0%)", PALETTE["crimson"], "-."),
        ("baseline_lv20", "Base: LowVol20 (TO=13.1%)", PALETTE["gray"], ":"),
        ("baseline_rev20", "Base: Rev20 (TO=35.4%)", "#94A3B8", ":"),
    ]
    for col, lbl, clr, ls in cost_targets:
        row = fin[fin["name"] == col].iloc[0]
        shs = [row[f"oos_sharpe_{bp}bp"] for bp in bps]
        ax.plot(bps, shs, "o" + ls, color=clr, lw=2.0, label=lbl)
    ax.axhline(0, color="black", lw=0.9)
    ax.axvline(10, color=PALETTE["amber"], ls="--", lw=1.1, alpha=0.8)
    ax.text(10.5, 1.78, "10bp baseline", color=PALETTE["amber"], fontsize=8.5)
    ax.set_xlabel("One-Way Transaction Cost (bps)")
    ax.set_ylabel("OOS Net Sharpe Ratio")
    ax.set_xticks(bps)
    ax.set_title("A. Transaction Cost Stress Frontier (Frozen OOS)")
    ax.legend(fontsize=8.0, loc="lower left")

    ax = axes[1]
    yrs = [2024, 2025, 2026]
    yx = np.arange(len(yrs))
    yr_targets = [
        ("baseline_lv20", "Base: LowVol20", PALETTE["gray"]),
        ("r4_upside_downside_semivar_gap_20", "R4: SemiVarGap", PALETTE["crimson"]),
        ("r11_lowvol_intraday_rev_rankprod_50", "R11: Flagship50", PALETTE["blue"]),
        ("hold5_blend_top3_overall", "Hold5 Top3 Blend", PALETTE["navy"]),
        ("combo_hold5_plus_r4", "Hold5 + R4 (50/50)", PALETTE["purple"]),
    ]
    bw = 0.16
    for idx, (col, lbl, clr) in enumerate(yr_targets):
        vals = []
        for yr in yrs:
            sub = yearly_df[(yearly_df["name"] == col) & (yearly_df["year"] == yr)]
            vals.append(float(sub["net_sharpe"].iloc[0]) if len(sub) else np.nan)
        ax.bar(yx + (idx - 2.0) * bw, vals, width=bw, color=clr, alpha=0.88, label=lbl)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(yx)
    ax.set_xticklabels(["2024", "2025", "2026 (YTD Oct)"])
    ax.set_ylabel("Annualized Net Sharpe (10bp)")
    ax.set_title("B. Year-by-Year OOS Net Sharpe Stability")
    ax.legend(fontsize=8.0, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig5_cost_frontier_and_yearly")

    # Print key tables to stdout for immediate inspection
    print("\n=== KEY RISK METRICS (OOS 2024-2026, 10bp) ===")
    show_names = [
        "combo_hold5_plus_r4", "hold5_blend_top3_overall", "blend_top3_incremental",
        "r11_lowvol_intraday_rev_rankprod_50", "r4_upside_downside_semivar_gap_20",
        "baseline_lv20", "baseline_rev20"
    ]
    print(risk_df[risk_df["name"].isin(show_names)][
        ["name", "ic_mean", "inc_ic_mean", "ann_net_ret", "ann_vol", "net_sharpe", "sortino", "max_drawdown", "calmar", "monthly_win_rate", "avg_turnover"]
    ].to_string(index=False))

    print("\n=== QUINTILE MONOTONICITY & LONG-ONLY EXCESS (OOS 2024-2026) ===")
    print(q_df[["label", "Q1_excess_ann", "Q2_excess_ann", "Q3_excess_ann", "Q4_excess_ann", "Q5_excess_ann", "LS_spread_ann", "Long_share_of_LS", "Monotonic"]].to_string(index=False))

    print("\n=== IC DECAY (1D / 3D / 5D / 10D / 20D) ===")
    print(decay_df.pivot(index="label", columns="horizon_days", values="ic_mean").to_string())

    print("\n=== MARKET REGIME ROBUSTNESS (OOS 2024-2026) ===")
    print(regime_df.pivot(index="name", columns="regime", values="net_sharpe").to_string())

    print("\n=== CORRELATION: R4 vs R11 / Hold5 / LowVol ===")
    for k in ["r11_lowvol_intraday_rev_rankprod_50", "hold5_blend_top3_overall", "baseline_lv20", "baseline_rev20"]:
        if k in pnl_corr.columns and "r4_upside_downside_semivar_gap_20" in pnl_corr.columns:
            print(f"  corr(R4, {k}) = {pnl_corr.loc['r4_upside_downside_semivar_gap_20', k]:.3f}")
    print("\nSTAGE 1 COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
