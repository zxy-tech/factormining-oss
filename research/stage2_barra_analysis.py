"""Stage 2: Barra CNE5/CNE6-Style Exposure, Return Attribution & Pure-Alpha Neutralization.

Uses local multifactor-data/{daily_data,closepricehfq}.parquet (via FACTORMINING_MULTIFACTOR_DIR)
with strict A-share tradability filters (exclude ST, suspended, zero-volume stocks):
- 6 Standard Price-Volume Barra Styles (winsorized 3*MAD, cross-sectionally standardized):
    1. Size (LNCAP): log(float_cap)
    2. Nonlinear Size (NLSIZE): LNCAP^3 orthogonalized to LNCAP
    3. Beta (BETA): 60-day rolling CAPM beta vs float-cap weighted market return
    4. Momentum (MOM): 120d-to-20d cumulative log return (t-120 to t-20)
    5. Residual Volatility (RESVOL): 60-day std of CAPM residuals, orthogonalized to BETA & LNCAP
    6. Liquidity (LIQ): log(20d mean turnover = amount / float_cap), orthogonalized to LNCAP
- 31 Shenwan Level-1 Industries (l1_indus)

Evaluates:
  1. Style exposure profile of Raw Long-Short portfolios
  2. Daily cross-sectional Barra factor-return regression & return attribution:
       Total Return = Style Return (6 styles) + Industry Return + Pure Specific Alpha
  3. Cross-sectional neutralization:
       (a) Raw (ST/Suspend filtered)
       (b) Industry + Size Neutralized
       (c) Full Barra (6 Styles + 31 Industries) Neutralized
       evaluated at both 1-day and 5-day staggered holding (10bp one-way cost),
       reported for both Full Panel (2021-05 .. 2024-12) and Frozen 2024 OOS!
"""

from __future__ import annotations

import gc
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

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
    "teal": "#0F766E",
    "gray": "#64748B",
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FACTORMINING_MULTIFACTOR_DIR", str(Path.home() / ".factormining" / "multifactor-data")))
OUT_ROOT = Path(os.environ.get("FACTORMINING_OUTPUTS_DIR", str(REPO_ROOT / "outputs")))
STAGE2_DIR = OUT_ROOT / "stage2_barra"
FIG_DIR = STAGE2_DIR / "figures"

STYLE_NAMES = ["Size", "NLSize", "Beta", "Momentum", "ResVol", "Liquidity"]


def finite(df: pd.DataFrame) -> pd.DataFrame:
    return df.where(np.isfinite(df))


def panel_rank(df: pd.DataFrame) -> pd.DataFrame:
    x = finite(df)
    cnt = x.count(axis=1)
    return ((x.rank(axis=1, method="average") - 1).div((cnt - 1).where(cnt > 1), axis=0)).where(cnt.ne(1), 0.5, axis=0).where(x.notna()).astype("float32")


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


def winsorize_zscore(df: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional 3*MAD winsorization + z-score standardization (numpy vectorized)."""
    arr = finite(df).where(eligible).to_numpy(dtype="float64")
    out = np.full_like(arr, np.nan)
    for t in range(arr.shape[0]):
        row = arr[t]
        good = np.isfinite(row)
        if good.sum() < 50:
            continue
        v = row[good]
        med = np.median(v)
        mad = np.median(np.abs(v - med))
        if mad > 1e-12:
            lo, hi = med - 3.0 * 1.4826 * mad, med + 3.0 * 1.4826 * mad
            v = np.clip(v, lo, hi)
        sd = v.std()
        if sd > 1e-12:
            out[t, good] = (v - v.mean()) / sd
    return pd.DataFrame(out, index=df.index, columns=df.columns, dtype="float32")


def ortho_cross_section(target: pd.DataFrame, controls: List[pd.DataFrame], eligible: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional OLS residual of target on controls (with intercept), then standardized."""
    y_arr = finite(target).where(eligible).to_numpy(dtype="float64")
    c_arrs = [c.to_numpy(dtype="float64") for c in controls]
    out = np.full_like(y_arr, np.nan)
    for t in range(y_arr.shape[0]):
        good = np.isfinite(y_arr[t])
        for ca in c_arrs:
            good &= np.isfinite(ca[t])
        if good.sum() < 50:
            continue
        yy = y_arr[t, good]
        yy = yy - yy.mean()
        xx = np.column_stack([ca[t, good] for ca in c_arrs])
        xx = xx - xx.mean(axis=0)
        beta = np.linalg.solve(xx.T @ xx + np.eye(len(c_arrs)) * 1e-5, xx.T @ yy)
        res = yy - xx @ beta
        sd = res.std()
        if sd > 1e-12:
            out[t, good] = (res - res.mean()) / sd
    return pd.DataFrame(out, index=target.index, columns=target.columns, dtype="float32")


def nw_tstat(x: pd.Series, L: int = 5) -> float:
    z = x.dropna().to_numpy(dtype="float64")
    n = len(z)
    if n < 5:
        return np.nan
    mu = z.mean()
    z = z - mu
    v = (z @ z) / n + 2.0 * sum((1.0 - k / (L + 1.0)) * (z[k:] @ z[:-k]) / n for k in range(1, min(L + 1, n)))
    return float(mu / np.sqrt(v / n)) if v > 0 else np.nan


def max_drawdown(r: pd.Series) -> float:
    nav = (1.0 + r.dropna()).cumprod()
    if len(nav) == 0:
        return np.nan
    return float((nav / nav.cummax() - 1.0).min())


def backtest_ls(sig: pd.DataFrame, y: pd.DataFrame, eligible: pd.DataFrame, hold: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """5-quintile equal-weight long-short portfolio (50% long Q5, 50% short Q1)."""
    x = finite(sig).where(eligible)
    pair = x.notna() & y.notna()
    ic = row_corr(panel_rank(x.where(pair)), panel_rank(y.where(pair))).where(pair.sum(axis=1) >= 50)
    r = panel_rank(x)
    hi = r.ge(0.8)
    lo = r.le(0.2)
    w = (
        hi.div(hi.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
        - lo.div(lo.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
    ).fillna(0.0).astype("float32")
    if hold > 1:
        w = w.rolling(hold, min_periods=hold).mean().fillna(0.0).astype("float32")
    to = w.diff().abs().sum(axis=1)
    to.iloc[0] = w.iloc[0].abs().sum()
    gross = (w * y.fillna(0.0)).sum(axis=1).where(ic.notna())
    net = gross - 0.001 * to
    df = pd.DataFrame({"ic": ic, "gross": gross, "net": net, "turnover": to})
    return df, w


def summarize_bt(df: pd.DataFrame) -> Dict[str, float]:
    ic = df["ic"].dropna()
    g = df["gross"].dropna()
    n = df["net"].dropna()
    to = df["turnover"].dropna()
    g_ann = float(g.mean() * 252)
    g_sh = float(g.mean() / g.std() * np.sqrt(252)) if g.std() > 0 else np.nan
    n_ann = float(n.mean() * 252)
    n_sh = float(n.mean() / n.std() * np.sqrt(252)) if n.std() > 0 else np.nan
    to_m = float(to.mean())
    return {
        "days": int(len(n)),
        "ic": float(ic.mean()),
        "icir": float(ic.mean() / ic.std()) if ic.std() > 0 else np.nan,
        "ic_nw_t": nw_tstat(ic),
        "gross_ann": g_ann,
        "gross_sharpe": g_sh,
        "net_ann": n_ann,
        "net_sharpe": n_sh,
        "max_dd": max_drawdown(n),
        "turnover": to_m,
        "break_even_bp": float(g.mean() / to_m * 1e4) if to_m > 0 else np.nan,
    }


def save_fig(fig: plt.Figure, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def main():
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading local multifactor-data (daily_data + closepricehfq)...", flush=True)
    hfq_close = pd.read_parquet(DATA_ROOT / "closepricehfq.parquet")
    daily = pd.read_parquet(DATA_ROOT / "daily_data.parquet")
    daily = daily.sort_index()

    # Unstack wide matrices cleanly
    dates = daily.index.get_level_values(0).unique().sort_values()
    assets = daily.index.get_level_values(1).unique().sort_values()
    print(f"   Panel: {len(dates)} dates ({dates.min().date()}..{dates.max().date()}), {len(assets)} assets", flush=True)

    def unstack_col(col: str, dtype="float32") -> pd.DataFrame:
        return daily[col].unstack(level=1).reindex(index=dates, columns=assets).astype(dtype)

    raw_close = unstack_col("close")
    raw_open = unstack_col("open")
    volume = unstack_col("volume")
    amount = unstack_col("amount")
    float_cap = unstack_col("float_cap")
    l1_indus = unstack_col("l1_indus", dtype="float32")
    is_suspend = unstack_col("is_suspend")
    is_st = unstack_col("is_st")
    del daily
    gc.collect()

    # Align HFQ close for exact split/dividend-adjusted returns
    close_hfq = hfq_close.reindex(index=dates, columns=assets).astype("float32")
    del hfq_close
    gc.collect()

    # Strict A-share tradability & universe filter: non-ST, non-suspended, positive price/volume/cap
    tradable = (
        (is_st == 0)
        & (is_suspend == 0)
        & (volume > 0)
        & (raw_close > 0)
        & (raw_open > 0)
        & (close_hfq > 0)
        & (float_cap > 0)
        & l1_indus.notna()
    )

    ret = finite(close_hfq / close_hfq.shift(1) - 1.0).where(lambda a: a.abs() < 0.35)
    upret = ret.clip(lower=0.0)
    dnret = ret.clip(upper=0.0)
    intraday = finite(raw_close / raw_open - 1.0).where(lambda a: a.abs() < 0.35)
    # Adjusted volume (keeps consistent scale across splits)
    adj_factor = finite(close_hfq / raw_close)
    vol_adj = finite(volume / adj_factor)

    # Next-day tradable return: signal at t close -> enter at t+1 close -> exit at t+2 close
    y1 = finite(close_hfq.shift(-2) / close_hfq.shift(-1) - 1.0).where(lambda a: a.abs() < 0.35)
    eligible = tradable & close_hfq.rolling(60, min_periods=60).count().eq(60)

    print("2. Constructing 6 Barra CNE5/CNE6 Price-Volume Style Factors + 31 Shenwan Industries...", flush=True)
    # Cap-weighted market return for CAPM Beta & ResVol
    cap_w = float_cap.where(tradable)
    cap_w = cap_w.div(cap_w.sum(axis=1), axis=0)
    mkt_ret = (ret * cap_w).sum(axis=1)

    # 1) Size: log(float_cap)
    size_raw = np.log(float_cap.where(float_cap > 0))
    S_size = winsorize_zscore(size_raw, eligible)

    # 2) Nonlinear Size: Size^3 orthogonalized to Size
    S_nlsize = ortho_cross_section(S_size ** 3, [S_size], eligible)

    # 3) Beta: 60d rolling cov(ret, mkt_ret) / var(mkt_ret)
    mkt_var60 = mkt_ret.rolling(60, min_periods=40).var()
    beta_raw = ret.rolling(60, min_periods=40).cov(mkt_ret).div(mkt_var60, axis=0)
    S_beta = winsorize_zscore(beta_raw, eligible)

    # 4) Momentum: 120d-to-20d cumulative return (skipping recent 20d)
    mom_raw = finite(close_hfq.shift(20) / close_hfq.shift(120) - 1.0)
    S_mom = winsorize_zscore(mom_raw, eligible)

    # 5) Residual Volatility: 60d std of CAPM residual, orthogonalized to Beta & Size
    capm_res = ret - beta_raw.mul(mkt_ret, axis=0)
    resvol_raw = capm_res.rolling(60, min_periods=40).std()
    S_resvol = ortho_cross_section(winsorize_zscore(resvol_raw, eligible), [S_beta, S_size], eligible)

    # 6) Liquidity: log(20d mean turnover = amount / float_cap), orthogonalized to Size
    turnover_rate = finite(amount / float_cap).where(lambda a: a > 0)
    liq_raw = np.log(turnover_rate.rolling(20, min_periods=15).mean())
    S_liq = ortho_cross_section(winsorize_zscore(liq_raw, eligible), [S_size], eligible)

    styles: Dict[str, pd.DataFrame] = {
        "Size": S_size,
        "NLSize": S_nlsize,
        "Beta": S_beta,
        "Momentum": S_mom,
        "ResVol": S_resvol,
        "Liquidity": S_liq,
    }

    # Evaluation dates: after 120d warmup (2021-05-01 .. 2024-12-23, excluding last 2 days for y1)
    eval_dates = dates[(dates >= "2021-05-01")][:-3]
    oos24_dates = eval_dates[eval_dates >= "2024-01-01"]
    print(f"   Barra Eval Window: {eval_dates.min().date()}..{eval_dates.max().date()} ({len(eval_dates)}d), 2024 OOS: {len(oos24_dates)}d", flush=True)

    # 3. Compute the target alpha signals (exact formulas & frozen signs from Rounds 1-11!)
    print("3. Computing target OpenCode alpha signals on ST/Suspend-filtered universe...", flush=True)
    lv20 = -ret.rolling(20, min_periods=20).std()
    rev20 = -(close_hfq / close_hfq.shift(20) - 1.0)
    multi_lv = -(ret.rolling(10, min_periods=10).std() + ret.rolling(60, min_periods=60).std())
    r4_semivar = dnret.rolling(20, min_periods=20).std() - upret.rolling(20, min_periods=20).std()  # sign=-1 on -(dn-up) => +(dn-up)

    def vw_intra(n: int) -> pd.DataFrame:
        return -((intraday * vol_adj).rolling(n, min_periods=n).sum() / (vol_adj.rolling(n, min_periods=n).sum() + 0.0001))

    def vw_ret(n: int) -> pd.DataFrame:
        return -((ret * vol_adj).rolling(n, min_periods=n).sum() / (vol_adj.rolling(n, min_periods=n).sum() + 0.0001))

    r7_intra20 = vw_intra(20)
    r9_40 = panel_rank(multi_lv) * panel_rank(vw_intra(40))
    r10_30 = panel_rank(multi_lv) * panel_rank(vw_intra(30))
    r11_50 = panel_rank(multi_lv) * panel_rank(vw_intra(50))
    r11_dual35 = panel_rank(multi_lv) * panel_rank(vw_intra(35) + vw_ret(35))
    blend_top3 = (panel_rank(r10_30) + panel_rank(r11_dual35) + panel_rank(r9_40)) / 3.0
    combo_top3_r4 = 0.5 * panel_rank(blend_top3) + 0.5 * panel_rank(r4_semivar)

    alphas: Dict[str, Tuple[str, pd.DataFrame]] = {
        "baseline_lv20": ("Base: LowVol20", lv20),
        "baseline_rev20": ("Base: Rev20", rev20),
        "r4_semivar_gap_20": ("R4: SemiVarGap", r4_semivar),
        "r7_intraday_vw_rev_20": ("R7: IntraVW-Rev", r7_intra20),
        "r11_flagship_50": ("R11: Flagship50", r11_50),
        "blend_top3_overall": ("Top3 Blend", blend_top3),
        "combo_top3_plus_r4": ("Top3 + R4 (50/50)", combo_top3_r4),
    }

    # 4. Daily Cross-Sectional Barra Factor-Return Model (6 Styles + 31 Industries)
    print("4. Estimating daily cross-sectional Barra factor returns & specific returns...", flush=True)
    indus_codes = sorted(l1_indus.stack().unique().tolist())
    indus_to_idx = {c: i for i, c in enumerate(indus_codes)}
    n_styles = len(STYLE_NAMES)
    n_indus = len(indus_codes)

    style_arrays = [styles[k].loc[eval_dates].to_numpy(dtype="float64") for k in STYLE_NAMES]
    ind_arr = l1_indus.loc[eval_dates].to_numpy(dtype="float64")
    y_arr = y1.loc[eval_dates].to_numpy(dtype="float64")
    elig_arr = eligible.loc[eval_dates].to_numpy(dtype="bool")
    sqrt_cap_arr = np.sqrt(np.maximum(float_cap.loc[eval_dates].to_numpy(dtype="float64"), 0.0))

    T, N = y_arr.shape
    f_style = np.full((T, n_styles), np.nan)
    f_indus = np.full((T, n_indus), np.nan)
    eps_arr = np.full((T, N), np.nan)
    r2_daily = np.full(T, np.nan)

    # Pre-build industry index matrix
    ind_idx_mat = np.full((T, N), -1, dtype="int32")
    for c, idx in indus_to_idx.items():
        ind_idx_mat[ind_arr == c] = idx

    # Pre-compute cross-sectional neutralization matrices (Ind+Size and Full Barra)
    # We'll do daily Barra factor return WLS (sqrt-cap weighted, standard Barra CNE5!)
    for t in range(T):
        good = elig_arr[t] & np.isfinite(y_arr[t]) & (ind_idx_mat[t] >= 0) & (sqrt_cap_arr[t] > 0)
        for sa in style_arrays:
            good &= np.isfinite(sa[t])
        if good.sum() < 100:
            continue
        yy = y_arr[t, good]
        w_sqrt = sqrt_cap_arr[t, good]
        w_sqrt = w_sqrt / np.mean(w_sqrt)
        X_st = np.column_stack([sa[t, good] for sa in style_arrays])
        X_ind = np.zeros((good.sum(), n_indus), dtype="float64")
        X_ind[np.arange(good.sum()), ind_idx_mat[t, good]] = 1.0
        X = np.hstack([X_st, X_ind])
        Xw = X * w_sqrt[:, None]
        yw = yy * w_sqrt
        # Ridge tiny 1e-6 on industry dummies to handle any empty industry day
        XtX = Xw.T @ Xw + np.eye(X.shape[1]) * 1e-6
        coef = np.linalg.solve(XtX, Xw.T @ yw)
        f_style[t] = coef[:n_styles]
        f_indus[t] = coef[n_styles:]
        pred = X @ coef
        res = yy - pred
        eps_arr[t, good] = res
        ss_res = np.sum((w_sqrt * res) ** 2)
        ss_tot = np.sum((w_sqrt * (yy - np.average(yy, weights=w_sqrt**2))) ** 2)
        r2_daily[t] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    f_style_df = pd.DataFrame(f_style, index=eval_dates, columns=STYLE_NAMES)
    f_indus_df = pd.DataFrame(f_indus, index=eval_dates, columns=[f"IND_{int(c)}" for c in indus_codes])
    eps_df = pd.DataFrame(eps_arr, index=eval_dates, columns=assets, dtype="float32")
    print(f"   Daily Barra Cross-Sectional R^2 median = {np.nanmedian(r2_daily)*100:.1f}% (mean = {np.nanmean(r2_daily)*100:.1f}%)", flush=True)
    f_style_df.to_csv(STAGE2_DIR / "barra_style_factor_returns.csv")

    # Helper to neutralize any signal against Industry+Size or Full Barra (6 Styles + 31 Industries)
    def neutralize_signal(sig_df: pd.DataFrame, mode: str) -> pd.DataFrame:
        s_arr = finite(sig_df).loc[eval_dates].to_numpy(dtype="float64")
        out = np.full_like(s_arr, np.nan)
        for t in range(T):
            good = elig_arr[t] & np.isfinite(s_arr[t]) & (ind_idx_mat[t] >= 0)
            if mode == "ind_size":
                good &= np.isfinite(style_arrays[0][t])
            else:
                for sa in style_arrays:
                    good &= np.isfinite(sa[t])
            if good.sum() < 100:
                continue
            yy = s_arr[t, good]
            # Rank-normalize before orthogonalization for robust nonlinear neutralization
            ranks = pd.Series(yy).rank(method="average").to_numpy()
            yy = (ranks - ranks.mean()) / (ranks.std() + 1e-12)
            X_ind = np.zeros((good.sum(), n_indus), dtype="float64")
            X_ind[np.arange(good.sum()), ind_idx_mat[t, good]] = 1.0
            if mode == "ind_size":
                X = np.hstack([style_arrays[0][t, good][:, None], X_ind])
            else:
                X_st = np.column_stack([sa[t, good] for sa in style_arrays])
                X = np.hstack([X_st, X_ind])
            coef = np.linalg.solve(X.T @ X + np.eye(X.shape[1]) * 1e-5, X.T @ yy)
            res = yy - X @ coef
            sd = res.std()
            if sd > 1e-12:
                out[t, good] = (res - res.mean()) / sd
        return pd.DataFrame(out, index=eval_dates, columns=assets, dtype="float32")

    # 5. Evaluate Style Exposures, Return Attribution & Neutralized Backtests
    print("5. Running Style Exposure, Barra Return Attribution & Neutralized Backtests...", flush=True)
    y_eval = y1.loc[eval_dates]
    e_eval = eligible.loc[eval_dates]

    exp_rows = []
    attr_rows = []
    bt_rows = []
    nav_store: Dict[str, pd.Series] = {}

    for key, (label, raw_sig) in alphas.items():
        sig_eval = raw_sig.loc[eval_dates]
        # (a) Raw backtest (1d and 5d)
        bt_raw, w_raw = backtest_ls(sig_eval, y_eval, e_eval, hold=1)
        bt_raw5, _ = backtest_ls(sig_eval, y_eval, e_eval, hold=5)

        # Style exposure of raw L/S portfolio weights w_raw
        w_np = w_raw.to_numpy(dtype="float64")
        exp_row = {"name": key, "label": label}
        style_contrib_daily = {}
        for si, sname in enumerate(STYLE_NAMES):
            sa = np.nan_to_num(style_arrays[si], nan=0.0)
            exp_t = np.sum(w_np * sa, axis=1)
            exp_s = pd.Series(exp_t, index=eval_dates)
            exp_row[f"{sname}_exp"] = float(exp_s.mean())
            exp_row[f"{sname}_exp_2024"] = float(exp_s.loc[oos24_dates].mean())
            style_contrib_daily[sname] = exp_s * f_style_df[sname]
        exp_rows.append(exp_row)

        # Industry return contribution + Pure Specific Alpha contribution
        ind_ret_t = np.zeros(T, dtype="float64")
        for t in range(T):
            valid_i = ind_idx_mat[t] >= 0
            if np.any(valid_i) and np.all(np.isfinite(f_indus[t])):
                ind_ret_t[t] = np.sum(w_np[t, valid_i] * f_indus[t, ind_idx_mat[t, valid_i]])
        ind_contrib = pd.Series(ind_ret_t, index=eval_dates)
        spec_contrib = pd.Series(np.sum(w_np * np.nan_to_num(eps_arr, nan=0.0), axis=1), index=eval_dates)
        total_style = sum(style_contrib_daily.values())

        for split_lbl, idx in [("Full_2021_2024", eval_dates), ("OOS_2024", oos24_dates)]:
            tot_g = float(bt_raw.loc[idx, "gross"].mean() * 252)
            st_ann = {s: float(style_contrib_daily[s].loc[idx].mean() * 252) for s in STYLE_NAMES}
            tot_st_ann = float(total_style.loc[idx].mean() * 252)
            ind_ann = float(ind_contrib.loc[idx].mean() * 252)
            sp_s = spec_contrib.loc[idx].dropna()
            sp_ann = float(sp_s.mean() * 252)
            sp_sh = float(sp_s.mean() / sp_s.std() * np.sqrt(252)) if sp_s.std() > 0 else np.nan
            attr_rows.append({
                "name": key, "label": label, "split": split_lbl,
                "total_gross_ann": tot_g,
                "total_style_ann": tot_st_ann,
                "industry_ann": ind_ann,
                "pure_alpha_ann": sp_ann,
                "pure_alpha_sharpe": sp_sh,
                "pure_alpha_nw_t": nw_tstat(sp_s),
                "pure_alpha_share": sp_ann / tot_g if abs(tot_g) > 1e-6 else np.nan,
                **{f"attr_{s}_ann": st_ann[s] for s in STYLE_NAMES},
            })

        # (b) Industry + Size Neutralized
        sig_is = neutralize_signal(raw_sig, "ind_size")
        bt_is, _ = backtest_ls(sig_is, y_eval, e_eval, hold=1)
        bt_is5, _ = backtest_ls(sig_is, y_eval, e_eval, hold=5)

        # (c) Full Barra (6 Styles + 31 Industries) Neutralized
        sig_fb = neutralize_signal(raw_sig, "full_barra")
        bt_fb, _ = backtest_ls(sig_fb, y_eval, e_eval, hold=1)
        bt_fb5, _ = backtest_ls(sig_fb, y_eval, e_eval, hold=5)

        for mode_lbl, hold_d, df_bt in [
            ("Raw", 1, bt_raw),
            ("Raw", 5, bt_raw5),
            ("Ind+Size_Neut", 1, bt_is),
            ("Ind+Size_Neut", 5, bt_is5),
            ("Full_Barra_Neut", 1, bt_fb),
            ("Full_Barra_Neut", 5, bt_fb5),
        ]:
            for split_lbl, idx in [("Full_2021_2024", eval_dates), ("OOS_2024", oos24_dates)]:
                st = summarize_bt(df_bt.loc[idx])
                bt_rows.append({"name": key, "label": label, "mode": mode_lbl, "hold": hold_d, "split": split_lbl, **st})

        if key in ("baseline_lv20", "r4_semivar_gap_20", "r11_flagship_50", "blend_top3_overall", "combo_top3_plus_r4"):
            nav_store[f"{key}__Raw_5d"] = bt_raw5["net"]
            nav_store[f"{key}__IndSize_5d"] = bt_is5["net"]
            nav_store[f"{key}__FullBarra_5d"] = bt_fb5["net"]
            nav_store[f"{key}__FullBarra_1d"] = bt_fb["net"]

        print(
            f"   [{label:18s}] Raw IC={bt_raw['ic'].mean():.4f} | "
            f"Ind+Size IC={bt_is['ic'].mean():.4f} | FullBarra IC={bt_fb['ic'].mean():.4f} | "
            f"FullBarra5d NetSh={summarize_bt(bt_fb5)['net_sharpe']:.2f} (2024: {summarize_bt(bt_fb5.loc[oos24_dates])['net_sharpe']:.2f})",
            flush=True,
        )

    exp_df = pd.DataFrame(exp_rows)
    attr_df = pd.DataFrame(attr_rows)
    bt_df = pd.DataFrame(bt_rows)
    exp_df.to_csv(STAGE2_DIR / "barra_style_exposures.csv", index=False)
    attr_df.to_csv(STAGE2_DIR / "barra_return_attribution.csv", index=False)
    bt_df.to_csv(STAGE2_DIR / "barra_neutralized_backtest.csv", index=False)
    pd.DataFrame(nav_store).to_csv(STAGE2_DIR / "barra_daily_net_returns.csv", index_label="date")

    # =========================================================================
    # GENERATE 3 ACADEMIC BEAMER-READY BARRA FIGURES
    # =========================================================================
    print("6. Generating 3 academic Barra figures (.png + .pdf)...", flush=True)

    # --- FIG 6: Barra 6-Style Exposure Profile ---
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    plot_keys = ["baseline_lv20", "baseline_rev20", "r4_semivar_gap_20", "r11_flagship_50", "blend_top3_overall", "combo_top3_plus_r4"]
    sub_exp = exp_df[exp_df["name"].isin(plot_keys)].set_index("name").loc[plot_keys]
    x = np.arange(len(STYLE_NAMES))
    w = 0.13
    colors = [PALETTE["gray"], "#94A3B8", PALETTE["crimson"], PALETTE["blue"], PALETTE["navy"], PALETTE["purple"]]
    for i, (k, clr) in enumerate(zip(plot_keys, colors)):
        vals = [sub_exp.loc[k, f"{s}_exp"] for s in STYLE_NAMES]
        ax.bar(x + (i - 2.5) * w, vals, width=w, color=clr, alpha=0.88, label=sub_exp.loc[k, "label"])
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(STYLE_NAMES, fontsize=10)
    ax.set_ylabel("Mean Long-Short Portfolio Style Exposure (Std. Units)")
    ax.set_title("Barra CNE5/CNE6 Style Exposure Profile of Raw L/S Portfolios (2021–2024, ST/Suspend Filtered)")
    ax.legend(fontsize=8.5, ncol=3, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig6_barra_style_exposures")

    # --- FIG 7: Barra Return Attribution (Stacked Decomposition: Pure Alpha vs Styles vs Industry) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    for ax, split_lbl, title_s in [
        (axes[0], "Full_2021_2024", "A. Full Panel (2021–2024, 886d)"),
        (axes[1], "OOS_2024", "B. Frozen OOS (2024, 239d)"),
    ]:
        sub_a = attr_df[(attr_df["split"] == split_lbl) & (attr_df["name"].isin(plot_keys))].set_index("name").loc[plot_keys]
        labels = sub_a["label"].tolist()
        y_pos = np.arange(len(labels))
        pure = sub_a["pure_alpha_ann"].to_numpy() * 100
        beta_rv = (sub_a["attr_Beta_ann"] + sub_a["attr_ResVol_ann"]).to_numpy() * 100
        sz_liq = (sub_a["attr_Size_ann"] + sub_a["attr_NLSize_ann"] + sub_a["attr_Liquidity_ann"]).to_numpy() * 100
        mom_ind = (sub_a["attr_Momentum_ann"] + sub_a["industry_ann"]).to_numpy() * 100

        ax.barh(y_pos - 0.24, pure, height=0.22, color=PALETTE["navy"], label="Pure Specific Alpha")
        ax.barh(y_pos - 0.02, beta_rv, height=0.22, color=PALETTE["crimson"], label="Beta + ResVol Style")
        ax.barh(y_pos + 0.20, sz_liq, height=0.22, color=PALETTE["amber"], label="Size + NLSize + Liquidity")
        ax.barh(y_pos + 0.42, mom_ind, height=0.14, color=PALETTE["teal"], label="Momentum + 31 Industries")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel("Annualized Gross Return Contribution (%)")
        ax.set_title(title_s)
    axes[1].legend(fontsize=8.3, loc="lower right")
    fig.suptitle("Barra Cross-Sectional Return Attribution: Pure Specific Alpha vs. Style & Industry Factors", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig7_barra_return_attribution")

    # --- FIG 8: Full Barra Neutralized Pure-Alpha NAV & Sharpe Comparison (5-Day Staggered, 10bp) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax = axes[0]
    nav_curves = [
        ("combo_top3_plus_r4__FullBarra_5d", "Top3+R4 (Full Barra Neut, 5d)", PALETTE["purple"], 2.3, "-"),
        ("blend_top3_overall__FullBarra_5d", "Top3 Blend (Full Barra Neut, 5d)", PALETTE["navy"], 2.0, "-"),
        ("r11_flagship_50__FullBarra_5d", "R11 Flagship50 (Full Barra Neut, 5d)", PALETTE["blue"], 1.8, "-"),
        ("r4_semivar_gap_20__FullBarra_5d", "R4 SemiVarGap (Full Barra Neut, 5d)", PALETTE["crimson"], 1.7, "-."),
        ("baseline_lv20__FullBarra_5d", "Base: LowVol20 (Full Barra Neut, 5d)", PALETTE["gray"], 1.5, "--"),
    ]
    for col, lbl, clr, lw, ls in nav_curves:
        r = nav_store[col].dropna()
        nav = (1.0 + r).cumprod()
        sh = float(r.mean() / r.std() * np.sqrt(252))
        ax.plot(nav.index, nav.values, color=clr, lw=lw, ls=ls, label=f"{lbl} (Sh={sh:.2f})")
    ax.axvline(pd.Timestamp("2024-01-01"), color=PALETTE["amber"], ls=":", lw=1.3)
    ax.text(pd.Timestamp("2024-01-15"), ax.get_ylim()[0] + 0.02, "2024 Frozen OOS ->", color=PALETTE["amber"], fontsize=8.5)
    ax.axhline(1.0, color="black", lw=0.7, alpha=0.5)
    ax.set_title("A. Full-Barra Neutralized Pure-Alpha Net NAV (10bp, 5d Hold)")
    ax.set_ylabel("Cumulative Net NAV")
    ax.legend(fontsize=8.0, loc="upper left")

    ax = axes[1]
    comp_keys = ["baseline_lv20", "r4_semivar_gap_20", "r11_flagship_50", "blend_top3_overall", "combo_top3_plus_r4"]
    comp_labels = [alphas[k][0] for k in comp_keys]
    cx = np.arange(len(comp_keys))
    modes = [("Raw", PALETTE["light_gray"] if "light_gray" in PALETTE else "#94A3B8"), ("Ind+Size_Neut", PALETTE["blue"]), ("Full_Barra_Neut", PALETTE["navy"])]
    bw = 0.25
    for i, (m_lbl, clr) in enumerate(modes):
        vals = []
        for k in comp_keys:
            row = bt_df[(bt_df["name"] == k) & (bt_df["mode"] == m_lbl) & (bt_df["hold"] == 5) & (bt_df["split"] == "Full_2021_2024")]
            vals.append(float(row["net_sharpe"].iloc[0]))
        ax.bar(cx + (i - 1.0) * bw, vals, width=bw, color=clr, alpha=0.9, label=m_lbl.replace("_", " "))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(cx)
    ax.set_xticklabels(comp_labels, rotation=18, ha="right", fontsize=8.8)
    ax.set_ylabel("Net Sharpe Ratio (10bp, 5d Staggered)")
    ax.set_title("B. Survival of Net Sharpe After Barra Neutralization (2021–2024)")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig8_barra_neutralized_nav")

    # Print key summary tables
    print("\n=== BARRA STYLE EXPOSURES (2021-2024) ===")
    print(exp_df[["label"] + [f"{s}_exp" for s in STYLE_NAMES]].to_string(index=False))

    print("\n=== BARRA RETURN ATTRIBUTION (Full 2021-2024) ===")
    print(attr_df[attr_df["split"] == "Full_2021_2024"][
        ["label", "total_gross_ann", "pure_alpha_ann", "pure_alpha_sharpe", "pure_alpha_nw_t", "pure_alpha_share", "total_style_ann", "industry_ann"]
    ].to_string(index=False))

    print("\n=== BARRA RETURN ATTRIBUTION (Frozen OOS 2024) ===")
    print(attr_df[attr_df["split"] == "OOS_2024"][
        ["label", "total_gross_ann", "pure_alpha_ann", "pure_alpha_sharpe", "pure_alpha_nw_t", "pure_alpha_share", "total_style_ann", "industry_ann"]
    ].to_string(index=False))

    print("\n=== NEUTRALIZED BACKTEST SUMMARY (5d Hold, 10bp, Full 2021-2024) ===")
    print(bt_df[(bt_df["hold"] == 5) & (bt_df["split"] == "Full_2021_2024")][
        ["label", "mode", "ic", "ic_nw_t", "net_ann", "net_sharpe", "max_dd", "turnover", "break_even_bp"]
    ].to_string(index=False))

    print("\nSTAGE 2 BARRA COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
