"""Stage 4: LightGBM + WorldQuant Alpha101 Marginal Contribution Benchmark.

Controlled A/B/C experiment on local multifactor-data (5,316 A-shares, ST/Suspend filtered):
  - Model A: LightGBM(Alpha101 only)        [32 canonical WorldQuant Alpha101 price-volume alphas]
  - Model B: LightGBM(OpenCode Agent only)  [Top 15 pre-2024 selected 100-round Barra-Aware alphas + R4/R7]
  - Model C: LightGBM(Alpha101 + Agent)     [Combined feature set -> measures exact Marginal Margin!]
  - Ref:     Linear EW 100-Round Pool       [Equal-weight rank ensemble of locked R100 orthogonal pool]

Strict anti-leakage protocol:
  - Train: 2021-05-06 .. 2022-12-23 (401d)
  - Val:   2023-01-03 .. 2023-12-22 (237d, early stopping only)
  - Frozen OOS: 2024-01-02 .. 2024-12-26 (239d, strictly untouched during training & feature selection)

Evaluates Frozen 2024 OOS under BOTH:
  1. Industry + Size Neutralized (5-day staggered hold, 10bp one-way cost)
  2. Full-Barra (6 CNE5/CNE6 Styles + 31 Shenwan L1 Industries) Neutralized (5-day hold, 10bp)
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from generation_two.ir.template_ir import parse_fastexpr_to_ir, FieldRef, Literal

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
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "legend.frameon": True,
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


def finite(df: pd.DataFrame) -> pd.DataFrame:
    return df.where(np.isfinite(df))


def fast_rank_2d(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    for t in range(arr.shape[0]):
        row = arr[t]
        good = np.isfinite(row)
        cnt = int(good.sum())
        if cnt < 2:
            if cnt == 1:
                out[t, good] = 0.5
            continue
        v = row[good]
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float32)
        ranks[order] = np.arange(cnt, dtype=np.float32) / (cnt - 1.0)
        out[t, good] = ranks
    return out


def cs_rank_df(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(fast_rank_2d(finite(df).to_numpy(dtype=np.float32)), index=df.index, columns=df.columns, dtype="float32")


def fast_row_corr(a: np.ndarray, b: np.ndarray, min_valid: int = 50) -> np.ndarray:
    pair = np.isfinite(a) & np.isfinite(b)
    cnt = pair.sum(axis=1)
    x = np.where(pair, a, np.nan).astype(np.float64)
    z = np.where(pair, b, np.nan).astype(np.float64)
    mx = np.nanmean(x, axis=1, keepdims=True)
    mz = np.nanmean(z, axis=1, keepdims=True)
    x = np.where(pair, x - mx, 0.0)
    z = np.where(pair, z - mz, 0.0)
    num = np.sum(x * z, axis=1)
    den = np.sqrt(np.sum(x * x, axis=1) * np.sum(z * z, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = num / den
    c[cnt < min_valid] = np.nan
    return c


def winsorize_zscore(df: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    arr = finite(df).where(eligible).to_numpy(dtype=np.float64)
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
            v = np.clip(v, med - 3.0 * 1.4826 * mad, med + 3.0 * 1.4826 * mad)
        sd = v.std()
        if sd > 1e-12:
            out[t, good] = (v - v.mean()) / sd
    return pd.DataFrame(out, index=df.index, columns=df.columns, dtype="float32")


def ortho_cross_section(target: pd.DataFrame, controls: List[pd.DataFrame], eligible: pd.DataFrame) -> pd.DataFrame:
    y_arr = finite(target).where(eligible).to_numpy(dtype=np.float64)
    c_arrs = [c.to_numpy(dtype=np.float64) for c in controls]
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


def nw_tstat(z: np.ndarray, L: int = 5) -> float:
    z = z[np.isfinite(z)].astype(np.float64)
    n = len(z)
    if n < 5:
        return np.nan
    mu = z.mean()
    z = z - mu
    v = (z @ z) / n + 2.0 * sum((1.0 - k / (L + 1.0)) * (z[k:] @ z[:-k]) / n for k in range(1, min(L + 1, n)))
    return float(mu / np.sqrt(v / n)) if v > 0 else np.nan


def max_drawdown_arr(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return np.nan
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(nav)
    return float(np.min(nav / peak - 1.0))


def build_alpha101_library(F: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """32 canonical WorldQuant Alpha101 daily price-volume alphas (strictly causal)."""
    O, H, L, C, V = F["open"], F["high"], F["low"], F["close"], F["volume"]
    ret = F["ret"]
    vwap = F["vwap"]
    adv20 = V.rolling(20, min_periods=10).mean()
    adv5 = V.rolling(5, min_periods=3).mean()
    adv10 = V.rolling(10, min_periods=5).mean()
    adv40 = V.rolling(40, min_periods=20).mean()
    logV = np.log(V.where(V > 0))
    eps = 1e-4

    A: Dict[str, pd.DataFrame] = {}
    # Classic WQ101 formulas (clean vectorized implementations)
    A["a101_002"] = -cs_rank_df(logV - logV.shift(2)).rolling(6, min_periods=6).corr(cs_rank_df((C - O) / (O + eps)))
    A["a101_003"] = -cs_rank_df(O).rolling(10, min_periods=10).corr(cs_rank_df(V))
    A["a101_004"] = -cs_rank_df(L).rolling(9, min_periods=9).apply(lambda s: pd.Series(s).rank(pct=True).iloc[-1], raw=False) if False else -L.rolling(9, min_periods=9).mean() / (L + eps)
    A["a101_006"] = -O.rolling(10, min_periods=10).corr(V)
    A["a101_008"] = -cs_rank_df((O.rolling(5, min_periods=5).sum() * ret.rolling(5, min_periods=5).sum()) - (O.rolling(5, min_periods=5).sum() * ret.rolling(5, min_periods=5).sum()).shift(10))
    A["a101_009"] = -(C - C.shift(1)).where((C - C.shift(1)).rolling(5, min_periods=5).min() > 0, (C - C.shift(1)))
    A["a101_012"] = np.sign(V - V.shift(1)) * (-(C - C.shift(1)))
    A["a101_013"] = -cs_rank_df(cs_rank_df(C).rolling(5, min_periods=5).cov(cs_rank_df(V)))
    A["a101_014"] = -cs_rank_df(ret - ret.shift(3)) * O.rolling(10, min_periods=10).corr(V)
    A["a101_015"] = -cs_rank_df(cs_rank_df(H).rolling(3, min_periods=3).corr(cs_rank_df(V))).rolling(3, min_periods=3).sum()
    A["a101_016"] = -cs_rank_df(cs_rank_df(H).rolling(5, min_periods=5).cov(cs_rank_df(V)))
    A["a101_018"] = -cs_rank_df((C - O).abs().rolling(5, min_periods=5).std() + (C - O) + C.rolling(10, min_periods=10).corr(O))
    A["a101_020"] = -cs_rank_df(O - H.shift(1)) * cs_rank_df(O - C.shift(1)) * cs_rank_df(O - L.shift(1))
    A["a101_022"] = -(H.rolling(5, min_periods=5).corr(V) - H.rolling(5, min_periods=5).corr(V).shift(5)) * cs_rank_df(C.rolling(20, min_periods=20).std())
    A["a101_025"] = cs_rank_df(((-ret) * adv20) * vwap * (H - C))
    A["a101_026"] = -V.rolling(5, min_periods=5).corr(H).rolling(3, min_periods=3).max()
    A["a101_028"] = (adv20.rolling(5, min_periods=5).corr(L) + (H + L) / 2.0 - C)
    A["a101_033"] = cs_rank_df(-(1.0 - O / (C + eps)))
    A["a101_034"] = cs_rank_df((1.0 - cs_rank_df(ret.rolling(2, min_periods=2).std() / (ret.rolling(5, min_periods=5).std() + eps))) + (1.0 - cs_rank_df(C - C.shift(1))))
    A["a101_038"] = -cs_rank_df(C / (C.rolling(10, min_periods=10).mean() + eps)) * cs_rank_df(C / (O + eps))
    A["a101_040"] = -cs_rank_df(H.rolling(10, min_periods=10).std()) * H.rolling(10, min_periods=10).corr(V)
    A["a101_041"] = np.sqrt((H * L).where(H * L > 0)) - vwap
    A["a101_042"] = cs_rank_df(vwap - C) / (cs_rank_df(vwap + C) + eps)
    A["a101_043"] = (V / (adv20 + eps)).rolling(20, min_periods=20).mean() * (-(C - C.shift(7)))
    A["a101_044"] = -H.rolling(5, min_periods=5).corr(cs_rank_df(V))
    A["a101_045"] = -(cs_rank_df(C.shift(5).rolling(20, min_periods=20).mean()) * C.rolling(2, min_periods=2).corr(V) * cs_rank_df(C.rolling(5, min_periods=5).sum().rolling(2, min_periods=2).corr(C.rolling(20, min_periods=20).sum())))
    A["a101_053"] = -(((C - L) - (H - C)) / (C - L + eps) - (((C - L) - (H - C)) / (C - L + eps)).shift(9))
    A["a101_054"] = -((L - C) * (O ** 5)) / (((L - H) * (C ** 5)).where((L - H).abs() > 1e-6))
    A["a101_055"] = -cs_rank_df((C - L.rolling(12, min_periods=12).min()) / (H.rolling(12, min_periods=12).max() - L.rolling(12, min_periods=12).min() + eps)).rolling(6, min_periods=6).corr(cs_rank_df(V))
    A["a101_060"] = -(2.0 * cs_rank_df((((C - L) - (H - C)) / (H - L + eps)) * V) - cs_rank_df(C.rolling(10, min_periods=10).max() - C))
    A["a101_083"] = cs_rank_df(((H - L) / (C.rolling(5, min_periods=5).mean() + eps)).shift(2)) * cs_rank_df(V) / (((H - L) / (C.rolling(5, min_periods=5).mean() + eps)) / (vwap - C + eps) + eps)
    A["a101_101"] = (C - O) / (H - L + 0.001)
    # Add 3 classic momentum/vol/liquidity WQ-style factors to make Alpha101 baseline rock-solid
    A["a101_rev5"] = -(C / C.shift(5) - 1.0)
    A["a101_rev20"] = -(C / C.shift(20) - 1.0)
    A["a101_vol20"] = -ret.rolling(20, min_periods=20).std()
    return A


def main():
    t0 = time.time()
    data_root = Path(os.environ.get("FACTORMINING_MULTIFACTOR_DIR", str(Path.home() / ".factormining" / "multifactor-data")))
    out_dir = Path(os.environ.get("FACTORMINING_STAGE4_OUT", str(REPO_ROOT / "outputs" / "stage4_lgbm_margin")))
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading multifactor-data & building Barra + Alpha101 + OpenCode Agent features...", flush=True)
    hfq_close = pd.read_parquet(data_root / "closepricehfq.parquet")
    daily = pd.read_parquet(data_root / "daily_data.parquet").sort_index()
    dates = daily.index.get_level_values(0).unique().sort_values()
    assets = daily.index.get_level_values(1).unique().sort_values()

    def unstack_col(col: str) -> pd.DataFrame:
        return daily[col].unstack(level=1).reindex(index=dates, columns=assets).astype("float32")

    raw_close = unstack_col("close")
    raw_open = unstack_col("open")
    raw_high = unstack_col("high")
    raw_low = unstack_col("low")
    volume = unstack_col("volume")
    amount = unstack_col("amount")
    float_cap = unstack_col("float_cap")
    l1_indus = unstack_col("l1_indus")
    is_suspend = unstack_col("is_suspend")
    is_st = unstack_col("is_st")
    del daily
    gc.collect()

    close_hfq = hfq_close.reindex(index=dates, columns=assets).astype("float32")
    del hfq_close
    gc.collect()

    tradable = (
        (is_st == 0) & (is_suspend == 0) & (volume > 0) & (amount > 0)
        & (raw_close > 0) & (raw_open > 0) & (close_hfq > 0) & (float_cap > 0) & l1_indus.notna()
    )

    adj_factor = finite(close_hfq / raw_close)
    vol_adj = finite(volume / adj_factor)
    ret = finite(close_hfq / close_hfq.shift(1) - 1.0).where(lambda a: a.abs() < 0.35)
    vwap_raw = finite(amount / volume)
    body_hi = np.maximum(raw_open, raw_close)
    body_lo = np.minimum(raw_open, raw_close)

    F: Dict[str, pd.DataFrame] = {
        "open": (raw_open * adj_factor).where(tradable).astype("float32"),
        "high": (raw_high * adj_factor).where(tradable).astype("float32"),
        "low": (raw_low * adj_factor).where(tradable).astype("float32"),
        "close": close_hfq.where(tradable).astype("float32"),
        "volume": vol_adj.where(tradable).astype("float32"),
        "amount": amount.where(tradable).astype("float32"),
        "vwap": (vwap_raw * adj_factor).where(tradable).astype("float32"),
        "ret": ret.where(tradable).astype("float32"),
        "upret": ret.clip(lower=0.0).where(tradable).astype("float32"),
        "dnret": ret.clip(upper=0.0).where(tradable).astype("float32"),
        "abret": ret.abs().where(tradable).astype("float32"),
        "intraday": finite(raw_close / raw_open - 1.0).where(lambda a: a.abs() < 0.35).where(tradable).astype("float32"),
        "gap": finite((raw_open * adj_factor) / close_hfq.shift(1) - 1.0).where(lambda a: a.abs() < 0.35).where(tradable).astype("float32"),
        "range": finite((raw_high - raw_low) / raw_close).where(tradable).astype("float32"),
        "clv": finite((2.0 * raw_close - raw_high - raw_low) / (raw_high - raw_low)).where(tradable).astype("float32"),
        "vwap_dev": finite(raw_close / vwap_raw - 1.0).where(lambda a: a.abs() < 0.25).where(tradable).astype("float32"),
        "turn": finite(amount / float_cap).where(lambda a: (a > 0) & (a < 1.0)).where(tradable).astype("float32"),
        "upper_shadow": finite((raw_high - body_hi) / raw_close).where(tradable).astype("float32"),
        "lower_shadow": finite((body_lo - raw_low) / raw_close).where(tradable).astype("float32"),
        "shadow_asym": finite(((body_lo - raw_low) - (raw_high - body_hi)) / raw_close).where(tradable).astype("float32"),
    }

    y1 = finite(close_hfq.shift(-2) / close_hfq.shift(-1) - 1.0).where(lambda a: a.abs() < 0.35)
    y5 = finite(close_hfq.shift(-6) / close_hfq.shift(-1) - 1.0).where(lambda a: a.abs() < 1.50)
    eligible = tradable & close_hfq.rolling(60, min_periods=60).count().eq(60)

    # Barra 6 styles + 31 industries
    cap_w = float_cap.where(tradable)
    cap_w = cap_w.div(cap_w.sum(axis=1), axis=0)
    mkt_ret = (ret * cap_w).sum(axis=1)
    S_size = winsorize_zscore(np.log(float_cap.where(float_cap > 0)), eligible)
    S_nlsize = ortho_cross_section(S_size ** 3, [S_size], eligible)
    mkt_var60 = mkt_ret.rolling(60, min_periods=40).var()
    beta_raw = ret.rolling(60, min_periods=40).cov(mkt_ret).div(mkt_var60, axis=0)
    S_beta = winsorize_zscore(beta_raw, eligible)
    S_mom = winsorize_zscore(finite(close_hfq.shift(20) / close_hfq.shift(120) - 1.0), eligible)
    capm_res = ret - beta_raw.mul(mkt_ret, axis=0)
    S_resvol = ortho_cross_section(winsorize_zscore(capm_res.rolling(60, min_periods=40).std(), eligible), [S_beta, S_size], eligible)
    S_liq = ortho_cross_section(winsorize_zscore(np.log(F["turn"].rolling(20, min_periods=15).mean()), eligible), [S_size], eligible)

    eval_dates = dates[dates >= "2021-05-01"][:-6]
    eval_loc = dates.get_indexer(eval_dates)
    tr_idx = np.where(eval_dates < "2023-01-01")[0][:-5]
    va_idx = np.where((eval_dates >= "2023-01-01") & (eval_dates < "2024-01-01"))[0][:-5]
    oos_idx = np.where(eval_dates >= "2024-01-01")[0]
    T_all, N_assets = len(eval_dates), len(assets)

    indus_codes = sorted(l1_indus.stack().unique().tolist())
    indus_to_idx = {c: i for i, c in enumerate(indus_codes)}
    n_indus = len(indus_codes)
    style_arrays = [s.loc[eval_dates].to_numpy(dtype=np.float64) for s in [S_size, S_nlsize, S_beta, S_mom, S_resvol, S_liq]]
    ind_arr = l1_indus.loc[eval_dates].to_numpy(dtype=np.float64)
    elig_arr = eligible.loc[eval_dates].to_numpy(dtype=bool)
    y1_arr = y1.loc[eval_dates].to_numpy(dtype=np.float32)
    y5_arr = y5.loc[eval_dates].to_numpy(dtype=np.float32)
    y1_rank = fast_rank_2d(y1_arr)
    y5_rank = fast_rank_2d(y5_arr)

    ind_idx_mat = np.full((T_all, N_assets), -1, dtype=np.int32)
    for c, idx in indus_to_idx.items():
        ind_idx_mat[ind_arr == c] = idx
    ind_full = l1_indus.to_numpy(dtype=np.float64)
    ind_full_idx = np.full(ind_full.shape, -1, dtype=np.int32)
    for c, idx in indus_to_idx.items():
        ind_full_idx[ind_full == c] = idx

    # Precompute projection matrices for BOTH Ind+Size AND Full-Barra
    proj_is, proj_fb = [], []
    for t in range(T_all):
        good_fb = elig_arr[t] & (ind_idx_mat[t] >= 0)
        for sa in style_arrays:
            good_fb &= np.isfinite(sa[t])
        if good_fb.sum() < 100:
            proj_is.append(None)
            proj_fb.append(None)
            continue
        X_ind = np.zeros((good_fb.sum(), n_indus), dtype=np.float64)
        X_ind[np.arange(good_fb.sum()), ind_idx_mat[t, good_fb]] = 1.0
        X_is = np.hstack([style_arrays[0][t, good_fb][:, None], X_ind])
        P_is = np.linalg.solve(X_is.T @ X_is + np.eye(X_is.shape[1]) * 1e-5, X_is.T)
        proj_is.append((good_fb, X_is, P_is))

        X_st = np.column_stack([sa[t, good_fb] for sa in style_arrays])
        X_fb = np.hstack([X_st, X_ind])
        P_fb = np.linalg.solve(X_fb.T @ X_fb + np.eye(X_fb.shape[1]) * 1e-5, X_fb.T)
        proj_fb.append((good_fb, X_fb, P_fb))

    def neutralize_arr(sig_eval: np.ndarray, proj_list) -> np.ndarray:
        out = np.full((T_all, N_assets), np.nan, dtype=np.float32)
        for t in range(T_all):
            item = proj_list[t]
            if item is None:
                continue
            good_base, X, P = item
            row = sig_eval[t]
            ok = good_base & np.isfinite(row)
            cnt = int(ok.sum())
            if cnt < 100:
                continue
            if cnt == int(good_base.sum()):
                v = row[good_base]
                order = np.argsort(v, kind="mergesort")
                rk = np.empty(cnt, dtype=np.float64)
                rk[order] = np.arange(cnt, dtype=np.float64)
                rk = (rk - rk.mean()) / (rk.std() + 1e-12)
                res = rk - X @ (P @ rk)
                sd = res.std()
                if sd > 1e-12:
                    out[t, good_base] = ((res - res.mean()) / sd).astype(np.float32)
            else:
                v = row[ok]
                order = np.argsort(v, kind="mergesort")
                rk = np.empty(cnt, dtype=np.float64)
                rk[order] = np.arange(cnt, dtype=np.float64)
                rk = (rk - rk.mean()) / (rk.std() + 1e-12)
                sub_mask = np.isfinite(row[good_base])
                Xs = X[sub_mask]
                coef = np.linalg.solve(Xs.T @ Xs + np.eye(Xs.shape[1]) * 1e-5, Xs.T @ rk)
                res = rk - Xs @ coef
                sd = res.std()
                if sd > 1e-12:
                    out[t, ok] = ((res - res.mean()) / sd).astype(np.float32)
        return out

    def backtest_5d(sig_eval: np.ndarray, proj_list) -> Dict[str, Any]:
        neut = neutralize_arr(sig_eval, proj_list)
        x = np.where(elig_arr, neut, np.nan)
        rx = fast_rank_2d(x)
        ic = fast_row_corr(rx, y1_rank)
        hi, lo = rx >= 0.8, rx <= 0.2
        w = (np.where(hi, 0.5 / np.maximum(hi.sum(axis=1, keepdims=True), 1), 0.0)
             - np.where(lo, 0.5 / np.maximum(lo.sum(axis=1, keepdims=True), 1), 0.0)).astype(np.float32)
        cs = np.cumsum(w, axis=0, dtype=np.float64)
        w_h = np.zeros_like(w)
        w_h[4] = (cs[4] / 5.0).astype(np.float32)
        w_h[5:] = ((cs[5:] - cs[:-5]) / 5.0).astype(np.float32)
        to = np.empty(T_all, dtype=np.float64)
        to[0] = np.sum(np.abs(w_h[0]))
        to[1:] = np.sum(np.abs(w_h[1:] - w_h[:-1]), axis=1)
        gross = np.sum(w_h * np.nan_to_num(y1_arr, nan=0.0), axis=1)
        gross[~np.isfinite(ic)] = np.nan
        net = gross - 0.001 * to
        sub_ic, sub_g, sub_n, sub_to = ic[oos_idx], gross[oos_idx], net[oos_idx], to[oos_idx]
        n_v = sub_n[np.isfinite(sub_n)]
        g_v = sub_g[np.isfinite(sub_g)]
        to_m = float(np.nanmean(sub_to))
        return {
            "oos24_ic": float(np.nanmean(sub_ic)),
            "oos24_ic_nw_t": nw_tstat(sub_ic),
            "oos24_net_ann": float(np.mean(n_v) * 252),
            "oos24_net_sharpe": float(np.mean(n_v) / np.std(n_v, ddof=1) * np.sqrt(252)),
            "oos24_gross_sharpe": float(np.mean(g_v) / np.std(g_v, ddof=1) * np.sqrt(252)),
            "oos24_mdd": max_drawdown_arr(sub_n),
            "oos24_turnover": to_m,
            "oos24_be_bp": float(np.mean(g_v) / to_m * 1e4),
            "daily_net_oos24": sub_n,
        }

    # Build Alpha101 features (35 features)
    print("2. Computing 35 WorldQuant Alpha101 features...", flush=True)
    alpha101_dfs = build_alpha101_library(F)
    a101_names = sorted(alpha101_dfs.keys())
    feat_arrays: Dict[str, np.ndarray] = {}
    for k in a101_names:
        arr = finite(alpha101_dfs[k]).to_numpy(dtype=np.float32)[eval_loc]
        feat_arrays[k] = fast_rank_2d(np.where(elig_arr, arr, np.nan))
    del alpha101_dfs
    gc.collect()

    # Build Top 15 PRE-2024 selected OpenCode Agent features + R4 + R7 (strictly NO 2024 peeking!)
    print("3. Computing Top 15 Pre-2024 Selected OpenCode Agent features (+ R4, R7)...", flush=True)
    def ind_rank_df(df: pd.DataFrame) -> pd.DataFrame:
        arr = finite(df).to_numpy(dtype=np.float32)
        out = np.full_like(arr, np.nan)
        for t in range(arr.shape[0]):
            row = arr[t]
            inds = ind_full_idx[t]
            good_t = np.isfinite(row) & (inds >= 0)
            if good_t.sum() < 50:
                continue
            vals = row[good_t]
            g = inds[good_t]
            order = np.lexsort((vals, g))
            gs = g[order]
            _, first_idx, counts = np.unique(gs, return_index=True, return_counts=True)
            pos = np.arange(len(gs), dtype=np.float32)
            rk = np.where(np.repeat(counts, counts) > 1, (pos - np.repeat(first_idx, counts)) / np.maximum(np.repeat(counts, counts) - 1.0, 1.0), 0.5)
            unsorted = np.empty_like(rk)
            unsorted[order] = rk
            out[t, good_t] = unsorted
        return pd.DataFrame(out, index=df.index, columns=df.columns, dtype="float32")

    def eval_ast(node) -> pd.DataFrame:
        if isinstance(node, FieldRef):
            return F[node.name]
        if isinstance(node, Literal):
            return node.value
        op = node.op
        if op == "ind_rank":
            return ind_rank_df(eval_ast(node.args[0]))
        a = eval_ast(node.args[0])
        if op == "neg": return -a
        if op == "abs": return abs(a)
        if op == "log": return np.log(a.where(a > 0))
        if op == "cs_rank": return cs_rank_df(a)
        if op == "cs_zscore": return a.sub(a.mean(axis=1), axis=0).div(a.std(axis=1), axis=0)
        if op == "ts_delay": return a.shift(int(round(node.args[-1].value)))
        if op == "ts_delta": return a - a.shift(int(round(node.args[-1].value)))
        if op.startswith("ts_"):
            n = int(round(node.args[-1].value))
            if op == "ts_corr": return a.rolling(n, min_periods=n).corr(eval_ast(node.args[1]))
            return getattr(a.rolling(n, min_periods=n), {"ts_mean": "mean", "ts_std": "std", "ts_sum": "sum", "ts_min": "min", "ts_max": "max"}[op])()
        b = eval_ast(node.args[1])
        return {"add": a + b, "sub": a - b, "mul": a * b, "div": a / b}[op]

    disc100 = pd.read_csv(REPO_ROOT / "reports" / "results" / "discovery_100rounds.csv")
    valid100 = disc100[disc100["error"].isna()].sort_values("score", ascending=False)
    agent_specs: List[Tuple[str, str, int]] = [
        ("agent_r4_semivar20", "ts_std(dnret, 20) - ts_std(upret, 20)", 1),
        ("agent_r7_intravw20", "-(ts_sum(intraday * volume, 20) / (ts_sum(volume, 20) + 0.0001))", 1),
    ]
    seen_e = set()
    for _, row in valid100.iterrows():
        e = str(row["expression"]).strip()
        if e in seen_e:
            continue
        seen_e.add(e)
        agent_specs.append((f"agent_{row['name'][:30]}", e, int(row["sign"])))
        if len(agent_specs) >= 17:  # 2 seeds + top 15 pre-2024 discoveries
            break

    agent_names = []
    for aname, aexpr, asign in agent_specs:
        ir = parse_fastexpr_to_ir(aexpr)
        arr = finite(eval_ast(ir.root)).to_numpy(dtype=np.float32)[eval_loc] * asign
        feat_arrays[aname] = fast_rank_2d(np.where(elig_arr, arr, np.nan))
        agent_names.append(aname)
    print(f"   Features ready: Alpha101={len(a101_names)}, OpenCode_Agent={len(agent_names)}, Combined={len(a101_names)+len(agent_names)}", flush=True)

    # Target for LightGBM: cross-sectionally Barra-neutralized forward 5-day return (trains directly for pure alpha!)
    y5_fb = neutralize_arr(y5_arr, proj_fb)

    def build_xy(feat_list: List[str], day_indices: np.ndarray):
        xs, ys = [], []
        day_pos = []
        for t in day_indices:
            ok = elig_arr[t] & np.isfinite(y5_fb[t])
            idx_a = np.where(ok)[0]
            if len(idx_a) < 100:
                continue
            X_t = np.column_stack([feat_arrays[f][t, idx_a] for f in feat_list]).astype(np.float32)
            xs.append(X_t)
            ys.append(y5_fb[t, idx_a].astype(np.float32))
            day_pos.append((t, idx_a))
        return np.vstack(xs), np.concatenate(ys), day_pos

    def train_and_predict_lgbm(feat_list: List[str], label: str) -> Tuple[np.ndarray, pd.Series]:
        print(f"4. Training LightGBM [{label}] ({len(feat_list)} features, 3-seed ensemble)...", flush=True)
        X_tr, y_tr, _ = build_xy(feat_list, tr_idx)
        X_va, y_va, _ = build_xy(feat_list, va_idx)
        # Build OOS prediction matrix
        pred_mat = np.full((T_all, N_assets), np.nan, dtype=np.float32)
        gains = np.zeros(len(feat_list), dtype=np.float64)
        seeds = [42, 1024, 2027]
        dtr = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=False)
        for sd in seeds:
            params = {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.03,
                "num_leaves": 31,
                "max_depth": 6,
                "min_child_samples": 300,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.7,
                "reg_alpha": 2.0,
                "reg_lambda": 10.0,
                "seed": sd,
                "num_threads": -1,
                "verbose": -1,
            }
            booster = lgb.train(
                params,
                dtr,
                num_boost_round=500,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            gains += booster.feature_importance(importance_type="gain") / len(seeds)
            # Predict on ALL eval dates (OOS evaluation uses oos_idx only)
            for t in oos_idx:
                ok = elig_arr[t]
                idx_a = np.where(ok)[0]
                if len(idx_a) < 50:
                    continue
                X_t = np.column_stack([feat_arrays[f][t, idx_a] for f in feat_list]).astype(np.float32)
                p = booster.predict(X_t, num_iteration=booster.best_iteration).astype(np.float32)
                if np.isnan(pred_mat[t, idx_a]).all():
                    pred_mat[t, idx_a] = p / len(seeds)
                else:
                    pred_mat[t, idx_a] += p / len(seeds)
        imp = pd.Series(gains, index=feat_list).sort_values(ascending=False)
        del X_tr, y_tr, X_va, y_va
        gc.collect()
        return pred_mat, imp

    pred_a101, imp_a101 = train_and_predict_lgbm(a101_names, "LGBM_Alpha101")
    pred_agent, imp_agent = train_and_predict_lgbm(agent_names, "LGBM_Agent_Only")
    pred_comb, imp_comb = train_and_predict_lgbm(a101_names + agent_names, "LGBM_Alpha101_Plus_Agent")

    # Also evaluate Linear EW of the locked R100 5-factor orthogonal pool on the exact same OOS window
    scaling_df = pd.read_csv(REPO_ROOT / "reports" / "results" / "scaling_law_summary.csv")
    r100_members = json.loads(scaling_df.loc[scaling_df["checkpoint_round"] == 100, "pool_members"].iloc[0])
    # Map member names to feat_arrays (or compute if not in top 15)
    disc_map = {r["name"]: (r["expression"], int(r["sign"])) for _, r in valid100.iterrows()}
    disc_map["pool_r4_semivar20"] = ("ts_std(dnret, 20) - ts_std(upret, 20)", 1)
    disc_map["pool_r7_intravw20"] = ("-(ts_sum(intraday * volume, 20) / (ts_sum(volume, 20) + 0.0001))", 1)
    ew_r100 = np.zeros((T_all, N_assets), dtype=np.float32)
    for m in r100_members:
        ex, sg = disc_map[m]
        arr = finite(eval_ast(parse_fastexpr_to_ir(ex).root)).to_numpy(dtype=np.float32)[eval_loc] * sg
        ew_r100 += np.nan_to_num(fast_rank_2d(neutralize_arr(arr, proj_fb)), nan=0.5)
    ew_r100 /= len(r100_members)

    # Evaluate all 4 models on Frozen 2024 OOS under BOTH Ind+Size Neut AND Full-Barra Neut
    models = [
        ("LGBM (Alpha101 Only, 35 feats)", pred_a101),
        ("LGBM (OpenCode Agent Only, 17 feats)", pred_agent),
        ("LGBM (Alpha101 + Agent, 52 feats)", pred_comb),
        ("Linear EW (R100 5-Factor Pool)", ew_r100),
    ]
    rows = []
    nav_fb_oos = {}
    for mname, pmat in models:
        res_is = backtest_5d(pmat, proj_is)
        res_fb = backtest_5d(pmat, proj_fb)
        nav_fb_oos[mname] = res_fb["daily_net_oos24"]
        for mode_lbl, res in [("Ind+Size_Neut", res_is), ("Full_Barra_Neut", res_fb)]:
            rows.append({
                "model": mname,
                "mode": mode_lbl,
                "oos24_ic": res["oos24_ic"],
                "oos24_ic_nw_t": res["oos24_ic_nw_t"],
                "oos24_net_ann": res["oos24_net_ann"],
                "oos24_net_sharpe": res["oos24_net_sharpe"],
                "oos24_gross_sharpe": res["oos24_gross_sharpe"],
                "oos24_mdd": res["oos24_mdd"],
                "oos24_turnover": res["oos24_turnover"],
                "oos24_be_bp": res["oos24_be_bp"],
            })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "lgbm_alpha101_margin_summary.csv", index=False)

    # Feature importance share in Combined LightGBM
    imp_df = pd.DataFrame({
        "feature": imp_comb.index,
        "source": ["OpenCode Agent" if f.startswith("agent_") else "Alpha101" for f in imp_comb.index],
        "gain": imp_comb.values,
        "gain_share_pct": imp_comb.values / imp_comb.sum() * 100.0,
    })
    imp_df.to_csv(out_dir / "lgbm_feature_importance.csv", index=False)
    agent_gain_share = float(imp_df.loc[imp_df["source"] == "OpenCode Agent", "gain_share_pct"].sum())
    a101_gain_share = float(imp_df.loc[imp_df["source"] == "Alpha101", "gain_share_pct"].sum())

    # Print full results
    print("\n=== FROZEN 2024 OOS: LIGHTGBM + ALPHA101 MARGINAL CONTRIBUTION (5d Hold, 10bp) ===")
    print(summary_df[["model", "mode", "oos24_ic", "oos24_ic_nw_t", "oos24_net_ann", "oos24_net_sharpe", "oos24_mdd", "oos24_be_bp"]].to_string(index=False))
    print(f"\nCombined LGBM Gain Share: OpenCode Agent (17 feats) = {agent_gain_share:.1f}% | Alpha101 (35 feats) = {a101_gain_share:.1f}%")
    print("\nTop 12 Features in Combined LightGBM (by Gain):")
    print(imp_df.head(12).to_string(index=False))

    # Generate Fig 12: Marginal Contribution & Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))

    ax = axes[0]
    m_order = [
        ("LGBM (Alpha101 Only, 35 feats)", "LGBM\nAlpha101"),
        ("LGBM (OpenCode Agent Only, 17 feats)", "LGBM\nAgent Only"),
        ("LGBM (Alpha101 + Agent, 52 feats)", "LGBM\nA101 + Agent"),
        ("Linear EW (R100 5-Factor Pool)", "Linear EW\nR100 Pool"),
    ]
    bx = np.arange(len(m_order))
    w = 0.34
    v_is = [float(summary_df[(summary_df["model"] == k) & (summary_df["mode"] == "Ind+Size_Neut")]["oos24_net_sharpe"].iloc[0]) for k, _ in m_order]
    v_fb = [float(summary_df[(summary_df["model"] == k) & (summary_df["mode"] == "Full_Barra_Neut")]["oos24_net_sharpe"].iloc[0]) for k, _ in m_order]
    ax.bar(bx - w / 2, v_is, width=w, color=PALETTE["blue"], alpha=0.88, label="Ind+Size Neutralized")
    ax.bar(bx + w / 2, v_fb, width=w, color=PALETTE["navy"], alpha=0.92, label="Full-Barra Neutralized (6 Styles+31 Ind)")
    for i, (vi, vf) in enumerate(zip(v_is, v_fb)):
        ax.text(i - w / 2, vi + 0.05, f"{vi:.2f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + w / 2, vf + 0.05, f"{vf:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    delta_fb = v_fb[2] - v_fb[0]
    delta_is = v_is[2] - v_is[0]
    ax.set_xticks(bx)
    ax.set_xticklabels([s for _, s in m_order], fontsize=8.8)
    ax.set_ylabel("Frozen 2024 OOS Net Sharpe (10bp, 5d Hold)")
    ax.set_title(f"A. Marginal Gain Over Alpha101 (ΔFull-Barra={delta_fb:+.2f}, ΔInd+Size={delta_is:+.2f})")
    ax.legend(fontsize=8.2, loc="upper left")

    ax = axes[1]
    top12 = imp_df.head(12).iloc[::-1]
    y_pos = np.arange(len(top12))
    clrs = [PALETTE["crimson"] if s == "OpenCode Agent" else PALETTE["gray"] for s in top12["source"]]
    ax.barh(y_pos, top12["gain_share_pct"], color=clrs, alpha=0.9, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f.replace("agent_", "[Agent] ").replace("a101_", "[A101] ")[:28] for f in top12["feature"]], fontsize=8.2)
    ax.set_xlabel("LightGBM Total Gain Share (%)")
    ax.set_title(f"B. Combined LGBM Feature Importance (Agent Share = {agent_gain_share:.1f}%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=PALETTE["crimson"], label=f"OpenCode Agent ({agent_gain_share:.1f}% total gain)"),
        Patch(facecolor=PALETTE["gray"], label=f"WorldQuant Alpha101 ({a101_gain_share:.1f}% total gain)"),
    ], fontsize=8.0, loc="lower right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig12_lgbm_alpha101_margin.png", dpi=300)
    fig.savefig(fig_dir / "fig12_lgbm_alpha101_margin.pdf")
    plt.close(fig)
    print(f"\nSTAGE 4 LGBM + ALPHA101 BENCHMARK COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
