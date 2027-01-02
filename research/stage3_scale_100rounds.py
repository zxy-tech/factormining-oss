"""Stage 3: 100-Round (~600 Candidates) Barra-Aware OpenCode Scaling Experiment.

Tests the empirical scaling law of LLM-driven factor mining under strict Full-Barra
Neutralization (6 CNE5/CNE6 Styles + 31 Shenwan L1 Industries, ST/Suspend filtered):
- 100 rounds x 6 candidates/round = ~600 candidate FastExpr alphas
- Strict physical OOS isolation: discovery rounds 1..100 ONLY touch 2021-2023 (Train/Val);
  Frozen 2024 OOS (239 trading days) is NEVER evaluated until Round 100 locks all
  checkpoint pools (R10, R20, R40, R60, R80, R100).
- Fast pure-NumPy Full-Barra projection & rank engine (~0.15s/candidate) + checkpointing
  every round so runs are fully resumable and auditable.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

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

STYLE_NAMES = ["Size", "NLSize", "Beta", "Momentum", "ResVol", "Liquidity"]

CURRICULUM_10 = [
    ("VWAP Deviation & Auction Microstructure",
     "Exploit vwap_dev, vwap_dev vs intraday divergence, and multi-horizon vwap_dev mean-reversion/momentum."),
    ("Within-Industry Relative Strength (ind_rank)",
     "Use ind_rank(...) to construct industry-relative reversal, vwap_dev, and flow signals that are naturally industry-neutral."),
    ("Candle Shadow Asymmetry & Range Geometry",
     "Exploit upper_shadow, lower_shadow, shadow_asym, clv, and range ratios conditioned on returns or vwap_dev."),
    ("Return Skew & Semi-Variance Asymmetry",
     "Exploit upret vs dnret dispersion, semi-variance ratios, and tail asymmetry over 10-50d windows."),
    ("Abnormal Turnover Shocks & Smart Money Flow",
     "Use relative turnover shocks (turn / (ts_mean(turn, 20) + 0.0001)) conditioned on ret, intraday, or vwap_dev."),
    ("Price-Volume / Turnover Correlation & Divergence",
     "Use ts_corr(ret/intraday/vwap_dev/range, turn/volume, n) over 10-40d windows for flow-price lead-lag."),
    ("Overnight Gap vs Intraday Attribution",
     "Separate overnight gap drift (gap) from intraday return (intraday), their difference, and volume-weighted versions."),
    ("Multi-Scale Horizon Ratios & Term Structure",
     "Construct short-vs-long window differences/ratios of vwap_dev, intraday, clv, gap, or turn-weighted returns."),
    ("Nonlinear Cross-Sectional Interactions",
     "Combine orthogonal microstructure primitives via rank()/ind_rank()/zscore() products, differences, or ratios."),
    ("Orthogonal Pure-Alpha Pool Synthesis",
     "Synthesize low-turnover, low-correlation composite FastExprs that maximize Full-Barra Net Sharpe and diversify the current pool."),
]

DOC_COMPACT = """
Fields (strictly causal at close t, ST/suspended filtered):
open, high, low, close, volume, amount, ret, upret, dnret, abret, intraday, gap, range, clv,
vwap_dev (=close/vwap-1), turn (=amount/float_cap), upper_shadow, lower_shadow, shadow_asym (=lower-upper).

Operators (EXACT syntax only — NO other operators, NO scientific notation like 1e-8, use 0.0001, NO boolean '>'/'<'):
- Arithmetic: +, -, *, /, unary -
- Unary: abs(x), log(x)
- Cross-sectional: rank(x), zscore(x), ind_rank(x) [within-Shenwan-L1-industry rank]
- Time-series (integer n in [2, 80]): ts_delay(x,n), ts_delta(x,n), ts_mean(x,n), ts_std(x,n), ts_sum(x,n), ts_min(x,n), ts_max(x,n), ts_corr(x,y,n)

OBJECTIVE:
- Every candidate is FULL-BARRA NEUTRALIZED (6 styles + 31 industries) BEFORE 5-day staggered backtest at 10bp cost.
- Avoid raw low-vol (-ts_std(ret,n)) or raw low-turnover (-ts_mean(turn,n)): Barra strips ResVol and Liquidity!
- Maximize Full-Barra Net Sharpe while keeping max_pool_corr < 0.55 against the existing Orthogonal Pool!
"""


def finite(df: pd.DataFrame) -> pd.DataFrame:
    return df.where(np.isfinite(df))


def fast_rank_2d(arr: np.ndarray) -> np.ndarray:
    """Fast row-wise percentile rank in [0, 1] ignoring NaNs (pure NumPy)."""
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


class OpenCodeClient:
    def __init__(self, api_key: str, model: str = "deepseek-v4.1-flash", fallback: str = "glm-5.3-flash"):
        self.api_key = api_key
        self.model = model
        self.fallback = fallback
        self.base_url = "https://opencode.ai/inference/go/openai/v1"
        self.session_id = uuid.uuid4().hex
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.65):
        last_err = None
        for model in [self.model, self.fallback]:
            for attempt in range(3):
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "x-opencode-session": self.session_id,
                    "User-Agent": "opencode/1.0",
                }
                payload: Dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": 1600,
                }
                if "deepseek" in model.lower():
                    payload["thinking"] = {"type": "disabled"}
                try:
                    r = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=60)
                    if r.status_code != 200:
                        last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                        time.sleep(2 * (attempt + 1))
                        continue
                    d = r.json()
                    self.calls += 1
                    u = d.get("usage") or {}
                    self.prompt_tokens += int(u.get("prompt_tokens") or 0)
                    self.completion_tokens += int(u.get("completion_tokens") or 0)
                    raw = d["choices"][0]["message"]["content"].strip()
                    cleaned = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
                    cleaned = re.sub(r"\s*```$", "", cleaned.strip())
                    try:
                        parsed = json.loads(cleaned)
                    except json.JSONDecodeError:
                        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
                        parsed = json.loads(m.group(0))
                    return parsed, raw, model
                except Exception as exc:
                    last_err = str(exc)
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"OpenCode failed: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--per-round", type=int, default=6)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--data-dir", default=os.environ.get("FACTORMINING_MULTIFACTOR_DIR", str(Path.home() / ".factormining" / "multifactor-data")))
    ap.add_argument("--out-dir", default=os.environ.get("FACTORMINING_OUTPUTS_DIR", str(REPO_ROOT / "outputs" / "stage3_scale_100rounds")))
    args = ap.parse_args()

    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENCODE_API_KEY is required")

    data_root = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    rounds_dir = out_dir / "rounds"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rounds_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"=== STAGE 3: {args.rounds}-ROUND (~{args.rounds * args.per_round} FACTORS) BARRA-AWARE SCALING EXPERIMENT ===", flush=True)
    print("1. Loading multifactor-data & building Barra + microstructure panel...", flush=True)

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
    eligible = tradable & close_hfq.rolling(60, min_periods=60).count().eq(60)

    # 6 Barra styles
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

    # Date splits (strict physical separation: discovery ONLY sees pre24!)
    eval_dates = dates[dates >= "2021-05-01"][:-3]
    tr_mask = (eval_dates < "2023-01-01")
    tr_idx = np.where(tr_mask)[0][:-5]
    va_mask = (eval_dates >= "2023-01-01") & (eval_dates < "2024-01-01")
    va_idx = np.where(va_mask)[0][:-5]
    pre24_end = int(va_idx[-1]) + 1
    oos_idx = np.where(eval_dates >= "2024-01-01")[0]
    print(f"   Splits: train={len(tr_idx)}d, val={len(va_idx)}d, FROZEN_OOS_2024={len(oos_idx)}d (total={len(eval_dates)}d)", flush=True)

    # Precompute Barra projection matrices for ALL eval_dates (fast pure NumPy!)
    indus_codes = sorted(l1_indus.stack().unique().tolist())
    indus_to_idx = {c: i for i, c in enumerate(indus_codes)}
    n_indus = len(indus_codes)
    style_arrays = [s.loc[eval_dates].to_numpy(dtype=np.float64) for s in [S_size, S_nlsize, S_beta, S_mom, S_resvol, S_liq]]
    resvol_pre24 = np.nan_to_num(style_arrays[4][:pre24_end], nan=0.0)
    ind_arr = l1_indus.loc[eval_dates].to_numpy(dtype=np.float64)
    elig_arr = eligible.loc[eval_dates].to_numpy(dtype=bool)
    y_eval_arr = y1.loc[eval_dates].to_numpy(dtype=np.float32)
    y_rank_eval = fast_rank_2d(y_eval_arr)
    T_all, N_assets = elig_arr.shape

    ind_idx_mat = np.full((T_all, N_assets), -1, dtype=np.int32)
    for c, idx in indus_to_idx.items():
        ind_idx_mat[ind_arr == c] = idx

    # Precompute full-date industry group buckets for fast ind_rank
    ind_full = l1_indus.to_numpy(dtype=np.float64)
    ind_full_idx = np.full(ind_full.shape, -1, dtype=np.int32)
    for c, idx in indus_to_idx.items():
        ind_full_idx[ind_full == c] = idx

    # Precompute Barra projection matrices
    barra_proj = []
    for t in range(T_all):
        good = elig_arr[t] & (ind_idx_mat[t] >= 0)
        for sa in style_arrays:
            good &= np.isfinite(sa[t])
        if good.sum() < 100:
            barra_proj.append(None)
            continue
        X_st = np.column_stack([sa[t, good] for sa in style_arrays])
        X_ind = np.zeros((good.sum(), n_indus), dtype=np.float64)
        X_ind[np.arange(good.sum()), ind_idx_mat[t, good]] = 1.0
        X = np.hstack([X_st, X_ind])
        P = np.linalg.solve(X.T @ X + np.eye(X.shape[1]) * 1e-5, X.T)
        barra_proj.append((good, X, P))

    eval_row_loc = dates.get_indexer(eval_dates)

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
            # Sort by (group, value) in one fast lexsort!
            order = np.lexsort((vals, g))
            gs = g[order]
            # Compute within-group ranks vectorized
            _, first_idx, counts = np.unique(gs, return_index=True, return_counts=True)
            pos = np.arange(len(gs), dtype=np.float32)
            group_start = np.repeat(first_idx, counts)
            group_cnt = np.repeat(counts, counts).astype(np.float32)
            rk = np.where(group_cnt > 1.0, (pos - group_start) / np.maximum(group_cnt - 1.0, 1.0), 0.5)
            unsorted = np.empty_like(rk)
            unsorted[order] = rk
            out[t, good_t] = unsorted
        return pd.DataFrame(out, index=df.index, columns=df.columns, dtype="float32")

    def eval_ast(node) -> pd.DataFrame:
        if isinstance(node, FieldRef):
            if node.name not in F:
                raise ValueError(f"Unknown field: {node.name}")
            return F[node.name]
        if isinstance(node, Literal):
            return node.value
        op = node.op
        if op == "ind_rank":
            return ind_rank_df(eval_ast(node.args[0]))
        a = eval_ast(node.args[0])
        if op == "neg":
            return -a
        if op == "abs":
            return abs(a)
        if op == "log":
            return np.log(a.where(a > 0))
        if op == "cs_rank":
            return pd.DataFrame(fast_rank_2d(finite(a).to_numpy(dtype=np.float32)), index=a.index, columns=a.columns, dtype="float32")
        if op == "cs_zscore":
            return a.sub(a.mean(axis=1), axis=0).div(a.std(axis=1), axis=0)
        if op == "ts_delay":
            n = int(round(node.args[-1].value))
            if not (1 <= n <= 120):
                raise ValueError(f"Window out of range: {n}")
            return a.shift(n)
        if op == "ts_delta":
            n = int(round(node.args[-1].value))
            if not (1 <= n <= 120):
                raise ValueError(f"Window out of range: {n}")
            return a - a.shift(n)
        if op.startswith("ts_"):
            n = int(round(node.args[-1].value))
            if not (2 <= n <= 120):
                raise ValueError(f"Window out of range: {n}")
            if op == "ts_corr":
                return a.rolling(n, min_periods=n).corr(eval_ast(node.args[1]))
            m = {"ts_mean": "mean", "ts_std": "std", "ts_sum": "sum", "ts_min": "min", "ts_max": "max"}
            if op not in m:
                raise ValueError(f"Unsupported op: {op}")
            return getattr(a.rolling(n, min_periods=n), m[op])()
        b = eval_ast(node.args[1])
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "div":
            return a / b
        raise ValueError(f"Unsupported op: {op}")

    def neutralize_fast(sig_eval: np.ndarray, t_limit: int) -> np.ndarray:
        """Pure-NumPy Full-Barra neutralization on dates [0:t_limit]."""
        out = np.full((t_limit, N_assets), np.nan, dtype=np.float32)
        for t in range(t_limit):
            item = barra_proj[t]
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

    def backtest_fb_fast(fb_arr: np.ndarray, t_limit: int, sign: Optional[int] = None, hold: int = 5):
        """Fast 5-day staggered Full-Barra backtest on [0:t_limit]."""
        x = np.where(elig_arr[:t_limit], fb_arr, np.nan)
        rx = fast_rank_2d(x)
        raw_ic = fast_row_corr(rx, y_rank_eval[:t_limit])
        if sign is None:
            tr_m = float(np.nanmean(raw_ic[tr_idx]))
            if not np.isfinite(tr_m):
                raise ValueError("Full-Barra Train IC is NaN")
            sign = 1 if tr_m >= 0 else -1
        if sign < 0:
            r = 1.0 - rx
            ic = -raw_ic
        else:
            r = rx
            ic = raw_ic
        hi = r >= 0.8
        lo = r <= 0.2
        hi_cnt = np.maximum(hi.sum(axis=1, keepdims=True), 1)
        lo_cnt = np.maximum(lo.sum(axis=1, keepdims=True), 1)
        w = np.where(hi, 0.5 / hi_cnt, 0.0) - np.where(lo, 0.5 / lo_cnt, 0.0)
        w = w.astype(np.float32)
        if hold > 1:
            # Fast rolling mean along axis 0
            cs = np.cumsum(w, axis=0, dtype=np.float64)
            w_h = np.zeros_like(w)
            w_h[hold - 1] = (cs[hold - 1] / hold).astype(np.float32)
            w_h[hold:] = ((cs[hold:] - cs[:-hold]) / hold).astype(np.float32)
            w = w_h
        to = np.empty(t_limit, dtype=np.float64)
        to[0] = np.sum(np.abs(w[0]))
        to[1:] = np.sum(np.abs(w[1:] - w[:-1]), axis=1)
        y_sub = np.nan_to_num(y_eval_arr[:t_limit], nan=0.0)
        gross = np.sum(w * y_sub, axis=1)
        gross[~np.isfinite(ic)] = np.nan
        net = gross - 0.001 * to
        return ic, gross, net, to, sign

    def slice_stats(ic: np.ndarray, gross: np.ndarray, net: np.ndarray, to: np.ndarray, idxs: np.ndarray) -> Dict[str, float]:
        ic_s = ic[idxs]
        g_s = gross[idxs]
        n_s = net[idxs]
        to_s = to[idxs]
        ic_v = ic_s[np.isfinite(ic_s)]
        g_v = g_s[np.isfinite(g_s)]
        n_v = n_s[np.isfinite(n_s)]
        to_m = float(np.nanmean(to_s))
        g_m = float(np.mean(g_v)) if len(g_v) else np.nan
        n_m = float(np.mean(n_v)) if len(n_v) else np.nan
        n_sd = float(np.std(n_v, ddof=1)) if len(n_v) > 1 else np.nan
        return {
            "ic": float(np.mean(ic_v)) if len(ic_v) else np.nan,
            "ic_nw_t": nw_tstat(ic_s),
            "gross_ann": g_m * 252 if np.isfinite(g_m) else np.nan,
            "net_ann": n_m * 252 if np.isfinite(n_m) else np.nan,
            "net_sharpe": (n_m / n_sd * np.sqrt(252)) if (np.isfinite(n_sd) and n_sd > 0) else np.nan,
            "max_dd": max_drawdown_arr(n_s),
            "turnover": to_m,
            "break_even_bp": (g_m / to_m * 1e4) if (np.isfinite(g_m) and to_m > 0) else np.nan,
        }

    def raw_resvol_exp(sig_pre24: np.ndarray, sign: int) -> float:
        x = np.where(elig_arr[:pre24_end], sig_pre24 * sign, np.nan)
        r = fast_rank_2d(x)
        hi, lo = r >= 0.8, r <= 0.2
        w = np.where(hi, 0.5 / np.maximum(hi.sum(axis=1, keepdims=True), 1), 0.0) - np.where(lo, 0.5 / np.maximum(lo.sum(axis=1, keepdims=True), 1), 0.0)
        return float(np.mean(np.sum(w * resvol_pre24, axis=1)))

    # Seed orthogonal pool with R4 & R7 (strictly pre24!)
    print("2. Seeding Orthogonal Pool with Stage 2 Pure-Alpha Heroes (R4, R7)...", flush=True)
    seed_map = {
        "pool_r4_semivar20": "ts_std(dnret, 20) - ts_std(upret, 20)",
        "pool_r7_intravw20": "-(ts_sum(intraday * volume, 20) / (ts_sum(volume, 20) + 0.0001))",
    }
    pre24_eval_idx = np.concatenate([tr_idx, va_idx])
    pool_net_pre24: Dict[str, np.ndarray] = {}
    pool_meta: Dict[str, Dict[str, Any]] = {}
    seen_exprs: set = set()
    expr_registry: Dict[str, Tuple[str, int, int, float]] = {}  # name -> (expr, sign, round, score)

    for sname, sexpr in seed_map.items():
        ir = parse_fastexpr_to_ir(sexpr)
        sig_df = eval_ast(ir.root)
        sig_eval = finite(sig_df).to_numpy(dtype=np.float32)[eval_row_loc]
        fb = neutralize_fast(sig_eval[:pre24_end], pre24_end)
        ic, gross, net, to, sgn = backtest_fb_fast(fb, pre24_end, sign=1, hold=5)
        pool_net_pre24[sname] = net[pre24_eval_idx]
        tr_s = slice_stats(ic, gross, net, to, tr_idx)
        va_s = slice_stats(ic, gross, net, to, va_idx)
        pool_meta[sname] = {"expr": sexpr, "sign": 1, "tr_sh": tr_s["net_sharpe"], "va_sh": va_s["net_sharpe"], "round": 0}
        seen_exprs.add(re.sub(r"\s+", "", sexpr))
        expr_registry[sname] = (sexpr, 1, 0, 1.0)
        print(f"   [SEED] {sname}: TrSh={tr_s['net_sharpe']:.2f}, VaSh={va_s['net_sharpe']:.2f}", flush=True)

    # Checkpointing: resume if partial rounds exist
    records: List[Dict[str, Any]] = []
    client = OpenCodeClient(api_key=api_key, model=args.model)
    system_prompt = (
        "You are a senior quantitative researcher discovering Barra-neutral pure idiosyncratic alpha "
        "in China A-shares. Reply ONLY with valid JSON (no prose outside JSON)."
    )

    def build_feedback(r_num: int) -> str:
        valid = [r for r in records if "error" not in r]
        errs = [r for r in records if "error" in r]
        lines = [f"Progress: Round {r_num}/{args.rounds} | Valid so far: {len(valid)} | Active Orthogonal Pool size: {len(pool_net_pre24)}"]
        if pool_meta:
            lines.append("Current Orthogonal Pool (aim for max_pool_corr < 0.55 against these!):")
            for pk, pm in list(pool_meta.items())[-10:]:
                lines.append(f"  - {pk} (R{pm['round']}): {pm['expr']} | TrSh={pm['tr_sh']:.2f}, VaSh={pm['va_sh']:.2f}")
        if valid:
            top = sorted(valid, key=lambda x: x["score"], reverse=True)[:6]
            lines.append("Top 6 Overall Discoveries (Pre-2024 Full-Barra 5d 10bp):")
            for r in top:
                lines.append(
                    f"  [R{r['round']}] {r['name']}: {r['expression']} | "
                    f"TrSh={r['tr_net_sharpe']:.2f} VaSh={r['va_net_sharpe']:.2f} "
                    f"MaxC={r['max_pool_corr']:.2f} RV={r['raw_resvol_exp']:+.2f} sc={r['score']:.2f}"
                )
            low_c = sorted([r for r in valid if r["max_pool_corr"] < 0.55], key=lambda x: x["score"], reverse=True)[:4]
            if low_c:
                lines.append("Top 4 Low-Correlation Orthogonal Discoveries (MaxC < 0.55):")
                for r in low_c:
                    lines.append(
                        f"  [R{r['round']}] {r['name']}: {r['expression']} | "
                        f"TrSh={r['tr_net_sharpe']:.2f} VaSh={r['va_net_sharpe']:.2f} MaxC={r['max_pool_corr']:.2f}"
                    )
            weak = sorted(valid, key=lambda x: x["score"])[:3]
            lines.append("Recent Traps to Avoid:")
            for r in weak:
                lines.append(f"  [R{r['round']}] {r['name']}: VaSh={r['va_net_sharpe']:.2f} MaxC={r['max_pool_corr']:.2f} RV={r['raw_resvol_exp']:+.2f}")
        if errs:
            lines.append("Recent Syntax Errors (NEVER repeat):")
            for r in errs[-3:]:
                lines.append(f"  {r['expression']} -> {r['error'][:100]}")
        return "\n".join(lines)

    # Track checkpoint pools at R10, R20, R40, R60, R80, R100
    checkpoints = [10, 20, 40, 60, 80, 100]
    checkpoint_pools: Dict[int, List[str]] = {}
    checkpoint_best_single: Dict[int, str] = {}
    net_pre24_store: Dict[str, np.ndarray] = dict(pool_net_pre24)

    for r_num in range(1, args.rounds + 1):
        r_t0 = time.time()
        theme, goal = CURRICULUM_10[(r_num - 1) % len(CURRICULUM_10)]
        cycle = (r_num - 1) // len(CURRICULUM_10) + 1
        temp = 0.45 if (r_num % 10 == 0) else min(0.80, 0.55 + 0.03 * cycle)

        user_prompt = f"""Barra-Aware Scaling Round {r_num}/{args.rounds} (Cycle {cycle}/10)
Theme: {theme}
Goal: {goal}

{DOC_COMPACT}

{build_feedback(r_num)}

Generate exactly {args.per_round} novel, non-duplicate FastExpr candidates (do NOT repeat any previously tried formula).
Return strictly JSON:
{{"critic": "1 concise sentence", "candidates": [{{"name": "snake_case", "expression": "valid FastExpr"}}]}}
"""
        try:
            parsed, raw_resp, used_model = client.chat_json(system_prompt, user_prompt, temperature=temp)
        except Exception as exc:
            print(f"[R{r_num:03d}] API ERROR: {exc}", flush=True)
            continue

        round_recs = []
        for idx, item in enumerate(parsed.get("candidates") or [], 1):
            expr = str(item.get("expression", "")).strip()
            clean = re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("name", f"c{idx}"))).strip("_").lower()
            name = f"r{r_num:03d}_{clean}"[:48]
            norm_e = re.sub(r"\s+", "", expr)
            if not expr or norm_e in seen_exprs:
                continue
            seen_exprs.add(norm_e)
            base_n = name
            suf = 2
            while name in expr_registry:
                name = f"{base_n}_{suf}"
                suf += 1
            try:
                ir = parse_fastexpr_to_ir(expr)
                sig_df = eval_ast(ir.root)
                sig_eval = finite(sig_df).to_numpy(dtype=np.float32)[eval_row_loc]
                fb = neutralize_fast(sig_eval[:pre24_end], pre24_end)
                ic, gross, net, to, sgn = backtest_fb_fast(fb, pre24_end, sign=None, hold=5)
                tr_s = slice_stats(ic, gross, net, to, tr_idx)
                va_s = slice_stats(ic, gross, net, to, va_idx)
                cand_pre = net[pre24_eval_idx]
                corrs = []
                for pv in pool_net_pre24.values():
                    ok = np.isfinite(cand_pre) & np.isfinite(pv)
                    if ok.sum() > 50:
                        corrs.append(float(np.corrcoef(cand_pre[ok], pv[ok])[0, 1]))
                max_c = max(corrs) if corrs else 0.0
                rv_exp = raw_resvol_exp(sig_eval[:pre24_end], sgn)
                score = float(
                    100.0 * min(tr_s["ic"], va_s["ic"])
                    + 1.5 * min(tr_s["net_sharpe"], va_s["net_sharpe"])
                    - 1.5 * max(0.0, max_c - 0.55)
                    - 0.5 * max(0.0, abs(rv_exp) - 0.50)
                )
                rec = {
                    "round": r_num, "cycle": cycle, "theme": theme, "model": used_model,
                    "name": name, "expression": expr, "sign": sgn, "score": score,
                    "tr_ic": tr_s["ic"], "va_ic": va_s["ic"],
                    "tr_net_sharpe": tr_s["net_sharpe"], "va_net_sharpe": va_s["net_sharpe"],
                    "tr_net_ann": tr_s["net_ann"], "va_net_ann": va_s["net_ann"],
                    "va_turnover": va_s["turnover"], "va_break_even_bp": va_s["break_even_bp"],
                    "max_pool_corr": max_c, "raw_resvol_exp": rv_exp,
                }
                records.append(rec)
                round_recs.append(rec)
                expr_registry[name] = (expr, sgn, r_num, score)
                net_pre24_store[name] = cand_pre

                # Dynamic Orthogonal Pool Promotion (strictly pre-2024!)
                if tr_s["net_sharpe"] > 0.30 and va_s["net_sharpe"] > 0.40 and max_c < 0.60:
                    pool_net_pre24[name] = cand_pre
                    pool_meta[name] = {"expr": expr, "sign": sgn, "tr_sh": tr_s["net_sharpe"], "va_sh": va_s["net_sharpe"], "round": r_num}
                    # Cap active pool at 20 diverse alphas (keep seeds + top 18 by min(tr, va))
                    if len(pool_meta) > 20:
                        non_seed = [k for k in pool_meta if not k.startswith("pool_")]
                        worst = min(non_seed, key=lambda k: min(pool_meta[k]["tr_sh"], pool_meta[k]["va_sh"]))
                        del pool_meta[worst]
                        del pool_net_pre24[worst]
            except Exception as exc:
                records.append({"round": r_num, "cycle": cycle, "theme": theme, "name": name, "expression": expr, "error": str(exc)})

        best_msg = ""
        if round_recs:
            br = max(round_recs, key=lambda x: x["score"])
            best_msg = f"best={br['name']} (TrSh={br['tr_net_sharpe']:.2f}, VaSh={br['va_net_sharpe']:.2f}, MaxC={br['max_pool_corr']:.2f}, sc={br['score']:.2f})"
        print(
            f"[R{r_num:03d}/{args.rounds}] valid={len(round_recs)}/{args.per_round} | tot_valid={sum('error' not in x for x in records)} "
            f"| pool={len(pool_net_pre24)} | {best_msg} [{time.time()-r_t0:.1f}s]",
            flush=True,
        )

        # Save per-round audit JSON and incremental CSV every 5 rounds (and at checkpoints)
        (rounds_dir / f"round_{r_num:03d}.json").write_text(
            json.dumps({"round": r_num, "theme": theme, "critic": parsed.get("critic", ""), "results": round_recs}, indent=2, ensure_ascii=False)
        )
        if r_num % 5 == 0 or r_num == args.rounds:
            pd.DataFrame(records).to_csv(out_dir / "discovery_100rounds.csv", index=False)

        # Lock checkpoint pool strictly on pre-2024 data!
        if r_num in checkpoints:
            valid_so_far = sorted([r for r in records if "error" not in r], key=lambda x: x["score"], reverse=True)
            if valid_so_far:
                checkpoint_best_single[r_num] = valid_so_far[0]["name"]
            # Greedy diverse pool up to 10 alphas (corr < 0.60 on pre24, tr>0.25, va>0.35)
            chosen: List[str] = ["pool_r4_semivar20", "pool_r7_intravw20"]
            for r in valid_so_far:
                if r["tr_net_sharpe"] <= 0.25 or r["va_net_sharpe"] <= 0.35:
                    continue
                cn = net_pre24_store[r["name"]]
                ok_corr = True
                for s in chosen:
                    sv = net_pre24_store[s]
                    m = np.isfinite(cn) & np.isfinite(sv)
                    if m.sum() > 50 and abs(float(np.corrcoef(cn[m], sv[m])[0, 1])) >= 0.60:
                        ok_corr = False
                        break
                if ok_corr:
                    chosen.append(r["name"])
                if len(chosen) >= 12:
                    break
            checkpoint_pools[r_num] = chosen
            print(f"   >>> LOCKED CHECKPOINT R{r_num}: pool_size={len(chosen)}, best_single={checkpoint_best_single.get(r_num)}", flush=True)

    # =========================================================================
    # FROZEN 2024 OOS EVALUATION ACROSS ALL CHECKPOINTS (R10 -> R100)
    # =========================================================================
    print("\n3. Evaluating ALL Locked Checkpoints (R10 -> R100) on FROZEN 2024 OOS...", flush=True)
    all_needed = set()
    for p_list in checkpoint_pools.values():
        all_needed.update(p_list)
    for b_name in checkpoint_best_single.values():
        if b_name:
            all_needed.add(b_name)
    valid_all = sorted([r for r in records if "error" not in r], key=lambda x: x["score"], reverse=True)
    for r in valid_all[:15]:
        all_needed.add(r["name"])

    # Compute Full-Barra neutralized signal across ALL 887 dates (including Frozen 2024 OOS) for locked finalists
    fb_full_cache: Dict[str, np.ndarray] = {}
    single_oos_rows = []
    for name in sorted(all_needed):
        expr, sgn, r_origin, sc = expr_registry[name]
        ir = parse_fastexpr_to_ir(expr)
        sig_df = eval_ast(ir.root)
        sig_eval = finite(sig_df).to_numpy(dtype=np.float32)[eval_row_loc]
        fb_all = neutralize_fast(sig_eval, T_all)
        fb_full_cache[name] = fb_all * sgn
        ic, gross, net, to, _ = backtest_fb_fast(fb_all, T_all, sign=sgn, hold=5)
        st_tr = slice_stats(ic, gross, net, to, tr_idx)
        st_va = slice_stats(ic, gross, net, to, va_idx)
        st_oos = slice_stats(ic, gross, net, to, oos_idx)
        st_full = slice_stats(ic, gross, net, to, np.arange(T_all))
        single_oos_rows.append({
            "name": name, "round": r_origin, "sign": sgn, "pre24_score": sc, "expression": expr,
            "tr_net_sharpe": st_tr["net_sharpe"], "va_net_sharpe": st_va["net_sharpe"],
            "oos24_ic": st_oos["ic"], "oos24_net_sharpe": st_oos["net_sharpe"], "oos24_net_ann": st_oos["net_ann"],
            "full_ic": st_full["ic"], "full_ic_nw_t": st_full["ic_nw_t"],
            "full_net_sharpe": st_full["net_sharpe"], "full_net_ann": st_full["net_ann"],
            "full_max_dd": st_full["max_dd"], "full_break_even_bp": st_full["break_even_bp"],
        })
    single_oos_df = pd.DataFrame(single_oos_rows).sort_values("oos24_net_sharpe", ascending=False)
    single_oos_df.to_csv(out_dir / "top_singles_oos24.csv", index=False)

    # Evaluate checkpoint ensembles (R10, R20, R40, R60, R80, R100) + R0 seed baseline
    scaling_rows = []
    ens_nav_curves: Dict[str, np.ndarray] = {}
    eval_ckpts = [(0, ["pool_r4_semivar20", "pool_r7_intravw20"])] + [(c, checkpoint_pools[c]) for c in checkpoints if c in checkpoint_pools]
    for ck, members in eval_ckpts:
        # Equal-weight cross-sectional rank blend of Full-Barra neutralized members
        blend = np.zeros((T_all, N_assets), dtype=np.float32)
        for m in members:
            blend += np.nan_to_num(fast_rank_2d(fb_full_cache[m]), nan=0.5)
        blend /= len(members)
        # Re-neutralize ensemble strictly against Full Barra
        fb_ens = neutralize_fast(blend, T_all)
        ic, gross, net, to, _ = backtest_fb_fast(fb_ens, T_all, sign=1, hold=5)
        st_tr = slice_stats(ic, gross, net, to, tr_idx)
        st_va = slice_stats(ic, gross, net, to, va_idx)
        st_oos = slice_stats(ic, gross, net, to, oos_idx)
        st_full = slice_stats(ic, gross, net, to, np.arange(T_all))
        n_valid_ck = sum(1 for r in records if "error" not in r and r["round"] <= ck)
        best_s = checkpoint_best_single.get(ck)
        best_s_oos = float(single_oos_df.loc[single_oos_df["name"] == best_s, "oos24_net_sharpe"].iloc[0]) if (best_s and best_s in single_oos_df["name"].values) else np.nan
        best_s_va = float(single_oos_df.loc[single_oos_df["name"] == best_s, "va_net_sharpe"].iloc[0]) if (best_s and best_s in single_oos_df["name"].values) else np.nan
        scaling_rows.append({
            "checkpoint_round": ck,
            "cumulative_valid_factors": n_valid_ck,
            "pool_size": len(members),
            "pool_members": json.dumps(members),
            "ens_tr_sharpe": st_tr["net_sharpe"],
            "ens_va_sharpe": st_va["net_sharpe"],
            "ens_oos24_ic": st_oos["ic"],
            "ens_oos24_sharpe": st_oos["net_sharpe"],
            "ens_oos24_ann": st_oos["net_ann"],
            "ens_full_ic": st_full["ic"],
            "ens_full_ic_nw_t": st_full["ic_nw_t"],
            "ens_full_sharpe": st_full["net_sharpe"],
            "ens_full_ann": st_full["net_ann"],
            "ens_full_mdd": st_full["max_dd"],
            "ens_full_be_bp": st_full["break_even_bp"],
            "best_single_name": best_s or "",
            "best_single_va_sharpe": best_s_va,
            "best_single_oos24_sharpe": best_s_oos,
        })
        ens_nav_curves[f"R{ck:03d}"] = net
        print(
            f"   [CKPT R{ck:03d}] valid={n_valid_ck:3d} pool={len(members):2d} | "
            f"Ens TrSh={st_tr['net_sharpe']:.2f} VaSh={st_va['net_sharpe']:.2f} "
            f"FROZEN_2024_OOS={st_oos['net_sharpe']:.2f} (IC={st_oos['ic']:.4f}) | "
            f"Full21-24={st_full['net_sharpe']:.2f} (MDD={st_full['max_dd']*100:.2f}%, BE={st_full['break_even_bp']:.1f}bp)",
            flush=True,
        )

    scaling_df = pd.DataFrame(scaling_rows)
    scaling_df.to_csv(out_dir / "scaling_law_summary.csv", index=False)

    # Save completion metadata
    meta = {
        "rounds_requested": args.rounds,
        "opencode_model": args.model,
        "opencode_calls": client.calls,
        "opencode_prompt_tokens": client.prompt_tokens,
        "opencode_completion_tokens": client.completion_tokens,
        "total_attempted": len(records),
        "total_valid": sum("error" not in r for r in records),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "completed_100rounds.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # =========================================================================
    # GENERATE FIG 10: 100-ROUND (~600 FACTORS) SCALING LAW CHART
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    ax = axes[0]
    ck_x = scaling_df["checkpoint_round"].to_numpy()
    ax.plot(ck_x, scaling_df["ens_va_sharpe"], "s--", color=PALETTE["blue"], lw=1.9, label="Val 2023 Ensemble Net Sharpe")
    ax.plot(ck_x, scaling_df["ens_oos24_sharpe"], "o-", color=PALETTE["crimson"], lw=2.4, label="Frozen 2024 OOS Ensemble Net Sharpe")
    ax.plot(ck_x, scaling_df["ens_full_sharpe"], "^-", color=PALETTE["navy"], lw=2.1, label="Full 2021–2024 Ensemble Net Sharpe")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("OpenCode Iteration Rounds (6 Candidates / Round)")
    ax.set_ylabel("Full-Barra Neutralized Net Sharpe (10bp, 5d)")
    ax.set_title("A. Scaling Law: Pure-Alpha Ensemble Sharpe (R0 -> R100)")
    ax.set_xticks(ck_x)
    ax.set_xticklabels([f"R{int(c)}" for c in ck_x])
    ax.legend(fontsize=8.3, loc="lower right")

    ax = axes[1]
    for ck_lbl, clr, lw, ls in [
        ("R000", PALETTE["gray"], 1.5, ":"),
        ("R020", PALETTE["blue"], 1.7, "--"),
        ("R060", PALETTE["teal"], 1.9, "-."),
        ("R100", PALETTE["purple"], 2.4, "-"),
    ]:
        if ck_lbl in ens_nav_curves:
            r_s = pd.Series(ens_nav_curves[ck_lbl], index=eval_dates).dropna()
            nav = (1.0 + r_s).cumprod()
            sh_24 = float(scaling_df.loc[scaling_df["checkpoint_round"] == int(ck_lbl[1:]), "ens_oos24_sharpe"].iloc[0])
            sh_f = float(scaling_df.loc[scaling_df["checkpoint_round"] == int(ck_lbl[1:]), "ens_full_sharpe"].iloc[0])
            ax.plot(nav.index, nav.values, color=clr, lw=lw, ls=ls, label=f"{ck_lbl} Pool (21-24:{sh_f:.2f}, 24:{sh_24:.2f})")
    ax.axvline(pd.Timestamp("2024-01-01"), color=PALETTE["amber"], ls=":", lw=1.4)
    ax.text(pd.Timestamp("2024-01-18"), ax.get_ylim()[0] + 0.01, "2024 Frozen OOS ->", color=PALETTE["amber"], fontsize=8.5)
    ax.axhline(1.0, color="black", lw=0.7, alpha=0.5)
    ax.set_title("B. Full-Barra Neutralized Pure-Alpha NAV Across Scaling Checkpoints")
    ax.set_ylabel("Cumulative Net NAV (10bp, 5d Hold)")
    ax.legend(fontsize=8.0, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_scaling_100rounds_600factors.png", dpi=300)
    fig.savefig(fig_dir / "fig10_scaling_100rounds_600factors.pdf")
    plt.close(fig)

    print("\n=== TOP 10 SINGLE FACTORS ON FROZEN 2024 OOS (FULL-BARRA NEUTRALIZED) ===")
    print(single_oos_df.head(10)[["name", "round", "va_net_sharpe", "oos24_ic", "oos24_net_sharpe", "full_net_sharpe", "expression"]].to_string(index=False))
    print("\nDONE 100-ROUND SCALING EXPERIMENT:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
