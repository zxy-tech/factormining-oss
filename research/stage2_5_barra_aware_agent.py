"""Stage 2.5: Barra-Aware OpenCode Agent — 5 Targeted Pure-Alpha Rounds.

Upgrades the naive 10-round agent by embedding FULL Barra (6 Styles + 31 Shenwan Industries)
neutralization directly inside the reward function & Critic feedback loop, plus adding
microstructure features (vwap_dev, turn, upper_shadow, lower_shadow, shadow_asym) and
within-industry ranking (ind_rank).

Strict anti-leakage protocol on daily_data.parquet (5,316 A-shares, ST/Suspend filtered):
- Train: 2021-05-06 .. 2022-12-23 (sign determination)
- Val:   2023-01-03 .. 2023-12-22 (Barra-Aware selection & ensemble lock)
- Frozen OOS: 2024-01-02 .. 2024-12-26 (239 trading days, untouched until lock)
"""

from __future__ import annotations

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

DATA_ROOT = Path(os.environ.get("FACTORMINING_MULTIFACTOR_DIR", str(Path.home() / ".factormining" / "multifactor-data")))
OUT_ROOT = Path(os.environ.get("FACTORMINING_OUTPUTS_DIR", str(REPO_ROOT / "outputs")))
STAGE25_DIR = OUT_ROOT / "stage2_5_barra_agent"
FIG_DIR = STAGE25_DIR / "figures"

STYLE_NAMES = ["Size", "NLSize", "Beta", "Momentum", "ResVol", "Liquidity"]

BARRA_AGENT_DOC = """
Available fields (all strictly causal as of day t close, ST/suspended stocks filtered):
- open, high, low, close, volume, amount: daily OHLCV (close is HFQ-adjusted for returns)
- ret: daily HFQ return
- upret: max(ret, 0), dnret: min(ret, 0), abret: abs(ret)
- intraday: close_raw / open_raw - 1
- gap: overnight gap return
- range: (high - low) / close_raw
- clv: (2*close_raw - high - low) / (high - low)
- vwap_dev: close_raw / (amount / volume) - 1   [NEW: close vs daily VWAP deviation!]
- turn: amount / float_cap                      [NEW: daily turnover rate!]
- upper_shadow: (high - max(open, close)) / close_raw  [NEW]
- lower_shadow: (min(open, close) - low) / close_raw   [NEW]
- shadow_asym: lower_shadow - upper_shadow             [NEW]

Available operators (EXACT syntax only!):
- Arithmetic: +, -, *, /, unary -
- Unary math: abs(x), log(x)
- Cross-sectional: rank(x), zscore(x), ind_rank(x) [NEW: within-Shenwan-L1-industry cross-sectional rank!]
- Time-series (n MUST be integer in [2, 80]):
  ts_delay(x, n), ts_delta(x, n), ts_mean(x, n), ts_std(x, n),
  ts_sum(x, n), ts_min(x, n), ts_max(x, n), ts_corr(x, y, n)

CRITICAL BARRA-AWARE OBJECTIVE:
1. Every candidate is FULL-BARRA NEUTRALIZED (6 styles: Size, NLSize, Beta, Momentum, ResVol, Liquidity + 31 Shenwan Industries) BEFORE backtesting at 5-day staggered holding with 10bp one-way cost!
2. Do NOT use raw low-volatility (like -ts_std(ret, 20)) or raw low-turnover (-ts_mean(turn, 20)): Barra neutralization strips 100% of ResVol and Liquidity!
3. Instead, target PURE IDIOSYNCRATIC MICROSTRUCTURE ALPHA orthogonal to Barra styles:
   - VWAP deviation persistence/reversal, volume/turnover-weighted VWAP or intraday pressure
   - Within-industry relative strength / industry-relative reversal using ind_rank(...)
   - Shadow asymmetry, semi-variance skew, overnight vs intraday auction divergence
   - Abnormal turnover spikes conditioned on return sign (smart money vs retail chase)
4. Keep turnover moderate (use 10-40d smoothing windows) so Full-Barra Neutralized Net Sharpe at 10bp cost is strongly POSITIVE!
5. Avoid duplicating existing pure-alpha pool factors (R4 SemiVarGap, R7 IntraVW-Rev) — aim for low correlation (< 0.55) with the pool!
"""

BARRA_ROUNDS = [
    (
        1,
        "VWAP Deviation & Intraday Auction Pressure",
        "Exploit vwap_dev (close vs daily VWAP), turnover-weighted vwap_dev, and intraday vs vwap_dev divergence over 10-40d windows for pure idiosyncratic alpha.",
    ),
    (
        2,
        "Within-Industry Relative Reversal & Lead-Lag (ind_rank)",
        "Use ind_rank(...) to construct industry-relative return, intraday, vwap_dev, and turnover-conditioned signals that are naturally industry-neutral and low-ResVol.",
    ),
    (
        3,
        "Candle Shadow Asymmetry & Return Skew Microstructure",
        "Combine upper_shadow, lower_shadow, shadow_asym, clv, and upret/dnret asymmetry (conditioned on turn or vwap_dev) to capture buying/selling pressure orthogonal to Barra styles.",
    ),
    (
        4,
        "Abnormal Turnover-Return Divergence & Smart Money Flow",
        "Use relative turnover shocks (turn / (ts_mean(turn, 20) + 0.0001)), ts_corr(ret/intraday/vwap_dev, turn, n), and signed turnover-weighted flows to detect retail exhaustion vs institutional accumulation.",
    ),
    (
        5,
        "Orthogonal Pure-Alpha Synthesis & Low-Turnover Refinement",
        "Synthesize 6 flagship, low-turnover, Barra-orthogonal composite FastExprs combining the highest Full-Barra Net Sharpe and lowest-correlation primitives from Rounds B1-B4.",
    ),
]


def finite(df: pd.DataFrame) -> pd.DataFrame:
    return df.where(np.isfinite(df))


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
    return float((nav / nav.cummax() - 1.0).min()) if len(nav) > 0 else np.nan


def winsorize_zscore(df: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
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
            v = np.clip(v, med - 3.0 * 1.4826 * mad, med + 3.0 * 1.4826 * mad)
        sd = v.std()
        if sd > 1e-12:
            out[t, good] = (v - v.mean()) / sd
    return pd.DataFrame(out, index=df.index, columns=df.columns, dtype="float32")


def ortho_cross_section(target: pd.DataFrame, controls: List[pd.DataFrame], eligible: pd.DataFrame) -> pd.DataFrame:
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

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.55):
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
                    "max_tokens": 1800,
                }
                if "deepseek" in model.lower():
                    payload["thinking"] = {"type": "disabled"}
                try:
                    r = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=60)
                    if r.status_code != 200:
                        last_err = f"HTTP {r.status_code}: {r.text[:250]}"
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


def save_fig(fig: plt.Figure, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def main():
    STAGE25_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENCODE_API_KEY required")
    client = OpenCodeClient(api_key=api_key)

    t0 = time.time()
    print("1. Loading daily_data.parquet + closepricehfq.parquet & building microstructure + Barra panel...", flush=True)
    hfq_close = pd.read_parquet(DATA_ROOT / "closepricehfq.parquet")
    daily = pd.read_parquet(DATA_ROOT / "daily_data.parquet").sort_index()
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
        (is_st == 0)
        & (is_suspend == 0)
        & (volume > 0)
        & (amount > 0)
        & (raw_close > 0)
        & (raw_open > 0)
        & (close_hfq > 0)
        & (float_cap > 0)
        & l1_indus.notna()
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

    # Build 6 Barra styles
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

    eval_dates = dates[dates >= "2021-05-01"][:-3]
    tr_dates = eval_dates[eval_dates < "2023-01-01"][:-5]
    va_dates = eval_dates[(eval_dates >= "2023-01-01") & (eval_dates < "2024-01-01")][:-5]
    oos_dates = eval_dates[eval_dates >= "2024-01-01"]
    print(f"   Splits: train={len(tr_dates)}d, val={len(va_dates)}d, FROZEN_OOS_2024={len(oos_dates)}d", flush=True)

    # Precompute fast daily Full-Barra projection operators (X_t, P_t = (X_t'X_t + 1e-5 I)^-1 X_t')
    indus_codes = sorted(l1_indus.stack().unique().tolist())
    indus_to_idx = {c: i for i, c in enumerate(indus_codes)}
    n_indus = len(indus_codes)
    style_arrays = [s.loc[eval_dates].to_numpy(dtype="float64") for s in [S_size, S_nlsize, S_beta, S_mom, S_resvol, S_liq]]
    ind_arr = l1_indus.loc[eval_dates].to_numpy(dtype="float64")
    elig_arr = eligible.loc[eval_dates].to_numpy(dtype="bool")
    T, N = elig_arr.shape

    ind_idx_mat = np.full((T, N), -1, dtype="int32")
    for c, idx in indus_to_idx.items():
        ind_idx_mat[ind_arr == c] = idx

    # Also build industry index for full dates for fast ind_rank(x)
    ind_full = l1_indus.to_numpy(dtype="float64")
    ind_full_idx = np.full(ind_full.shape, -1, dtype="int32")
    for c, idx in indus_to_idx.items():
        ind_full_idx[ind_full == c] = idx

    def ind_rank_df(df: pd.DataFrame) -> pd.DataFrame:
        arr = finite(df).to_numpy(dtype="float64")
        out = np.full_like(arr, np.nan)
        for t in range(arr.shape[0]):
            row = arr[t]
            inds = ind_full_idx[t]
            good_t = np.isfinite(row) & (inds >= 0)
            if good_t.sum() < 50:
                continue
            # Vectorized within-industry percentile rank via pandas groupby on 1D array
            s = pd.Series(row[good_t])
            g = inds[good_t]
            rk = s.groupby(g).rank(pct=True).to_numpy()
            out[t, good_t] = rk
        return pd.DataFrame(out, index=df.index, columns=df.columns, dtype="float32")

    # Precompute Barra good masks & projection matrices per day
    barra_proj = []
    for t in range(T):
        good = elig_arr[t] & (ind_idx_mat[t] >= 0)
        for sa in style_arrays:
            good &= np.isfinite(sa[t])
        if good.sum() < 100:
            barra_proj.append(None)
            continue
        X_st = np.column_stack([sa[t, good] for sa in style_arrays])
        X_ind = np.zeros((good.sum(), n_indus), dtype="float64")
        X_ind[np.arange(good.sum()), ind_idx_mat[t, good]] = 1.0
        X = np.hstack([X_st, X_ind])
        P = np.linalg.solve(X.T @ X + np.eye(X.shape[1]) * 1e-5, X.T)
        barra_proj.append((good, X, P))

    def full_barra_neutralize(sig_df: pd.DataFrame) -> pd.DataFrame:
        s_arr = finite(sig_df).loc[eval_dates].to_numpy(dtype="float64")
        out = np.full_like(s_arr, np.nan)
        for t in range(T):
            item = barra_proj[t]
            if item is None:
                continue
            good_base, X, P = item
            row = s_arr[t]
            ok = good_base & np.isfinite(row)
            if ok.sum() < 100:
                continue
            if ok.sum() == good_base.sum():
                yy = row[good_base]
                rk = pd.Series(yy).rank(method="average").to_numpy()
                yy = (rk - rk.mean()) / (rk.std() + 1e-12)
                res = yy - X @ (P @ yy)
                sd = res.std()
                if sd > 1e-12:
                    out[t, good_base] = (res - res.mean()) / sd
            else:
                yy = row[ok]
                rk = pd.Series(yy).rank(method="average").to_numpy()
                yy = (rk - rk.mean()) / (rk.std() + 1e-12)
                sub_mask = np.isfinite(row[good_base])
                Xs = X[sub_mask]
                coef = np.linalg.solve(Xs.T @ Xs + np.eye(Xs.shape[1]) * 1e-5, Xs.T @ yy)
                res = yy - Xs @ coef
                sd = res.std()
                if sd > 1e-12:
                    out[t, ok] = (res - res.mean()) / sd
        return pd.DataFrame(out, index=eval_dates, columns=assets, dtype="float32")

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
            return rank(a)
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

    y_eval = y1.loc[eval_dates]
    e_eval = eligible.loc[eval_dates]

    def backtest_full_barra(sig_raw: pd.DataFrame, sign: Optional[int] = None, hold: int = 5):
        fb = full_barra_neutralize(sig_raw)
        x = finite(fb).where(e_eval)
        pair = x.notna() & y_eval.notna()
        raw_ic = row_corr(panel_rank(x.where(pair)), panel_rank(y_eval.where(pair))).where(pair.sum(axis=1) >= 50)
        if sign is None:
            tr_m = float(raw_ic.loc[tr_dates].mean())
            if not np.isfinite(tr_m):
                raise ValueError("Full-Barra Train IC is NaN")
            sign = 1 if tr_m >= 0 else -1
        r = panel_rank(x * sign)
        hi, lo = r.ge(0.8), r.le(0.2)
        w = (
            hi.div(hi.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
            - lo.div(lo.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
        ).fillna(0.0).astype("float32")
        if hold > 1:
            w = w.rolling(hold, min_periods=hold).mean().fillna(0.0).astype("float32")
        to = w.diff().abs().sum(axis=1)
        to.iloc[0] = w.iloc[0].abs().sum()
        gross = (w * y_eval.fillna(0.0)).sum(axis=1).where(raw_ic.notna())
        net = gross - 0.001 * to
        df = pd.DataFrame({"ic": raw_ic * sign, "gross": gross, "net": net, "turnover": to})

        # Compute raw style exposures for Critic diagnostic
        rx = finite(sig_raw.loc[eval_dates]).where(e_eval) * sign
        rr = panel_rank(rx)
        rhi, rlo = rr.ge(0.8), rr.le(0.2)
        rw = (
            rhi.div(rhi.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
            - rlo.div(rlo.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
        ).fillna(0.0).to_numpy(dtype="float64")
        raw_exp = {}
        for si, sname in enumerate(STYLE_NAMES):
            sa = np.nan_to_num(style_arrays[si], nan=0.0)
            raw_exp[sname] = float(np.mean(np.sum(rw * sa, axis=1)))
        return df, fb * sign, sign, raw_exp

    def stats_slice(df: pd.DataFrame, idx) -> Dict[str, float]:
        sub = df.loc[idx]
        ic = sub["ic"].dropna()
        g = sub["gross"].dropna()
        n = sub["net"].dropna()
        to = sub["turnover"].dropna()
        g_ann = float(g.mean() * 252)
        n_ann = float(n.mean() * 252)
        n_sh = float(n.mean() / n.std() * np.sqrt(252)) if n.std() > 0 else np.nan
        to_m = float(to.mean())
        return {
            "ic": float(ic.mean()),
            "ic_nw_t": nw_tstat(ic),
            "gross_ann": g_ann,
            "net_ann": n_ann,
            "net_sharpe": n_sh,
            "max_dd": max_drawdown(n),
            "turnover": to_m,
            "break_even_bp": float(g.mean() / to_m * 1e4) if to_m > 0 else np.nan,
        }

    # Seed reference pool with Stage 2 baselines & pure-alpha heroes (strictly pre-2024 stats!)
    print("2. Computing Full-Barra Neutralized baselines & seeding Pure-Alpha Pool (R4, R7)...", flush=True)
    seed_exprs = {
        "ref_lowvol20": "-ts_std(ret, 20)",
        "ref_r11_flagship50": "rank(-(ts_std(ret, 10) + ts_std(ret, 60))) * rank(-(ts_sum(intraday * volume, 50) / (ts_sum(volume, 50) + 0.0001)))",
        "pool_r4_semivar20": "ts_std(dnret, 20) - ts_std(upret, 20)",
        "pool_r7_intravw20": "-(ts_sum(intraday * volume, 20) / (ts_sum(volume, 20) + 0.0001))",
    }
    pool_net_pre24: Dict[str, pd.Series] = {}
    ref_results: Dict[str, Dict[str, Any]] = {}
    fb_sig_cache: Dict[str, pd.DataFrame] = {}
    seen_exprs: set = set()

    for name, expr in seed_exprs.items():
        ir = parse_fastexpr_to_ir(expr)
        sig = eval_ast(ir.root)
        bt, fb_s, sgn, rexp = backtest_full_barra(sig, sign=1, hold=5)
        ref_results[name] = {
            "expr": expr, "sign": sgn, "bt": bt, "raw_exp": rexp,
            "tr": stats_slice(bt, tr_dates), "va": stats_slice(bt, va_dates), "oos": stats_slice(bt, oos_dates), "full": stats_slice(bt, eval_dates),
        }
        fb_sig_cache[name] = fb_s
        seen_exprs.add(re.sub(r"\s+", "", expr))
        if name.startswith("pool_"):
            pool_net_pre24[name] = bt.loc[tr_dates.union(va_dates), "net"]
        print(
            f"   [REF] {name:20s} | Pre24 Val FB-IC={ref_results[name]['va']['ic']:.4f} "
            f"Val FB-NetSh={ref_results[name]['va']['net_sharpe']:.2f} "
            f"ResVolExp={rexp['ResVol']:+.2f}",
            flush=True,
        )

    # 3. Run 5 Barra-Aware OpenCode Rounds (B1 - B5) strictly on Train/Val (2021-2023)!
    system_prompt = (
        "You are a senior quantitative researcher specializing in Barra-neutral pure idiosyncratic alpha "
        "in China A-shares. Reply ONLY with valid JSON (no prose outside JSON)."
    )
    records: List[Dict[str, Any]] = []
    bt_store: Dict[str, pd.DataFrame] = {}
    expr_store: Dict[str, Tuple[str, int]] = {}

    def build_barra_critic_feedback() -> str:
        valid = [r for r in records if "error" not in r]
        errs = [r for r in records if "error" in r]
        lines = [
            "Reference Full-Barra Neutralized (6 Styles + 31 Industries, 5d hold, 10bp) Benchmarks (Train 21-22 / Val 23):",
            f"- ref_lowvol20: TrNetSh={ref_results['ref_lowvol20']['tr']['net_sharpe']:.2f}, VaNetSh={ref_results['ref_lowvol20']['va']['net_sharpe']:.2f} (ResVol={ref_results['ref_lowvol20']['raw_exp']['ResVol']:+.2f} -> WIPED OUT by Barra!)",
            f"- ref_r11_flagship50: TrNetSh={ref_results['ref_r11_flagship50']['tr']['net_sharpe']:.2f}, VaNetSh={ref_results['ref_r11_flagship50']['va']['net_sharpe']:.2f} (ResVol={ref_results['ref_r11_flagship50']['raw_exp']['ResVol']:+.2f} -> mostly style)",
            f"- pool_r4_semivar20: TrFBIC={ref_results['pool_r4_semivar20']['tr']['ic']:.4f}, VaFBIC={ref_results['pool_r4_semivar20']['va']['ic']:.4f}, TrNetSh={ref_results['pool_r4_semivar20']['tr']['net_sharpe']:.2f}, VaNetSh={ref_results['pool_r4_semivar20']['va']['net_sharpe']:.2f}",
            f"- pool_r7_intravw20: TrFBIC={ref_results['pool_r7_intravw20']['tr']['ic']:.4f}, VaFBIC={ref_results['pool_r7_intravw20']['va']['ic']:.4f}, TrNetSh={ref_results['pool_r7_intravw20']['tr']['net_sharpe']:.2f}, VaNetSh={ref_results['pool_r7_intravw20']['va']['net_sharpe']:.2f}",
        ]
        if valid:
            top = sorted(valid, key=lambda x: x["score"], reverse=True)[:8]
            lines.append("\nTop Barra-Aware Discoveries So Far (sorted by Pre-2024 Pure-Alpha Score):")
            for r in top:
                lines.append(
                    f"  [B{r['round']}] {r['name']}: {r['expression']} | "
                    f"TrFBIC={r['tr_ic']:.4f} VaFBIC={r['va_ic']:.4f} "
                    f"TrNetSh={r['tr_net_sharpe']:.2f} VaNetSh={r['va_net_sharpe']:.2f} "
                    f"VaTO={r['va_turnover']:.2f} MaxPoolCorr={r['max_pool_corr']:.2f} "
                    f"RawResVol={r['raw_resvol_exp']:+.2f} score={r['score']:.2f}"
                )
            weak = sorted(valid, key=lambda x: x["score"])[:3]
            lines.append("\nWeakest / High-Style-Leakage Candidates to Avoid:")
            for r in weak:
                lines.append(
                    f"  [B{r['round']}] {r['name']}: {r['expression']} | "
                    f"VaFBIC={r['va_ic']:.4f} VaNetSh={r['va_net_sharpe']:.2f} RawResVol={r['raw_resvol_exp']:+.2f} MaxCorr={r['max_pool_corr']:.2f}"
                )
        if errs:
            lines.append("\nRecent Errors (DO NOT repeat):")
            for r in errs[-5:]:
                lines.append(f"  [B{r['round']}] {r['name']}: {r['expression']} -> {r['error']}")
        return "\n".join(lines)

    for b_round, theme, goal in BARRA_ROUNDS:
        print(f"\n=== BARRA-AWARE ROUND B{b_round}/5: {theme} ===", flush=True)
        fb_txt = build_barra_critic_feedback()
        user_prompt = f"""Barra-Aware Iteration B{b_round} of 5
Theme: {theme}
Goal: {goal}

{BARRA_AGENT_DOC}

{fb_txt}

Propose exactly 6 diverse, non-duplicate FastExpr candidate alphas designed to MAXIMIZE Full-Barra Neutralized Net Sharpe (5-day hold, 10bp cost) with LOW correlation to the existing pool.
Return strictly JSON:
{{
  "critic_diagnosis": "2 concise sentences diagnosing what drives pure alpha vs Barra style leakage so far",
  "candidates": [
    {{"name": "short_snake_case", "hypothesis": "1 sentence rationale", "expression": "valid FastExpr"}}
  ]
}}
"""
        parsed, raw_resp, used_model = client.chat_json(system_prompt, user_prompt, temperature=0.55)
        diag_note = parsed.get("critic_diagnosis", "")
        print(f"OpenCode ({used_model}) Critic: {diag_note[:220]}", flush=True)

        round_recs = []
        for idx, item in enumerate(parsed.get("candidates") or [], 1):
            expr = str(item.get("expression", "")).strip()
            hyp = str(item.get("hypothesis", "")).strip()
            clean = re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("name", f"c{idx}"))).strip("_").lower()
            name = f"b{b_round}_{clean}"[:46]
            norm_e = re.sub(r"\s+", "", expr)
            if not expr or norm_e in seen_exprs:
                continue
            seen_exprs.add(norm_e)
            try:
                ir = parse_fastexpr_to_ir(expr)
                sig = eval_ast(ir.root)
                bt, fb_s, sgn, rexp = backtest_full_barra(sig, sign=None, hold=5)
                tr_s = stats_slice(bt, tr_dates)
                va_s = stats_slice(bt, va_dates)
                pre_net = bt.loc[tr_dates.union(va_dates), "net"]
                corrs = {pk: float(pre_net.corr(pv)) for pk, pv in pool_net_pre24.items()}
                max_c = max(corrs.values()) if corrs else 0.0
                corr_pen = max(0.0, max_c - 0.55) * 1.5
                style_pen = max(0.0, abs(rexp["ResVol"]) - 0.50) * 0.5
                score = float(100.0 * min(tr_s["ic"], va_s["ic"]) + 1.5 * min(tr_s["net_sharpe"], va_s["net_sharpe"]) - corr_pen - style_pen)

                rec = {
                    "round": b_round, "theme": theme, "model": used_model, "name": name,
                    "expression": expr, "hypothesis": hyp, "sign": sgn, "score": score,
                    "tr_ic": tr_s["ic"], "va_ic": va_s["ic"],
                    "tr_net_sharpe": tr_s["net_sharpe"], "va_net_sharpe": va_s["net_sharpe"],
                    "tr_net_ann": tr_s["net_ann"], "va_net_ann": va_s["net_ann"],
                    "va_turnover": va_s["turnover"], "va_break_even_bp": va_s["break_even_bp"],
                    "max_pool_corr": max_c,
                    "raw_beta_exp": rexp["Beta"], "raw_resvol_exp": rexp["ResVol"], "raw_liq_exp": rexp["Liquidity"],
                }
                records.append(rec)
                round_recs.append(rec)
                bt_store[name] = bt
                expr_store[name] = (expr, sgn)
                fb_sig_cache[name] = fb_s
                print(
                    f"  [OK] {name:34s} | FB-IC=({tr_s['ic']:.4f},{va_s['ic']:.4f}) "
                    f"FB-NetSh=({tr_s['net_sharpe']:.2f},{va_s['net_sharpe']:.2f}) "
                    f"MaxC={max_c:.2f} RV={rexp['ResVol']:+.2f} score={score:.2f}",
                    flush=True,
                )
            except Exception as exc:
                records.append({"round": b_round, "theme": theme, "name": name, "expression": expr, "error": str(exc)})
                print(f"  [ERR] {name}: {exc} | {expr}", flush=True)

        # Add best orthogonal winner of the round to pool_net_pre24 if strong
        if round_recs:
            best_r = max(round_recs, key=lambda x: x["score"])
            if best_r["va_net_sharpe"] > 0.5 and best_r["tr_net_sharpe"] > 0.3:
                pool_net_pre24[best_r["name"]] = bt_store[best_r["name"]].loc[tr_dates.union(va_dates), "net"]
            print(f"  -> B{b_round} WINNER: {best_r['name']} (Va FB-NetSh={best_r['va_net_sharpe']:.2f}, MaxC={best_r['max_pool_corr']:.2f})", flush=True)

        (STAGE25_DIR / f"round_b{b_round}.json").write_text(
            json.dumps({"round": b_round, "theme": theme, "critic_diagnosis": diag_note, "results": round_recs}, indent=2, ensure_ascii=False)
        )
        pd.DataFrame(records).to_csv(STAGE25_DIR / "barra_agent_discovery.csv", index=False)

    # 4. Pre-2024 Orthogonal Pure-Alpha Ensemble Selection & Lock (STRICTLY PRE-2024!)
    valid_recs = sorted([r for r in records if "error" not in r], key=lambda x: x["score"], reverse=True)
    selected_new: List[str] = []
    pre_idx = tr_dates.union(va_dates)
    for r in valid_recs:
        if r["tr_net_sharpe"] <= 0.2 or r["va_net_sharpe"] <= 0.4:
            continue
        cand_net = bt_store[r["name"]].loc[pre_idx, "net"]
        if all(abs(float(cand_net.corr(bt_store[s].loc[pre_idx, "net"]))) < 0.65 for s in selected_new):
            selected_new.append(r["name"])
        if len(selected_new) >= 5:
            break
    if not selected_new and valid_recs:
        selected_new = [r["name"] for r in valid_recs[:3]]

    # Build two frozen ensembles on Full-Barra Neutralized signals:
    # (1) BarraAgent_PureAlpha_TopNew: equal-weight blend of top diverse Barra-Aware discoveries
    # (2) BarraAgent_Full_PureAlpha_Pool: equal-weight blend of selected_new + R4 + R7
    ens_new_sig = sum(panel_rank(fb_sig_cache[n]) for n in selected_new) / len(selected_new)
    bt_ens_new, _, _, _ = backtest_full_barra(ens_new_sig, sign=1, hold=5)

    full_pool_members = list(dict.fromkeys(["pool_r4_semivar20", "pool_r7_intravw20", *selected_new]))
    ens_full_sig = sum(panel_rank(fb_sig_cache[n]) for n in full_pool_members) / len(full_pool_members)
    bt_ens_full, _, _, _ = backtest_full_barra(ens_full_sig, sign=1, hold=5)

    lock = {
        "selected_barra_agent_alphas": selected_new,
        "full_pure_alpha_pool_members": full_pool_members,
        "opencode_calls": client.calls,
        "opencode_prompt_tokens": client.prompt_tokens,
        "opencode_completion_tokens": client.completion_tokens,
        "splits": {"train": [str(tr_dates.min().date()), str(tr_dates.max().date())], "val": [str(va_dates.min().date()), str(va_dates.max().date())], "frozen_oos_2024": [str(oos_dates.min().date()), str(oos_dates.max().date())]},
    }
    (STAGE25_DIR / "selection_lock_barra_aware.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False))

    # 5. Evaluate EVERYTHING on Frozen 2024 OOS + Full 2021-2024!
    print("\n=== FROZEN 2024 OOS & FULL 2021-2024 FULL-BARRA NEUTRALIZED COMPARISON (5d Hold, 10bp) ===", flush=True)
    comp_items = [
        ("Base: LowVol20 (R1)", ref_results["ref_lowvol20"]["bt"]),
        ("Naive Agent: R11 Flagship50", ref_results["ref_r11_flagship50"]["bt"]),
        ("Stage2 Hero: R4 SemiVarGap", ref_results["pool_r4_semivar20"]["bt"]),
        ("Stage2 Hero: R7 IntraVW-Rev", ref_results["pool_r7_intravw20"]["bt"]),
    ]
    for n in selected_new:
        comp_items.append((f"Barra-Agent: {n}", bt_store[n]))
    comp_items.append(("Barra-Agent Ensemble (New Only)", bt_ens_new))
    comp_items.append(("Barra-Agent Full Pure-Alpha Pool", bt_ens_full))

    comp_rows = []
    nav_df = pd.DataFrame(index=eval_dates)
    for lbl, bt_df_i in comp_items:
        s_tr = stats_slice(bt_df_i, tr_dates)
        s_va = stats_slice(bt_df_i, va_dates)
        s_oos = stats_slice(bt_df_i, oos_dates)
        s_full = stats_slice(bt_df_i, eval_dates)
        nav_df[lbl] = bt_df_i["net"]
        comp_rows.append({
            "label": lbl,
            "tr_ic": s_tr["ic"], "va_ic": s_va["ic"], "oos24_ic": s_oos["ic"], "full_ic": s_full["ic"],
            "full_ic_nw_t": s_full["ic_nw_t"],
            "tr_net_sharpe": s_tr["net_sharpe"], "va_net_sharpe": s_va["net_sharpe"],
            "oos24_net_sharpe": s_oos["net_sharpe"], "full_net_sharpe": s_full["net_sharpe"],
            "oos24_net_ann": s_oos["net_ann"], "full_net_ann": s_full["net_ann"],
            "full_max_dd": s_full["max_dd"], "full_turnover": s_full["turnover"], "full_break_even_bp": s_full["break_even_bp"],
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(STAGE25_DIR / "barra_aware_oos_comparison.csv", index=False)
    nav_df.to_csv(STAGE25_DIR / "barra_aware_daily_net.csv", index_label="date")
    print(comp_df[["label", "va_net_sharpe", "oos24_ic", "oos24_net_sharpe", "full_ic", "full_net_sharpe", "full_net_ann", "full_max_dd", "full_break_even_bp"]].to_string(index=False))

    # 6. Generate Fig 9: Before vs After Barra-Aware Agent Upgrade
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax = axes[0]
    plot_curves = [
        ("Barra-Agent Full Pure-Alpha Pool", PALETTE["purple"], 2.4, "-"),
        ("Barra-Agent Ensemble (New Only)", PALETTE["green"], 2.1, "-"),
        ("Stage2 Hero: R4 SemiVarGap", PALETTE["crimson"], 1.7, "-."),
        ("Naive Agent: R11 Flagship50", PALETTE["blue"], 1.5, "--"),
        ("Base: LowVol20 (R1)", PALETTE["gray"], 1.4, ":"),
    ]
    for lbl, clr, lw, ls in plot_curves:
        r = nav_df[lbl].dropna()
        nav = (1.0 + r).cumprod()
        sh_f = comp_df.loc[comp_df["label"] == lbl, "full_net_sharpe"].iloc[0]
        sh_24 = comp_df.loc[comp_df["label"] == lbl, "oos24_net_sharpe"].iloc[0]
        ax.plot(nav.index, nav.values, color=clr, lw=lw, ls=ls, label=f"{lbl} (21-24:{sh_f:.2f}, 24:{sh_24:.2f})")
    ax.axvline(pd.Timestamp("2024-01-01"), color=PALETTE["amber"], ls=":", lw=1.4)
    ax.text(pd.Timestamp("2024-01-18"), ax.get_ylim()[0] + 0.015, "2024 Frozen OOS ->", color=PALETTE["amber"], fontsize=8.5)
    ax.axhline(1.0, color="black", lw=0.7, alpha=0.5)
    ax.set_title("A. Full-Barra Neutralized Pure-Alpha Net NAV (10bp, 5d Hold)")
    ax.set_ylabel("Cumulative Net NAV")
    ax.legend(fontsize=7.6, loc="upper left")

    ax = axes[1]
    bar_labels = [
        ("Base: LowVol20 (R1)", "R1 Base\nLowVol20"),
        ("Naive Agent: R11 Flagship50", "Naive Agent\nR11"),
        ("Stage2 Hero: R4 SemiVarGap", "Stage2\nR4"),
        ("Barra-Agent Ensemble (New Only)", "Barra-Agent\nNew Pool"),
        ("Barra-Agent Full Pure-Alpha Pool", "Barra-Agent\nFull Pool"),
    ]
    bx = np.arange(len(bar_labels))
    w = 0.34
    v_full = [comp_df.loc[comp_df["label"] == k, "full_net_sharpe"].iloc[0] for k, _ in bar_labels]
    v_24 = [comp_df.loc[comp_df["label"] == k, "oos24_net_sharpe"].iloc[0] for k, _ in bar_labels]
    ax.bar(bx - w / 2, v_full, width=w, color=PALETTE["navy"], alpha=0.9, label="Full Panel (2021–2024)")
    ax.bar(bx + w / 2, v_24, width=w, color=PALETTE["teal"], alpha=0.9, label="Frozen OOS (2024)")
    for i, (vf, v2) in enumerate(zip(v_full, v_24)):
        ax.text(i - w / 2, vf + (0.06 if vf >= 0 else -0.14), f"{vf:.2f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + w / 2, v2 + (0.06 if v2 >= 0 else -0.14), f"{v2:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(bx)
    ax.set_xticklabels([s for _, s in bar_labels], fontsize=8.8)
    ax.set_ylabel("Full-Barra Neutralized Net Sharpe (10bp)")
    ax.set_title("B. Pure-Alpha Upgrade: Naive Agent vs. Barra-Aware Agent")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig9_barra_aware_agent_upgrade")

    print(f"\nSTAGE 2.5 BARRA-AWARE AGENT COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
