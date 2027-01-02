"""Rounds 2-11 (10 iterative rounds): OpenCode API-driven price-volume alpha discovery.

Protocol:
- Strictly uses OSS Template IR (parse_fastexpr_to_ir) and LocalBacktestAdapter
  compile + numerical parity verification against the vectorized pandas engine.
- All 10 rounds (Rounds 2-11) run ONLY on pre-2024 discovery data:
    train: 2018-01-01 .. 2021-12-31 (6-day purge) -> determines direction (+1/-1)
    val:   2022-01-01 .. 2023-12-31 (6-day purge) -> paired with train for selection
- OpenCode API (https://opencode.ai/inference/go/openai/v1) receives structured
  closed-loop feedback from previous rounds' train/val metrics (RankIC, Net Sharpe,
  Turnover, Incremental Residual IC vs low_vol/reversal/dollarvol controls, and
  any syntax/parity errors) and generates 6 new FastExpr candidates per round.
- After Round 11 + pre-2024 blend/holding overlays, selection is frozen to
  selection_lock.json before loading 2024-2026 full-universe (~3,800 stocks) OOS data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import re
import sys
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(RESEARCH_DIR))

from mine_alpha import calc, rank, row_corr
from generation_two.ir.template_ir import parse_fastexpr_to_ir
from generation_two.adapters.local import LocalBacktestAdapter, PanelDataset

warnings.filterwarnings("ignore", category=RuntimeWarning)

ALLOWED_FIELDS = [
    "open", "high", "low", "close", "volume",
    "ret", "upret", "dnret", "abret", "range",
    "intraday", "gap", "dollarvol", "clv",
]

ALLOWED_OPERATORS_DOC = """
Available fields (all strictly causal as of close of day t):
- open, high, low, close, volume: split/dividend-adjusted daily OHLCV
- ret: close/ts_delay(close, 1) - 1 (clipped |ret| < 0.35)
- upret: max(ret, 0)
- dnret: min(ret, 0)
- abret: abs(ret)
- range: (high - low) / close
- intraday: close / open - 1
- gap: open / ts_delay(close, 1) - 1
- dollarvol: close * volume
- clv: (2 * close - high - low) / (high - low)

Available operators (EXACT syntax, no other operators exist!):
- Arithmetic: +, -, *, /, unary -
- Unary math: abs(x), log(x)
- Cross-sectional: rank(x), zscore(x)
- Time-series (n MUST be an integer literal between 2 and 120):
  ts_delay(x, n), ts_delta(x, n), ts_mean(x, n), ts_std(x, n),
  ts_sum(x, n), ts_min(x, n), ts_max(x, n), ts_corr(x, y, n)

STRICT RULES:
1. Do NOT use any unlisted operator (no ts_rank, ts_skew, ts_decay_linear, power, sqrt, sign, if_else, max(a,b), min(a,b), scale, winsorize, etc.).
2. Avoid division by zero by adding a small positive constant like + 0.0001 when dividing by volatility/range/volume/dollarvol.
3. Keep expressions concise (at most 5-8 operators deep) and economically interpretable.
4. Notice that 10bp one-way transaction cost heavily penalizes daily turnover > 50%. Smooth/persistent signals (10-60d windows) or volatility-scaled signals achieve much higher Net Sharpe!
5. We also measure incremental_ic (residual RankIC after orthogonalizing against 3 baseline controls: -ts_std(ret,20), -(close/ts_delay(close,20)-1), ts_mean(dollarvol,20)). Aim for BOTH strong raw RankIC/Net Sharpe AND positive incremental_ic!
"""

ROUND_THEMES: List[Tuple[int, str, str]] = [
    (
        2,
        "Multi-Horizon Volatility & Return Structure",
        "Explore multi-scale volatility, volatility-of-volatility, return-to-volatility ratios, and medium-horizon (10-60d) reversal/momentum structures that improve upon Round 1 low_vol_20 and reversal_20 with low turnover.",
    ),
    (
        3,
        "Price Range, Candle Geometry & CLV Persistence",
        "Explore smoothed intraday range, range contraction ratios (short vs long range), upper/lower shadow asymmetry using (high, low, open, close), and persistent CLV (close location value) signals.",
    ),
    (
        4,
        "Volatility Asymmetry & Upside/Downside Dispersion",
        "Exploit asymmetry between upside volatility (upret) and downside volatility (dnret), realized semi-variance differences/ratios, and smoothed absolute return (abret) dispersion.",
    ),
    (
        5,
        "Volume-Conditioned Reversal & Illiquidity",
        "Design Amihud-style illiquidity (abret / dollarvol), volume-weighted return reversal, abnormal volume shock persistence, and quiet-pullback vs high-volume-exhaustion signals.",
    ),
    (
        6,
        "Price-Volume Dependency & Flow Divergence",
        "Use ts_corr between returns/range/intraday and relative volume or dollarvol, signed dollar flow, and volume trend / volume stability signals targeting high incremental IC over low_vol and reversal.",
    ),
    (
        7,
        "Intraday vs Overnight Attribution & Gap Dynamics",
        "Separate overnight gap drift (gap) from intraday return (intraday), their divergence (gap - intraday), volatility of gap vs intraday, and volume-conditioned overnight/intraday reversals.",
    ),
    (
        8,
        "Cross-Sectional Nonlinear Interactions",
        "Combine the strongest orthogonal signal families discovered in Rounds 2-7 via rank() or zscore() sums, differences, and products to create higher-IC, higher-incremental-IC composite factors.",
    ),
    (
        9,
        "Low-Turnover Alpha Refinement",
        "Take the highest-IC signals from Rounds 2-8 that suffered from high turnover and redesign them into smoother, lower-turnover FastExprs (using 20-60d ts_mean/ts_sum smoothing, slow denominators, or rank smoothing) to maximize Net Sharpe at 10bp cost.",
    ),
    (
        10,
        "Orthogonal Incremental Alpha Synthesis",
        "Focus specifically on maximizing incremental_ic (residual RankIC orthogonal to low_vol_20, reversal_20, and dollarvol_20) by synthesizing under-represented microstructural/flow/asymmetry signals that showed the highest incremental_ic so far.",
    ),
    (
        11,
        "Final Composite Alpha Optimization",
        "Synthesize 6 flagship, low-turnover, high-Net-Sharpe, high-incremental-IC composite FastExpr alphas integrating the best lessons from Rounds 2-10 before locking final selection for frozen OOS testing.",
    ),
]


def finite(x: pd.DataFrame) -> pd.DataFrame:
    return x.where(np.isfinite(x))


def panel_rank(s: pd.DataFrame) -> pd.DataFrame:
    return rank(finite(s)).astype("float32")


def residualize(s: pd.DataFrame, controls: List[pd.DataFrame]) -> pd.DataFrame:
    a = panel_rank(s).to_numpy(dtype="float32")
    b = [c.to_numpy(dtype="float32") for c in controls]
    e = np.full_like(a, np.nan)
    for t in range(len(a)):
        good = np.isfinite(a[t])
        for x in b:
            good &= np.isfinite(x[t])
        if good.sum() < 50:
            continue
        yy = a[t, good].astype("float64")
        xx = np.column_stack([c[t, good] for c in b]).astype("float64")
        yy -= yy.mean()
        xx -= xx.mean(0)
        beta = np.linalg.solve(xx.T @ xx + np.eye(len(b)) * 1e-5, xx.T @ yy)
        e[t, good] = (yy - xx @ beta).astype("float32")
    return pd.DataFrame(e, index=s.index, columns=s.columns)


def ret_stats(x: pd.Series) -> Tuple[float, float]:
    x = x.dropna()
    if len(x) < 2:
        return np.nan, np.nan
    sd = float(x.std())
    return float(x.mean()), float(x.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan


def ic_stats(x: pd.Series) -> Tuple[float, float, int]:
    x = x.dropna()
    if len(x) < 2:
        return np.nan, np.nan, int(len(x))
    sd = float(x.std())
    return float(x.mean()), float(x.mean() / sd) if sd > 0 else np.nan, int(len(x))


def nw_tstat(x: pd.Series, L: int = 5) -> float:
    z = x.dropna().to_numpy(dtype="float64")
    n = len(z)
    if n < 5:
        return np.nan
    mu = z.mean()
    z = z - mu
    v = (z @ z) / n + 2.0 * sum(
        (1.0 - k / (L + 1.0)) * (z[k:] @ z[:-k]) / n for k in range(1, min(L + 1, n))
    )
    return float(mu / np.sqrt(v / n)) if v > 0 else np.nan


def screen(
    s: pd.DataFrame,
    y: pd.DataFrame,
    eligible: pd.DataFrame,
    sign: Optional[int] = None,
    hold: int = 1,
    ic5: Optional[pd.DataFrame] = None,
    pre_ic: Optional[pd.Series] = None,
):
    x = finite(s).where(eligible)
    if pre_ic is None:
        pair = x.notna() & y.notna()
        ic = row_corr(panel_rank(x.where(pair)), panel_rank(y.where(pair))).where(
            pair.sum(axis=1) >= 50
        )
    else:
        ic = pre_ic
    if sign is None:
        return ic
    r = panel_rank(x * sign)
    hi = r.ge(0.8)
    lo = r.le(0.2)
    w = (
        hi.div(hi.sum(1).replace(0, np.nan), axis=0) * 0.5
        - lo.div(lo.sum(1).replace(0, np.nan), axis=0) * 0.5
    ).fillna(0).astype("float32")
    if hold > 1:
        w = w.rolling(hold, min_periods=hold).mean().fillna(0).astype("float32")
    to = w.diff().abs().sum(1)
    to.iloc[0] = w.iloc[0].abs().sum()
    p = (w * y.fillna(0)).sum(1).where(ic.notna())
    miss = (w.abs() * y.isna()).sum(1).where(ic.notna())
    d = pd.DataFrame({"ic": ic * sign, "pnl": p, "turnover": to, "missing_weight": miss})
    if ic5 is not None:
        pair5 = x.notna() & ic5.notna()
        d["ic5"] = (
            row_corr(panel_rank(x.where(pair5)), panel_rank(ic5.where(pair5))).where(
                pair5.sum(axis=1) >= 50
            )
            * sign
        )
    return d


def summarize(d: pd.DataFrame) -> Dict[str, Any]:
    ic, ir, n = ic_stats(d["ic"])
    gross, gs = ret_stats(d["pnl"])
    net, ns = ret_stats(d["pnl"] - 0.001 * d["turnover"])
    to_mean = float(d["turnover"].mean())
    out = dict(
        ic=ic,
        icir=ir,
        days=n,
        ic_win=float((d["ic"].dropna() > 0).mean()) if n > 0 else np.nan,
        gross_ann=gross * 252 if np.isfinite(gross) else np.nan,
        gross_sharpe=gs,
        net_ann=net * 252 if np.isfinite(net) else np.nan,
        net_sharpe=ns,
        turnover=to_mean,
        missing_weight=float(d["missing_weight"].mean()),
        break_even_bp=float(gross / to_mean * 1e4) if (np.isfinite(gross) and to_mean > 0) else np.nan,
        ic_nw_t=nw_tstat(d["ic"]),
    )
    if "ic5" in d:
        out["ic5"] = float(d["ic5"].mean())
    return out


def load_panel(data_dir: str, discovery: bool):
    import pyarrow as pa
    import pyarrow.dataset as ds

    paths = sorted(Path(data_dir).glob("*.parquet"))
    assert len(paths) == 106, f"Expected 106 parquet shards, got {len(paths)}"
    cols = ["date", "symbol", "open", "high", "low", "close", "volume"]
    source = ds.dataset([str(p) for p in paths], format="parquet")
    lower = dt.date(2017 if discovery else 2023, 1, 1)
    filt = ds.field("date") >= pa.scalar(lower, type=source.schema.field("date").type)
    if discovery:
        filt = filt & (
            ds.field("date") < pa.scalar(dt.date(2024, 1, 1), type=source.schema.field("date").type)
        )
        names = source.to_table(columns=["symbol"]).column("symbol").unique().to_pylist()
        subset = [
            n
            for n in names
            if n is not None and int(hashlib.sha256(n.encode()).hexdigest()[:8], 16) % 3 == 0
        ]
        filt = filt & ds.field("symbol").isin(subset)
    d = source.to_table(columns=cols, filter=filt).to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    d["symbol"] = d["symbol"].astype(str)
    d = d[
        d["symbol"].str.fullmatch(r"(SH6\d{5}|SZ[03]\d{5}|BJ[489]\d{5})")
        & (d["date"] >= "2017-01-01")
    ]
    assert not d.duplicated(["date", "symbol"]).any()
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


def make_controls(P: Dict[str, pd.DataFrame], eligible: pd.DataFrame) -> List[pd.DataFrame]:
    return [
        panel_rank(v.where(eligible))
        for v in [
            -P["ret"].rolling(20, min_periods=20).std(),
            -(P["close"] / P["close"].shift(20) - 1),
            P["dollarvol"].rolling(20, min_periods=20).mean(),
        ]
    ]


class OpenCodeClient:
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-v4.1-flash",
        fallback_model: str = "glm-5.3-flash",
        base_url: str = "https://opencode.ai/inference/go/openai/v1",
    ):
        self.api_key = api_key
        self.model = model
        self.fallback_model = fallback_model
        self.base_url = base_url.rstrip("/")
        self.session_id = uuid.uuid4().hex
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.5) -> Tuple[Dict[str, Any], str, str]:
        models_to_try = [self.model, self.fallback_model]
        last_err = None
        for model in models_to_try:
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
                    resp = requests.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=60,
                    )
                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                        time.sleep(2 * (attempt + 1))
                        continue
                    data = resp.json()
                    self.total_calls += 1
                    usage = data.get("usage") or {}
                    self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.total_completion_tokens += int(usage.get("completion_tokens") or 0)
                    raw = data["choices"][0]["message"]["content"].strip()
                    parsed = self._extract_json(raw)
                    return parsed, raw, model
                except Exception as exc:
                    last_err = str(exc)
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"OpenCode API failed after retries: {last_err}")

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        # Strip markdown fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip())
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if m:
                return json.loads(m.group(0))
            raise


def build_feedback_summary(records: List[Dict[str, Any]], round_num: int) -> str:
    valid = [r for r in records if "error" not in r and np.isfinite(r.get("score", np.nan))]
    errors = [r for r in records if "error" in r]
    lines = [
        "Round 1 Baselines (Train 2018-2021 / Val 2022-2023):",
        "- low_vol_20: -ts_std(ret,20) -> Train IC 0.0415, Val IC 0.0595, Turnover ~13%, positive Net Sharpe",
        "- reversal_20: -(close/ts_delay(close,20)-1) -> Train IC 0.0349, Val IC 0.0301, Turnover ~35%, positive Net Sharpe",
        "- rv_combo: rank(-(close/ts_delay(close,5)-1))+rank(-ts_std(ret,20)) -> Train IC 0.0497, Val IC 0.0538, Turnover ~52%, negative Net Sharpe",
    ]
    if valid:
        top = sorted(valid, key=lambda x: x["score"], reverse=True)[:10]
        lines.append("\nTop 10 Discovered Alphas So Far (by pre-2024 composite score):")
        for r in top:
            lines.append(
                f"  [R{r['round']}] {r['name']}: {r['expression']} | "
                f"sign={r['sign']:+d} TrIC={r['train_ic']:.4f} VaIC={r['val_ic']:.4f} "
                f"TrIncIC={r['train_inc_ic']:.4f} VaIncIC={r['val_inc_ic']:.4f} "
                f"VaNetSh={r['val_net_sharpe']:.2f} VaTO={r['val_turnover']:.2f} score={r['score']:.2f}"
            )
        top_inc = sorted(valid, key=lambda x: min(x["train_inc_ic"], x["val_inc_ic"]), reverse=True)[:5]
        lines.append("\nTop 5 By Incremental Residual IC (orthogonal to low_vol_20, reversal_20, dollarvol_20):")
        for r in top_inc:
            lines.append(
                f"  [R{r['round']}] {r['name']}: {r['expression']} | "
                f"TrIncIC={r['train_inc_ic']:.4f} VaIncIC={r['val_inc_ic']:.4f} VaNetSh={r['val_net_sharpe']:.2f} VaTO={r['val_turnover']:.2f}"
            )
        weak = sorted(valid, key=lambda x: x["score"])[:4]
        lines.append("\nWeakest / High-Turnover Traps to Avoid:")
        for r in weak:
            lines.append(
                f"  [R{r['round']}] {r['name']}: {r['expression']} | "
                f"VaIC={r['val_ic']:.4f} VaNetSh={r['val_net_sharpe']:.2f} VaTO={r['val_turnover']:.2f}"
            )
    if errors:
        lines.append("\nRecent Rejected Expressions (syntax/parity errors — DO NOT repeat):")
        for r in errors[-6:]:
            lines.append(f"  [R{r['round']}] {r['name']}: {r['expression']} -> {r['error']}")
    used_exprs = [r["expression"] for r in records]
    if used_exprs:
        lines.append(f"\nTotal expressions already tried: {len(used_exprs)}. Do NOT duplicate any previous expression.")
    return "\n".join(lines)


def sanitize_name(name: str, round_num: int, idx: int) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name or "").strip()).strip("_").lower()
    if not clean:
        clean = f"alpha_{idx}"
    prefix = f"r{round_num}_"
    if not clean.startswith(prefix):
        clean = prefix + clean
    return clean[:48]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to 106-shard staged_hist parquet directory")
    ap.add_argument("--out", required=True, help="Output directory for rounds 2-11")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--fallback-model", default="glm-5.3-flash")
    ap.add_argument("--candidates-per-round", type=int, default=6)
    args = ap.parse_args()

    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENCODE_API_KEY environment variable is required")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = OpenCodeClient(api_key=api_key, model=args.model, fallback_model=args.fallback_model)

    t_start = time.time()
    print("Loading pre-2024 discovery panel (1/3 deterministic hash universe)...", flush=True)
    F, y, y5, E = load_panel(args.data, discovery=True)
    dates = y.index
    tr = dates[(dates >= "2018-01-01") & (dates < "2022-01-01")][:-6]
    va = dates[(dates >= "2022-01-01") & (dates < "2024-01-01")][:-6]
    discovery_assets = len(F["close"].columns)
    discovery_rows = int(F["close"].notna().sum().sum())
    print(f"DISCOVERY assets={discovery_assets} rows={discovery_rows} train={len(tr)}d val={len(va)}d", flush=True)

    C = make_controls(F, E)
    sample = {k: v.iloc[-125:, :60].astype("float64") for k, v in F.items()}
    panel = PanelDataset(
        [str(x) for x in sample["close"].index],
        list(sample["close"].columns),
        {k: v.to_numpy(dtype="float64").tolist() for k, v in sample.items()},
    )
    adapter = LocalBacktestAdapter(panel)
    validator = LocalBacktestAdapter()

    def eval_expr_verified(expr: str, P: Dict[str, pd.DataFrame], verify: bool = False) -> pd.DataFrame:
        ir = parse_fastexpr_to_ir(expr)
        validator.compile(ir)
        if verify:
            a = np.asarray(adapter.evaluate_signal(ir), float)
            b = calc(ir.root, sample).to_numpy()
            if not np.allclose(a, b, rtol=8e-4, atol=3e-6, equal_nan=True):
                raise ValueError("OSS LocalBacktestAdapter numerical parity check failed")
        return finite(calc(ir.root, P)).astype("float32")

    definitions: Dict[str, Dict[str, Any]] = {}
    selected_sign: Dict[str, int] = {}
    sel_score: Dict[str, float] = {}
    records: List[Dict[str, Any]] = []
    round_winners: List[str] = []
    seen_exprs: set = set()
    signal_cache: Dict[str, pd.DataFrame] = {}

    # Register Round 1 baselines for comparison
    for bname, bexpr in {
        "baseline_lv20": "-ts_std(ret,20)",
        "baseline_rev20": "-(close/ts_delay(close,20)-1)",
    }.items():
        definitions[bname] = {"kind": "expr", "expr": bexpr}
        selected_sign[bname] = 1
        seen_exprs.add(re.sub(r"\s+", "", bexpr))

    system_prompt = (
        "You are a senior quantitative researcher mining A-share daily price-volume alpha factors "
        "in FastExpr format for the FactorMining OSS backtest engine. "
        "You MUST reply ONLY with valid JSON (no markdown commentary outside JSON)."
    )

    for round_num, theme, goal in ROUND_THEMES:
        r_t0 = time.time()
        print(f"\n=== ROUND {round_num}/11: {theme} ===", flush=True)
        feedback = build_feedback_summary(records, round_num)
        user_prompt = f"""Current Iteration: Round {round_num} of 11 (10-round iterative search after Round 1 baseline)
Theme: {theme}
Objective: {goal}

{ALLOWED_OPERATORS_DOC}

{feedback}

Generate exactly {args.candidates_per_round} diverse, non-duplicate FastExpr candidate alphas for this round.
Return strictly a JSON object with this schema:
{{
  "round_analysis": "2-3 concise sentences diagnosing what worked/failed so far and what hypothesis this round tests",
  "candidates": [
    {{
      "name": "short_snake_case_name",
      "hypothesis": "1 sentence economic rationale",
      "expression": "valid FastExpr formula"
    }}
  ]
}}
"""
        parsed, raw_resp, used_model = client.chat_json(system_prompt, user_prompt, temperature=0.55)
        raw_cands = parsed.get("candidates") or []
        round_analysis = parsed.get("round_analysis", "")
        print(f"OpenCode ({used_model}) analysis: {round_analysis[:240]}", flush=True)

        round_records: List[Dict[str, Any]] = []
        round_errors: List[str] = []

        def evaluate_batch(cands: List[Dict[str, Any]]):
            for idx, item in enumerate(cands, 1):
                expr = str(item.get("expression", "")).strip()
                name = sanitize_name(item.get("name", f"cand_{idx}"), round_num, idx)
                hyp = str(item.get("hypothesis", "")).strip()
                norm_expr = re.sub(r"\s+", "", expr)
                if not expr:
                    continue
                if norm_expr in seen_exprs:
                    round_errors.append(f"{name}: duplicate expression `{expr}`")
                    continue
                # Ensure unique name
                base_name = name
                suffix = 2
                while name in definitions:
                    name = f"{base_name}_{suffix}"
                    suffix += 1
                seen_exprs.add(norm_expr)

                try:
                    sig = eval_expr_verified(expr, F, verify=True)
                    raw_ic = screen(sig, y, E)
                    tr_ic_raw = float(raw_ic.loc[tr].mean())
                    if not np.isfinite(tr_ic_raw):
                        raise ValueError("Train IC is NaN (constant or all-missing signal)")
                    sign = 1 if tr_ic_raw >= 0 else -1
                    z = screen(sig, y, E, sign=sign, hold=1, ic5=y5, pre_ic=raw_ic)
                    res_sig = residualize(sig, C)
                    inc_ic = screen(res_sig, y, E) * sign

                    st_tr = summarize(z.loc[tr])
                    st_va = summarize(z.loc[va])
                    tr_inc = float(inc_ic.loc[tr].mean())
                    va_inc = float(inc_ic.loc[va].mean())

                    min_ic = min(st_tr["ic"], st_va["ic"])
                    min_nsh = min(st_tr["net_sharpe"], st_va["net_sharpe"])
                    min_inc = min(tr_inc, va_inc)
                    score = float(100.0 * min_ic + 0.5 * min_nsh + 40.0 * min_inc)

                    rec = {
                        "round": round_num,
                        "theme": theme,
                        "model": used_model,
                        "name": name,
                        "expression": expr,
                        "hypothesis": hyp,
                        "sign": sign,
                        "score": score,
                        "train_ic": st_tr["ic"],
                        "val_ic": st_va["ic"],
                        "train_icir": st_tr["icir"],
                        "val_icir": st_va["icir"],
                        "train_ic5": st_tr.get("ic5", np.nan),
                        "val_ic5": st_va.get("ic5", np.nan),
                        "train_inc_ic": tr_inc,
                        "val_inc_ic": va_inc,
                        "train_gross_sharpe": st_tr["gross_sharpe"],
                        "val_gross_sharpe": st_va["gross_sharpe"],
                        "train_net_sharpe": st_tr["net_sharpe"],
                        "val_net_sharpe": st_va["net_sharpe"],
                        "train_turnover": st_tr["turnover"],
                        "val_turnover": st_va["turnover"],
                        "val_break_even_bp": st_va["break_even_bp"],
                    }
                    definitions[name] = {"kind": "expr", "expr": expr, "round": round_num, "hypothesis": hyp}
                    selected_sign[name] = sign
                    sel_score[name] = score
                    records.append(rec)
                    round_records.append(rec)
                    # Keep signal in cache only for potential blends later if strong
                    if len(signal_cache) < 25 or score > min(sel_score.get(k, -999) for k in signal_cache):
                        signal_cache[name] = sig
                    print(
                        f"  [OK] {name}: TrIC={st_tr['ic']:.4f} VaIC={st_va['ic']:.4f} "
                        f"IncIC=({tr_inc:.4f},{va_inc:.4f}) VaNetSh={st_va['net_sharpe']:.2f} "
                        f"VaTO={st_va['turnover']:.2f} score={score:.2f} | {expr}",
                        flush=True,
                    )
                    del res_sig, z
                except Exception as exc:
                    err_msg = str(exc)
                    round_errors.append(f"{name} (`{expr}`): {err_msg}")
                    records.append(
                        {
                            "round": round_num,
                            "theme": theme,
                            "model": used_model,
                            "name": name,
                            "expression": expr,
                            "hypothesis": hyp,
                            "error": err_msg,
                        }
                    )
                    print(f"  [ERR] {name}: {err_msg} | {expr}", flush=True)

        evaluate_batch(raw_cands)

        # Automatic 1-shot repair if fewer than 3 valid candidates succeeded in this round
        if len(round_records) < 3 and round_errors:
            print(f"  Repairing Round {round_num} ({len(round_records)} valid)...", flush=True)
            repair_prompt = (
                f"In Round {round_num} ({theme}), several expressions failed validation:\n"
                + "\n".join(f"- {e}" for e in round_errors)
                + f"\n\n{ALLOWED_OPERATORS_DOC}\n"
                + "Generate 4 replacement valid FastExpr candidates strictly following the allowed operators and fields. "
                + 'Return JSON: {"round_analysis": "repair note", "candidates": [{"name": "...", "hypothesis": "...", "expression": "..."}]}'
            )
            rep_parsed, rep_raw, rep_model = client.chat_json(system_prompt, repair_prompt, temperature=0.4)
            evaluate_batch(rep_parsed.get("candidates") or [])

        # Pick round winner
        if round_records:
            best_r = max(round_records, key=lambda x: x["score"])
            round_winners.append(best_r["name"])
            print(
                f"  -> ROUND {round_num} WINNER: {best_r['name']} (score={best_r['score']:.2f}, "
                f"VaIC={best_r['val_ic']:.4f}, VaIncIC={best_r['val_inc_ic']:.4f}, "
                f"VaNetSh={best_r['val_net_sharpe']:.2f}) [{time.time()-r_t0:.1f}s]",
                flush=True,
            )

        # Persist round audit JSON and incremental discovery.csv
        (out / f"round_{round_num:02d}.json").write_text(
            json.dumps(
                {
                    "round": round_num,
                    "theme": theme,
                    "model": used_model,
                    "round_analysis": round_analysis,
                    "raw_response": raw_resp,
                    "valid_count": len(round_records),
                    "errors": round_errors,
                    "results": round_records,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        pd.DataFrame(records).to_csv(out / "discovery.csv", index=False)
        gc.collect()

    # Post-Round 11 (still strictly pre-2024!): equal-weight blends & 5d/10d staggered holding overlays
    print("\n=== POST-DISCOVERY (PRE-2024): BLENDS & STAGGERED HOLDING OVERLAYS ===", flush=True)
    valid_names = sorted(sel_score.keys(), key=lambda n: sel_score[n], reverse=True)
    # Pick top diverse winners (one per round where possible)
    top_unique_winners = sorted(list(dict.fromkeys(round_winners)), key=lambda n: sel_score[n], reverse=True)
    top_inc_names = sorted(
        [r["name"] for r in records if "error" not in r and np.isfinite(r.get("val_inc_ic", np.nan))],
        key=lambda n: next(
            min(r["train_inc_ic"], r["val_inc_ic"]) for r in records if r["name"] == n
        ),
        reverse=True,
    )

    def get_disc_signal(name: str) -> pd.DataFrame:
        if name in signal_cache:
            return signal_cache[name]
        q = definitions[name]
        if q["kind"] == "expr":
            s = eval_expr_verified(q["expr"], F, verify=False)
        elif q["kind"] == "blend":
            parts = [panel_rank(get_disc_signal(b).where(E) * selected_sign[b]) for b in q["bases"]]
            s = sum(parts) / len(parts)
        elif q["kind"] == "hold":
            s = get_disc_signal(q["base"])
        else:
            raise ValueError(q["kind"])
        return s

    overlay_defs: Dict[str, Dict[str, Any]] = {}
    if len(top_unique_winners) >= 3:
        overlay_defs["blend_top3_overall"] = {"kind": "blend", "bases": top_unique_winners[:3]}
    if len(top_unique_winners) >= 5:
        overlay_defs["blend_top5_overall"] = {"kind": "blend", "bases": top_unique_winners[:5]}
    if len(top_inc_names) >= 3:
        overlay_defs["blend_top3_incremental"] = {"kind": "blend", "bases": top_inc_names[:3]}
    if top_unique_winners and top_inc_names:
        hyb = list(dict.fromkeys([top_unique_winners[0], top_unique_winners[1] if len(top_unique_winners) > 1 else top_unique_winners[0], top_inc_names[0]]))
        overlay_defs["blend_hybrid_core_inc"] = {"kind": "blend", "bases": hyb}

    for oname, odef in overlay_defs.items():
        definitions[oname] = odef
        sig = get_disc_signal(oname)
        signal_cache[oname] = sig
        raw_ic = screen(sig, y, E)
        sign = 1 if float(raw_ic.loc[tr].mean()) >= 0 else -1
        selected_sign[oname] = sign
        z = screen(sig, y, E, sign=sign, hold=1, ic5=y5, pre_ic=raw_ic)
        res_sig = residualize(sig, C)
        inc_ic = screen(res_sig, y, E) * sign
        st_tr, st_va = summarize(z.loc[tr]), summarize(z.loc[va])
        tr_inc, va_inc = float(inc_ic.loc[tr].mean()), float(inc_ic.loc[va].mean())
        score = float(100.0 * min(st_tr["ic"], st_va["ic"]) + 0.5 * min(st_tr["net_sharpe"], st_va["net_sharpe"]) + 40.0 * min(tr_inc, va_inc))
        sel_score[oname] = score
        records.append({
            "round": 12, "theme": "pre-2024 blend overlay", "model": "ensemble", "name": oname,
            "expression": json.dumps(odef), "hypothesis": "Equal-weight rank blend of top pre-2024 alphas",
            "sign": sign, "score": score, "train_ic": st_tr["ic"], "val_ic": st_va["ic"],
            "train_icir": st_tr["icir"], "val_icir": st_va["icir"],
            "train_ic5": st_tr.get("ic5", np.nan), "val_ic5": st_va.get("ic5", np.nan),
            "train_inc_ic": tr_inc, "val_inc_ic": va_inc,
            "train_gross_sharpe": st_tr["gross_sharpe"], "val_gross_sharpe": st_va["gross_sharpe"],
            "train_net_sharpe": st_tr["net_sharpe"], "val_net_sharpe": st_va["net_sharpe"],
            "train_turnover": st_tr["turnover"], "val_turnover": st_va["turnover"],
            "val_break_even_bp": st_va["break_even_bp"],
        })
        print(f"  [BLEND] {oname}: TrIC={st_tr['ic']:.4f} VaIC={st_va['ic']:.4f} IncIC=({tr_inc:.4f},{va_inc:.4f}) VaNetSh={st_va['net_sharpe']:.2f} VaTO={st_va['turnover']:.2f}", flush=True)

    # Staggered 5d and 10d holdings on top 2 single alphas and top blend
    hold_bases = list(dict.fromkeys(top_unique_winners[:2] + sorted(overlay_defs.keys(), key=lambda n: sel_score[n], reverse=True)[:1]))
    for b in hold_bases:
        for h in (5, 10):
            hname = f"hold{h}_{b}"
            hdef = {"kind": "hold", "base": b, "hold": h}
            definitions[hname] = hdef
            sig = get_disc_signal(b)
            sign = selected_sign[b]
            selected_sign[hname] = sign
            z = screen(sig, y, E, sign=sign, hold=h, ic5=y5)
            res_sig = residualize(sig, C)
            inc_ic = screen(res_sig, y, E) * sign
            st_tr, st_va = summarize(z.loc[tr]), summarize(z.loc[va])
            tr_inc, va_inc = float(inc_ic.loc[tr].mean()), float(inc_ic.loc[va].mean())
            score = float(100.0 * min(st_tr["ic"], st_va["ic"]) + 0.5 * min(st_tr["net_sharpe"], st_va["net_sharpe"]) + 40.0 * min(tr_inc, va_inc))
            sel_score[hname] = score
            records.append({
                "round": 12, "theme": "pre-2024 staggered holding", "model": "overlay", "name": hname,
                "expression": json.dumps(hdef), "hypothesis": f"{h}-day staggered equal-weight portfolio overlay",
                "sign": sign, "score": score, "train_ic": st_tr["ic"], "val_ic": st_va["ic"],
                "train_icir": st_tr["icir"], "val_icir": st_va["icir"],
                "train_ic5": st_tr.get("ic5", np.nan), "val_ic5": st_va.get("ic5", np.nan),
                "train_inc_ic": tr_inc, "val_inc_ic": va_inc,
                "train_gross_sharpe": st_tr["gross_sharpe"], "val_gross_sharpe": st_va["gross_sharpe"],
                "train_net_sharpe": st_tr["net_sharpe"], "val_net_sharpe": st_va["net_sharpe"],
                "train_turnover": st_tr["turnover"], "val_turnover": st_va["turnover"],
                "val_break_even_bp": st_va["break_even_bp"],
            })
            print(f"  [HOLD{h}] {hname}: VaIC={st_va['ic']:.4f} VaNetSh={st_va['net_sharpe']:.2f} VaTO={st_va['turnover']:.2f} BE={st_va['break_even_bp']:.1f}bp", flush=True)

    pd.DataFrame(records).to_csv(out / "discovery.csv", index=False)

    # FREEZE SELECTION BEFORE TOUCHING 2024-2026 OOS
    finalists = list(
        dict.fromkeys(
            [
                "baseline_lv20",
                "baseline_rev20",
                *round_winners,
                *valid_names[:5],
                *top_inc_names[:3],
                *list(overlay_defs.keys()),
                *[f"hold{h}_{b}" for b in hold_bases for h in (5, 10)],
            ]
        )
    )
    best_overall = max(sel_score.keys(), key=lambda n: sel_score[n])
    lock = {
        "opencode_model": args.model,
        "opencode_calls": client.total_calls,
        "opencode_prompt_tokens": client.total_prompt_tokens,
        "opencode_completion_tokens": client.total_completion_tokens,
        "round_winners": round_winners,
        "best_overall_pre2024": best_overall,
        "finalists": finalists,
        "definitions": {k: definitions[k] for k in set(finalists) | set(definitions.keys())},
        "signs": selected_sign,
        "ranking_rule": "100*min(trainIC,valIC) + 0.5*min(trainNetSharpe,valNetSharpe) + 40*min(trainIncIC,valIncIC)",
        "splits": {k: [str(v.min()), str(v.max()), len(v)] for k, v in [("train", tr), ("val", va)]},
        "discovery_assets": discovery_assets,
        "discovery_rows": discovery_rows,
    }
    (out / "selection_lock.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False))
    print(f"\nSELECTION LOCKED ({len(finalists)} finalists, best pre-2024: {best_overall})", flush=True)

    # Free discovery memory and load FULL 2024-2026 OOS universe
    del F, y, y5, E, C, sample, panel, adapter, signal_cache
    gc.collect()

    print("\nLoading FULL OOS universe (2023 warmup + 2024-2026 all A-shares)...", flush=True)
    F, y, y5, E = load_panel(args.data, discovery=False)
    dates = y.index
    oos = dates[dates >= "2024-01-01"][:-6]
    diag = dates[(dates >= "2024-01-01") & (dates < "2026-01-01")][:-6]
    latest = dates[dates >= "2026-01-01"][:-6]
    oos_assets = len(F["close"].columns)
    oos_rows = int(F["close"].notna().sum().sum())
    print(f"FULL OOS assets={oos_assets} rows={oos_rows} oos={len(oos)}d diag={len(diag)}d latest={len(latest)}d", flush=True)

    C = make_controls(F, E)
    oos_cache: Dict[str, pd.DataFrame] = {}

    def get_oos_signal(name: str) -> pd.DataFrame:
        if name in oos_cache:
            return oos_cache[name]
        q = definitions[name]
        if q["kind"] == "expr":
            s = eval_expr_verified(q["expr"], F, verify=False)
        elif q["kind"] == "blend":
            parts = [panel_rank(get_oos_signal(b).where(E) * selected_sign[b]) for b in q["bases"]]
            s = sum(parts) / len(parts)
        elif q["kind"] == "hold":
            s = get_oos_signal(q["base"])
        else:
            raise ValueError(q["kind"])
        if len(oos_cache) < 35:
            oos_cache[name] = s
        return s

    oos_results: List[Dict[str, Any]] = []
    daily_frames: List[pd.DataFrame] = []
    for name in finalists:
        q = definitions[name]
        sig = get_oos_signal(name)
        sign = selected_sign[name]
        hold = int(q.get("hold", 1))
        z = screen(sig, y, E, sign=sign, hold=hold, ic5=y5)
        res_sig = residualize(sig, C)
        inc = screen(res_sig, y, E) * sign

        rec_match = next((r for r in records if r.get("name") == name), {})
        row: Dict[str, Any] = {
            "name": name,
            "round": rec_match.get("round", 1),
            "kind": q["kind"],
            "expression": q.get("expr", json.dumps(q, ensure_ascii=False)),
            "sign": sign,
            "pre2024_score": sel_score.get(name, np.nan),
            "train_ic": rec_match.get("train_ic", np.nan),
            "val_ic": rec_match.get("val_ic", np.nan),
            "val_inc_ic": rec_match.get("val_inc_ic", np.nan),
            "val_net_sharpe": rec_match.get("val_net_sharpe", np.nan),
        }
        for split_name, split_idx in [("oos", oos), ("diag", diag), ("latest", latest)]:
            st = summarize(z.loc[split_idx])
            st["incremental_ic"] = float(inc.loc[split_idx].mean())
            st["incremental_nw_t"] = nw_tstat(inc.loc[split_idx])
            row.update({f"{split_name}_{k}": v for k, v in st.items()})
        for bp in (0, 5, 10, 20, 30):
            m, sh = ret_stats(z.loc[oos, "pnl"] - (bp / 10000.0) * z.loc[oos, "turnover"])
            row[f"oos_ann_{bp}bp"] = m * 252 if np.isfinite(m) else np.nan
            row[f"oos_sharpe_{bp}bp"] = sh

        oos_results.append(row)
        z_out = z.copy()
        z_out["incremental_ic"] = inc
        z_out["name"] = name
        daily_frames.append(z_out)
        pd.DataFrame(oos_results).to_csv(out / "finalists.csv", index=False)
        print(
            f"  [OOS] {name:28s} | IC={row['oos_ic']:.4f} (t={row['oos_ic_nw_t']:.2f}) "
            f"IncIC={row['oos_incremental_ic']:.4f} (t={row['oos_incremental_nw_t']:.2f}) "
            f"5D={row['oos_ic5']:.4f} NetSh10bp={row['oos_net_sharpe']:.2f} "
            f"TO={row['oos_turnover']:.2f} BE={row['oos_break_even_bp']:.1f}bp",
            flush=True,
        )
        del z, res_sig, inc
        gc.collect()

    pd.concat(daily_frames).to_csv(out / "daily.csv", index_label="date")
    meta = {
        "opencode_rounds_completed": len(ROUND_THEMES),
        "rounds_range": "Round 2 - Round 11 (10 OpenCode rounds after Round 1 baseline)",
        "opencode_model": args.model,
        "opencode_calls": client.total_calls,
        "opencode_prompt_tokens": client.total_prompt_tokens,
        "opencode_completion_tokens": client.total_completion_tokens,
        "new_candidates_attempted": sum(1 for r in records if r["round"] <= 11),
        "new_candidates_valid": sum(1 for r in records if r["round"] <= 11 and "error" not in r),
        "finalists_evaluated_oos": len(oos_results),
        "discovery_assets": discovery_assets,
        "discovery_rows": discovery_rows,
        "oos_assets": oos_assets,
        "oos_rows_with_warmup": oos_rows,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    (out / "completed.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("\nALL 10 ROUNDS + FROZEN OOS COMPLETED:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
