"""AlphaLens Modified backtest & tear-sheet adapter (zero WorldQuant dependency).

Evaluates any platform-agnostic :class:`LogicalTemplate` on a
``multifactor-research`` :class:`PanelDataset`, computing RankIC (Spearman IC),
ICIR, IC win rate, quantile mean returns, and long-short tear-sheet series.

When ``alphalens_modify`` (from ``zxy-tech/multifactor-research``) and ``pandas``
are installed in the environment, delegates daily RankIC calculation directly to
``alphalens_modify.daily_ic``; otherwise uses an equivalent pure-stdlib Spearman
RankIC + quantile evaluator so offline tests and lightweight deployments work
out of the box.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..ir.template_ir import LogicalTemplate
from .base import BacktestOutcome, BacktestRequest, CompiledTemplate
from .local import LocalBacktestAdapter, Matrix, PanelDataset, _isnan


def _spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 3:
        return math.nan

    def _ranks(vals: Sequence[float]) -> List[float]:
        indexed = sorted(enumerate(vals), key=lambda p: p[1])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i + 1
            while j < n and indexed[j][1] == indexed[i][1]:
                j += 1
            avg = 0.5 * ((i + 1) + j)
            for k in range(i, j):
                out[indexed[k][0]] = avg
            i = j
        return out

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return (num / (dx * dy)) if (dx > 0.0 and dy > 0.0) else math.nan


def _has_alphalens_modify() -> bool:
    try:
        import alphalens_modify  # noqa: F401
        import pandas  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class AlphaLensTearSheet:
    """JSON-serializable tear-sheet consumed by the AlphaLens Modified frontend."""

    expression: str
    engine: str  # "alphalens_modify" | "stdlib_rankic"
    periods: List[int]
    quantiles: int
    delay: int
    n_dates: int
    n_assets: int
    ic_summary: Dict[str, Dict[str, float]] = field(default_factory=dict)
    ic_series: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    quantile_returns: Dict[str, List[float]] = field(default_factory=dict)
    long_short_curve: List[Dict[str, Any]] = field(default_factory=list)
    outcome: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expression": self.expression,
            "engine": self.engine,
            "periods": self.periods,
            "quantiles": self.quantiles,
            "delay": self.delay,
            "n_dates": self.n_dates,
            "n_assets": self.n_assets,
            "ic_summary": self.ic_summary,
            "ic_series": self.ic_series,
            "quantile_returns": self.quantile_returns,
            "long_short_curve": self.long_short_curve,
            "outcome": self.outcome,
        }


class AlphaLensModifyAdapter:
    """BacktestAdapter powered by ``multifactor-research`` data and ``alphalens_modify``."""

    name = "alphalens_modify"

    def __init__(
        self,
        dataset: PanelDataset,
        *,
        periods: Sequence[int] = (1, 5, 10, 20),
        quantiles: int = 5,
        field_map: Optional[Dict[str, str]] = None,
    ):
        self.dataset = dataset
        self.periods = [int(p) for p in periods]
        self.quantiles = max(2, int(quantiles))
        self._local = LocalBacktestAdapter(dataset=dataset, field_map=field_map)

    def capabilities(self) -> Dict[str, Any]:
        caps = self._local.capabilities()
        caps.update({
            "adapter": self.name,
            "alphalens_modify_installed": _has_alphalens_modify(),
            "periods": list(self.periods),
            "quantiles": self.quantiles,
            "fields": sorted(self.dataset.fields.keys()),
            "groups": sorted(self.dataset.groups.keys()),
            "n_dates": self.dataset.n_dates,
            "n_assets": self.dataset.n_assets,
        })
        return caps

    def compile(
        self,
        template: LogicalTemplate,
        request: Optional[BacktestRequest] = None,
    ) -> CompiledTemplate:
        compiled = self._local.compile(template, request)
        return CompiledTemplate(
            adapter=self.name,
            target_repr=compiled.target_repr,
            field_mapping=compiled.field_mapping,
            warnings=compiled.warnings,
        )

    def run(self, request: BacktestRequest) -> BacktestOutcome:
        sheet = self.evaluate_tearsheet(
            request.template,
            expression=request.template.name or "logical_template",
            delay=request.delay,
            truncation=request.truncation,
        )
        out = sheet.outcome
        return BacktestOutcome(
            adapter=self.name,
            success=bool(out.get("success", False)),
            sharpe=float(out.get("sharpe", 0.0)),
            fitness=float(out.get("fitness", 0.0)),
            turnover=float(out.get("turnover", 0.0)),
            returns=float(out.get("returns", 0.0)),
            drawdown=float(out.get("drawdown", 0.0)),
            long_count=int(out.get("long_count", 0)),
            short_count=int(out.get("short_count", 0)),
            compiled_expr=sheet.expression,
            error_message=str(out.get("error_message", "")),
            raw_data=sheet.to_dict(),
        )

    def evaluate_tearsheet(
        self,
        template: LogicalTemplate,
        *,
        expression: str = "",
        periods: Optional[Sequence[int]] = None,
        quantiles: Optional[int] = None,
        delay: int = 1,
        truncation: float = 0.08,
    ) -> AlphaLensTearSheet:
        ds = self.dataset
        horizons = [int(p) for p in (periods or self.periods) if int(p) > 0]
        q_count = max(2, int(quantiles or self.quantiles))
        lag = max(0, int(delay))

        signal = self._local.evaluate_signal(template, ds)
        local_outcome = self._local.run(
            BacktestRequest(template=template, delay=lag, truncation=truncation)
        )

        # Compute daily RankIC via installed alphalens_modify if available, else stdlib Spearman
        engine_used = "stdlib_rankic"
        ic_series: Dict[str, List[Dict[str, Any]]] = {}
        ic_summary: Dict[str, Dict[str, float]] = {}

        if _has_alphalens_modify():
            try:
                import alphalens_modify as al
                import pandas as pd

                idx = pd.to_datetime(ds.dates)
                fac_df = pd.DataFrame(signal, index=idx, columns=list(ds.assets))
                px_df = pd.DataFrame(ds.fields["close"], index=idx, columns=list(ds.assets))
                ic_df = al.daily_ic(fac_df, px_df, periods=tuple(horizons), lag=lag)
                engine_used = "alphalens_modify"
                for h in horizons:
                    col_key = f"{h}D" if f"{h}D" in ic_df.columns else h
                    series_vals = ic_df[col_key] if col_key in ic_df.columns else []
                    pts = []
                    valid_vals = []
                    for dt_val, v in series_vals.items():
                        fv = float(v) if v is not None and not math.isnan(float(v)) else None
                        if fv is not None:
                            valid_vals.append(fv)
                        pts.append({"date": str(dt_val)[:10], "ic": round(fv, 5) if fv is not None else None})
                    ic_series[f"{h}D"] = pts
                    ic_summary[f"{h}D"] = self._summarize_ic(valid_vals)
            except Exception:
                ic_series.clear()
                ic_summary.clear()
                engine_used = "stdlib_rankic"

        if not ic_series:
            close = ds.fields["close"]
            t_len, n_len = ds.n_dates, ds.n_assets
            for h in horizons:
                pts = []
                valid_vals = []
                for t in range(t_len):
                    t_start = t + lag
                    t_end = t_start + h
                    if t_end >= t_len:
                        break
                    xs, ys = [], []
                    for i in range(n_len):
                        s_i = signal[t][i]
                        p0 = close[t_start][i]
                        p1 = close[t_end][i]
                        if not _isnan(s_i) and not _isnan(p0) and not _isnan(p1) and p0 > 0.0:
                            xs.append(s_i)
                            ys.append((p1 - p0) / p0)
                    ic = _spearman_corr(xs, ys)
                    if not math.isnan(ic):
                        valid_vals.append(ic)
                        pts.append({"date": ds.dates[t], "ic": round(ic, 5)})
                ic_series[f"{h}D"] = pts
                ic_summary[f"{h}D"] = self._summarize_ic(valid_vals)

        quantile_returns = self._compute_quantile_returns(signal, ds, horizons, q_count, lag)
        ls_curve = self._compute_long_short_curve(signal, ds, q_count, lag)

        return AlphaLensTearSheet(
            expression=expression or template.name or "logical_template",
            engine=engine_used,
            periods=horizons,
            quantiles=q_count,
            delay=lag,
            n_dates=ds.n_dates,
            n_assets=ds.n_assets,
            ic_summary=ic_summary,
            ic_series=ic_series,
            quantile_returns=quantile_returns,
            long_short_curve=ls_curve,
            outcome={
                "success": local_outcome.success,
                "sharpe": local_outcome.sharpe,
                "fitness": local_outcome.fitness,
                "turnover": local_outcome.turnover,
                "returns": local_outcome.returns,
                "drawdown": local_outcome.drawdown,
                "long_count": local_outcome.long_count,
                "short_count": local_outcome.short_count,
                "error_message": local_outcome.error_message,
            },
        )

    @staticmethod
    def _summarize_ic(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"mean": 0.0, "std": 0.0, "icir": 0.0, "win_rate": 0.0, "count": 0}
        n = len(vals)
        mu = sum(vals) / n
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
        icir = (mu / sd) if sd > 0.0 else 0.0
        win = sum(1 for v in vals if v > 0.0) / n
        return {
            "mean": round(mu, 5),
            "std": round(sd, 5),
            "icir": round(icir, 4),
            "win_rate": round(win, 4),
            "count": n,
        }

    @staticmethod
    def _compute_quantile_returns(
        signal: Matrix,
        ds: PanelDataset,
        horizons: List[int],
        q_count: int,
        lag: int,
    ) -> Dict[str, List[float]]:
        close = ds.fields["close"]
        t_len, n_len = ds.n_dates, ds.n_assets
        out: Dict[str, List[float]] = {}
        for h in horizons:
            sums = [0.0] * q_count
            counts = [0] * q_count
            for t in range(t_len):
                t0 = t + lag
                t1 = t0 + h
                if t1 >= t_len:
                    break
                pairs = []
                for i in range(n_len):
                    s_i = signal[t][i]
                    p0, p1 = close[t0][i], close[t1][i]
                    if not _isnan(s_i) and not _isnan(p0) and not _isnan(p1) and p0 > 0.0:
                        pairs.append((s_i, (p1 - p0) / p0))
                if len(pairs) < q_count:
                    continue
                pairs.sort(key=lambda p: p[0])
                m = len(pairs)
                for idx, (_, ret) in enumerate(pairs):
                    q = min(q_count - 1, (idx * q_count) // m)
                    sums[q] += ret
                    counts[q] += 1
            out[f"{h}D"] = [
                round((sums[q] / counts[q]) * 10000.0, 2) if counts[q] else 0.0  # bps
                for q in range(q_count)
            ]
        return out

    @staticmethod
    def _compute_long_short_curve(
        signal: Matrix,
        ds: PanelDataset,
        q_count: int,
        lag: int,
    ) -> List[Dict[str, Any]]:
        close = ds.fields["close"]
        t_len, n_len = ds.n_dates, ds.n_assets
        cum = 0.0
        curve: List[Dict[str, Any]] = []
        for t in range(t_len):
            t0 = t + lag
            t1 = t0 + 1
            if t1 >= t_len:
                break
            pairs = []
            for i in range(n_len):
                s_i = signal[t][i]
                p0, p1 = close[t0][i], close[t1][i]
                if not _isnan(s_i) and not _isnan(p0) and not _isnan(p1) and p0 > 0.0:
                    pairs.append((s_i, (p1 - p0) / p0))
            if len(pairs) < q_count:
                continue
            pairs.sort(key=lambda p: p[0])
            bucket_size = max(1, len(pairs) // q_count)
            short_ret = sum(r for _, r in pairs[:bucket_size]) / bucket_size
            long_ret = sum(r for _, r in pairs[-bucket_size:]) / bucket_size
            spread = long_ret - short_ret
            cum += spread
            curve.append({"date": ds.dates[t], "daily": round(spread, 6), "cum": round(cum, 6)})
        return curve
