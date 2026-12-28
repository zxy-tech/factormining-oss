"""Local zero-network panel backtest adapter sharing the platform-agnostic Template IR.

Evaluates the exact same :class:`LogicalTemplate` on a local cross-sectional x
time-series :class:`PanelDataset`, honoring time-window, missing-value, and
cross-sectional ranking semantics explicitly, and rejecting unsupported
semantics or operators with :class:`UnsupportedSemanticError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..ir.template_ir import (
    ExprNode,
    FieldRef,
    Literal,
    LogicalTemplate,
    MissingValuePolicy,
    OpCall,
    RankMethod,
    UnsupportedSemanticError,
)
from .base import BacktestOutcome, BacktestRequest, CompiledTemplate

Matrix = List[List[float]]  # shape: [T][N] (dates x assets)

_SUPPORTED_OPS = {
    "cs_rank",
    "cs_zscore",
    "ts_mean",
    "ts_std",
    "ts_delta",
    "ts_delay",
    "ts_corr",
    "ts_sum",
    "ts_min",
    "ts_max",
    "group_neutralize",
    "add",
    "sub",
    "mul",
    "div",
    "pow",
    "neg",
    "abs",
    "log",
    "sign",
    "signed_power",
}

_WINDOW_OPS = {"ts_mean", "ts_std", "ts_delta", "ts_delay", "ts_corr", "ts_sum", "ts_min", "ts_max"}


def _isnan(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


@dataclass
class PanelDataset:
    """In-memory cross-sectional x time-series panel for local offline backtesting.

    ``fields`` maps logical field name -> 2D matrix of shape ``[T][N]`` (floats or ``math.nan``).
    ``groups`` optionally maps group field name (e.g. ``"industry"``) -> 2D matrix of group labels ``[T][N]``.
    ``forward_returns`` is a ``[T][N]`` matrix of asset returns (if omitted, derived from ``close``).
    """

    dates: Sequence[str]
    assets: Sequence[str]
    fields: Dict[str, Matrix]
    groups: Dict[str, List[List[str]]] = field(default_factory=dict)
    forward_returns: Optional[Matrix] = None

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    @property
    def n_assets(self) -> int:
        return len(self.assets)

    def resolve_returns(self) -> Matrix:
        if self.forward_returns is not None:
            return self.forward_returns
        if "returns" in self.fields:
            return self.fields["returns"]
        if "close" not in self.fields:
            raise ValueError("PanelDataset requires 'forward_returns', 'returns', or 'close'.")
        close = self.fields["close"]
        t_len, n_len = self.n_dates, self.n_assets
        rets: Matrix = [[math.nan] * n_len for _ in range(t_len)]
        for t in range(1, t_len):
            for i in range(n_len):
                p0, p1 = close[t - 1][i], close[t][i]
                if not _isnan(p0) and not _isnan(p1) and p0 != 0.0:
                    rets[t][i] = (p1 - p0) / p0
        return rets


class LocalBacktestAdapter:
    """Second backtest adapter: deterministic local panel evaluator & portfolio simulator."""

    name = "local"

    def __init__(
        self,
        dataset: Optional[PanelDataset] = None,
        *,
        field_map: Optional[Dict[str, str]] = None,
        annualization: float = 252.0,
    ):
        self.dataset = dataset
        self._field_map: Dict[str, str] = dict(field_map or {})
        self.annualization = float(annualization)

    def capabilities(self) -> Dict[str, Any]:
        return {
            "adapter": self.name,
            "operators": sorted(_SUPPORTED_OPS),
            "missing_policies": [MissingValuePolicy.PROPAGATE.value, MissingValuePolicy.FILL_ZERO.value],
            "rank_methods": [RankMethod.PCT.value, RankMethod.AVERAGE.value],
            "strict_window_only": False,
        }

    def compile(
        self,
        template: LogicalTemplate,
        request: Optional[BacktestRequest] = None,
    ) -> CompiledTemplate:
        sem = template.semantics

        if sem.missing_policy == MissingValuePolicy.DROP:
            raise UnsupportedSemanticError(
                self.name,
                "unsupported_missing_policy",
                "LocalBacktestAdapter does not support DROP missing-value policy (use PROPAGATE or FILL_ZERO).",
                {"missing_policy": sem.missing_policy.value},
            )

        if "cs_rank" in template.referenced_operators() and sem.rank_method not in (
            RankMethod.PCT,
            RankMethod.AVERAGE,
        ):
            raise UnsupportedSemanticError(
                self.name,
                "unsupported_rank_method",
                f"LocalBacktestAdapter supports PCT and AVERAGE ranking, not {sem.rank_method.value!r}.",
                {"rank_method": sem.rank_method.value},
            )

        mapping: Dict[str, str] = {}
        self._validate_node(template.root, mapping)
        return CompiledTemplate(
            adapter=self.name,
            target_repr=template,
            field_mapping=mapping,
        )

    def _validate_node(self, node: ExprNode, mapping: Dict[str, str]) -> None:
        if isinstance(node, FieldRef):
            mapped = self._field_map.get(node.name, node.name)
            mapping[node.name] = mapped
            if self.dataset is not None:
                if mapped not in self.dataset.fields and mapped not in self.dataset.groups:
                    raise UnsupportedSemanticError(
                        self.name,
                        "missing_field",
                        f"Field {node.name!r} (mapped to {mapped!r}) is not present in local PanelDataset.",
                        {"field": node.name, "mapped": mapped},
                    )
            return
        if isinstance(node, Literal):
            return
        if isinstance(node, OpCall):
            if node.op not in _SUPPORTED_OPS:
                raise UnsupportedSemanticError(
                    self.name,
                    "unsupported_operator",
                    f"Operator {node.op!r} is not supported by LocalBacktestAdapter.",
                    {"operator": node.op},
                )
            if node.op in _WINDOW_OPS:
                if len(node.args) < 2:
                    raise UnsupportedSemanticError(self.name, "invalid_window", f"{node.op} requires window arg")
                win = node.args[-1]
                if not isinstance(win, Literal) or isinstance(win.value, bool) or not isinstance(win.value, int) or win.value <= 0:
                    raise UnsupportedSemanticError(
                        self.name,
                        "invalid_window",
                        f"Window operator {node.op!r} requires a positive integer window, got {win!r}.",
                    )
            for arg in node.args:
                self._validate_node(arg, mapping)
            return
        raise UnsupportedSemanticError(self.name, "unsupported_node", f"Unsupported node {type(node).__name__}")

    def evaluate_signal(self, template: LogicalTemplate, dataset: Optional[PanelDataset] = None) -> Matrix:
        """Compile and evaluate ``template`` into a ``[T][N]`` signal matrix."""
        ds = dataset or self.dataset
        if ds is None:
            raise RuntimeError("LocalBacktestAdapter requires a PanelDataset to evaluate signals.")
        prev = self.dataset
        self.dataset = ds
        try:
            self.compile(template)
            return self._eval(template.root, ds, template.semantics)
        finally:
            self.dataset = prev

    def run(self, request: BacktestRequest) -> BacktestOutcome:
        if self.dataset is None:
            raise RuntimeError("LocalBacktestAdapter has no injected PanelDataset.")
        compiled = self.compile(request.template, request)
        signal = self._eval(request.template.root, self.dataset, request.template.semantics)
        return self._simulate_portfolio(signal, self.dataset, request, compiled)

    # ------------------------------------------------------------------ evaluator
    def _eval(self, node: ExprNode, ds: PanelDataset, sem) -> Matrix:
        t_len, n_len = ds.n_dates, ds.n_assets
        if isinstance(node, FieldRef):
            mapped = self._field_map.get(node.name, node.name)
            raw = ds.fields[mapped]
            if sem.missing_policy == MissingValuePolicy.FILL_ZERO:
                return [[0.0 if _isnan(v) else float(v) for v in row] for row in raw]
            return [[math.nan if _isnan(v) else float(v) for v in row] for row in raw]

        if isinstance(node, Literal):
            val = float(node.value)
            return [[val] * n_len for _ in range(t_len)]

        if isinstance(node, OpCall):
            op = node.op
            if op == "neg":
                a = self._eval(node.args[0], ds, sem)
                return [[math.nan if _isnan(x) else -x for x in row] for row in a]
            if op == "abs":
                a = self._eval(node.args[0], ds, sem)
                return [[math.nan if _isnan(x) else abs(x) for x in row] for row in a]
            if op == "sign":
                a = self._eval(node.args[0], ds, sem)
                return [[math.nan if _isnan(x) else (1.0 if x > 0 else (-1.0 if x < 0 else 0.0)) for x in row] for row in a]
            if op == "log":
                a = self._eval(node.args[0], ds, sem)
                return [[math.nan if (_isnan(x) or x <= 0.0) else math.log(x) for x in row] for row in a]
            if op in ("add", "sub", "mul", "div", "pow", "signed_power"):
                a = self._eval(node.args[0], ds, sem)
                b = self._eval(node.args[1], ds, sem)
                return self._eval_binary(op, a, b)
            if op == "cs_rank":
                a = self._eval(node.args[0], ds, sem)
                return self._eval_cs_rank(a, sem.rank_method)
            if op == "cs_zscore":
                a = self._eval(node.args[0], ds, sem)
                return self._eval_cs_zscore(a)
            if op == "group_neutralize":
                a = self._eval(node.args[0], ds, sem)
                grp_arg = node.args[1]
                grp_name = grp_arg.name if isinstance(grp_arg, FieldRef) else str(grp_arg.value)
                mapped_grp = self._field_map.get(grp_name, grp_name)
                if mapped_grp not in ds.groups:
                    raise UnsupportedSemanticError(
                        self.name, "missing_group", f"Group field {mapped_grp!r} not in dataset.groups."
                    )
                return self._eval_group_neutralize(a, ds.groups[mapped_grp])
            if op in _WINDOW_OPS:
                win = int(node.args[-1].value)
                min_p = win if sem.window_spec.strict_window else max(1, int(sem.window_spec.min_periods or 1))
                if op == "ts_corr":
                    a = self._eval(node.args[0], ds, sem)
                    b = self._eval(node.args[1], ds, sem)
                    return self._eval_ts_corr(a, b, win, min_p)
                a = self._eval(node.args[0], ds, sem)
                return self._eval_ts_unary(op, a, win, min_p)

        raise UnsupportedSemanticError(self.name, "unsupported_operator", f"Cannot evaluate {node!r}")

    @staticmethod
    def _eval_binary(op: str, a: Matrix, b: Matrix) -> Matrix:
        out: Matrix = []
        for ra, rb in zip(a, b):
            row: List[float] = []
            for x, y in zip(ra, rb):
                if _isnan(x) or _isnan(y):
                    row.append(math.nan)
                elif op == "add":
                    row.append(x + y)
                elif op == "sub":
                    row.append(x - y)
                elif op == "mul":
                    row.append(x * y)
                elif op == "div":
                    row.append(math.nan if y == 0.0 else x / y)
                elif op == "pow":
                    try:
                        row.append(math.pow(x, y))
                    except ValueError:
                        row.append(math.nan)
                elif op == "signed_power":
                    s = 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)
                    row.append(s * (abs(x) ** y) if abs(x) > 0 else 0.0)
            out.append(row)
        return out

    @staticmethod
    def _eval_cs_rank(a: Matrix, method: RankMethod) -> Matrix:
        """Cross-sectional rank preserving NaNs; PCT matches WorldQuant rank() in [0, 1]."""
        out: Matrix = []
        for row in a:
            valid = [(i, v) for i, v in enumerate(row) if not _isnan(v)]
            res = [math.nan] * len(row)
            m = len(valid)
            if m == 0:
                out.append(res)
                continue
            valid.sort(key=lambda pair: pair[1])
            # Average tie ranks (1-based)
            idx = 0
            while idx < m:
                j = idx + 1
                while j < m and valid[j][1] == valid[idx][1]:
                    j += 1
                avg_rank = 0.5 * ((idx + 1) + j)  # 1-based average rank
                for k in range(idx, j):
                    orig_i = valid[k][0]
                    if method == RankMethod.PCT:
                        res[orig_i] = 0.5 if m == 1 else (avg_rank - 1.0) / (m - 1.0)
                    else:
                        res[orig_i] = avg_rank
                idx = j
            out.append(res)
        return out

    @staticmethod
    def _eval_cs_zscore(a: Matrix) -> Matrix:
        out: Matrix = []
        for row in a:
            vals = [v for v in row if not _isnan(v)]
            if len(vals) < 2:
                out.append([math.nan] * len(row))
                continue
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
            sd = math.sqrt(var)
            if sd == 0.0:
                out.append([0.0 if not _isnan(v) else math.nan for v in row])
            else:
                out.append([math.nan if _isnan(v) else (v - mu) / sd for v in row])
        return out

    @staticmethod
    def _eval_group_neutralize(a: Matrix, groups: List[List[str]]) -> Matrix:
        out: Matrix = []
        for row, grow in zip(a, groups):
            buckets: Dict[str, List[float]] = {}
            for v, g in zip(row, grow):
                if not _isnan(v) and g:
                    buckets.setdefault(g, []).append(v)
            means = {g: sum(vs) / len(vs) for g, vs in buckets.items() if vs}
            out.append([
                math.nan if (_isnan(v) or g not in means) else (v - means[g])
                for v, g in zip(row, grow)
            ])
        return out

    @staticmethod
    def _eval_ts_unary(op: str, a: Matrix, win: int, min_p: int) -> Matrix:
        t_len = len(a)
        n_len = len(a[0]) if t_len else 0
        out: Matrix = [[math.nan] * n_len for _ in range(t_len)]
        for t in range(t_len):
            for i in range(n_len):
                if op == "ts_delay":
                    out[t][i] = a[t - win][i] if t >= win else math.nan
                    continue
                if op == "ts_delta":
                    if t >= win and not _isnan(a[t][i]) and not _isnan(a[t - win][i]):
                        out[t][i] = a[t][i] - a[t - win][i]
                    continue
                start = max(0, t - win + 1)
                slice_vals = [a[k][i] for k in range(start, t + 1)]
                valid = [v for v in slice_vals if not _isnan(v)]
                if len(valid) < min_p or (min_p == win and len(slice_vals) < win):
                    continue
                if op == "ts_mean":
                    out[t][i] = sum(valid) / len(valid)
                elif op == "ts_sum":
                    out[t][i] = sum(valid)
                elif op == "ts_min":
                    out[t][i] = min(valid)
                elif op == "ts_max":
                    out[t][i] = max(valid)
                elif op == "ts_std":
                    if len(valid) < 2:
                        continue
                    mu = sum(valid) / len(valid)
                    var = sum((v - mu) ** 2 for v in valid) / (len(valid) - 1)
                    out[t][i] = math.sqrt(var)
        return out

    @staticmethod
    def _eval_ts_corr(a: Matrix, b: Matrix, win: int, min_p: int) -> Matrix:
        t_len = len(a)
        n_len = len(a[0]) if t_len else 0
        out: Matrix = [[math.nan] * n_len for _ in range(t_len)]
        for t in range(t_len):
            start = max(0, t - win + 1)
            for i in range(n_len):
                pairs = [
                    (a[k][i], b[k][i])
                    for k in range(start, t + 1)
                    if not _isnan(a[k][i]) and not _isnan(b[k][i])
                ]
                if len(pairs) < max(2, min_p) or (min_p == win and (t - start + 1) < win):
                    continue
                xs = [p[0] for p in pairs]
                ys = [p[1] for p in pairs]
                mx = sum(xs) / len(xs)
                my = sum(ys) / len(ys)
                num = sum((x - mx) * (y - my) for x, y in pairs)
                dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
                dy = math.sqrt(sum((y - my) ** 2 for y in ys))
                out[t][i] = (num / (dx * dy)) if (dx > 0 and dy > 0) else math.nan
        return out

    # -------------------------------------------------------- portfolio simulation
    def _simulate_portfolio(
        self,
        signal: Matrix,
        ds: PanelDataset,
        request: BacktestRequest,
        compiled: CompiledTemplate,
    ) -> BacktestOutcome:
        rets = ds.resolve_returns()
        t_len, n_len = ds.n_dates, ds.n_assets
        delay = max(0, int(request.delay))
        trunc = float(request.truncation or 0.0)

        prev_weights = [0.0] * n_len
        daily_pnl: List[float] = []
        daily_turnover: List[float] = []
        long_counts: List[int] = []
        short_counts: List[int] = []

        for t in range(delay, t_len):
            src = signal[t - delay]
            valid = [(i, v) for i, v in enumerate(src) if not _isnan(v)]
            if len(valid) < 2:
                continue
            mean_v = sum(v for _, v in valid) / len(valid)
            centered = [0.0] * n_len
            for i, v in valid:
                centered[i] = v - mean_v
            gross = sum(abs(w) for w in centered)
            if gross <= 0.0:
                continue
            weights = [w / gross for w in centered]
            if trunc > 0.0:
                weights = [max(-trunc, min(trunc, w)) for w in weights]
                gross2 = sum(abs(w) for w in weights)
                if gross2 > 0.0:
                    weights = [w / gross2 for w in weights]

            # Realized PnL against period-t returns
            pnl = 0.0
            valid_ret = False
            for i in range(n_len):
                r_i = rets[t][i]
                if not _isnan(r_i):
                    pnl += weights[i] * r_i
                    valid_ret = True
            if not valid_ret:
                continue

            to = sum(abs(weights[i] - prev_weights[i]) for i in range(n_len))
            prev_weights = weights
            daily_pnl.append(pnl)
            daily_turnover.append(to)
            long_counts.append(sum(1 for w in weights if w > 0.0))
            short_counts.append(sum(1 for w in weights if w < 0.0))

        if len(daily_pnl) < 2:
            return BacktestOutcome(
                adapter=self.name,
                success=False,
                compiled_expr=request.template.name or "ir_template",
                error_message="insufficient valid backtest periods",
            )

        mean_r = sum(daily_pnl) / len(daily_pnl)
        var_r = sum((r - mean_r) ** 2 for r in daily_pnl) / (len(daily_pnl) - 1)
        std_r = math.sqrt(var_r)
        sharpe = (mean_r / std_r) * math.sqrt(self.annualization) if std_r > 0.0 else 0.0
        ann_return = mean_r * self.annualization
        avg_to = sum(daily_turnover) / len(daily_turnover)

        # Max drawdown on cumulative PnL
        equity = 0.0
        peak = 0.0
        max_dd = 0.0
        for r in daily_pnl:
            equity += r
            if equity > peak:
                peak = equity
            dd = peak - equity
            if dd > max_dd:
                max_dd = dd

        fitness = sharpe * math.sqrt(abs(ann_return) / max(avg_to, 0.125)) if sharpe > 0 else 0.0
        return BacktestOutcome(
            adapter=self.name,
            success=True,
            sharpe=round(sharpe, 6),
            fitness=round(fitness, 6),
            turnover=round(avg_to, 6),
            returns=round(ann_return, 6),
            drawdown=round(max_dd, 6),
            long_count=round(sum(long_counts) / len(long_counts)),
            short_count=round(sum(short_counts) / len(short_counts)),
            compiled_expr=request.template.name or "ir_template",
            raw_data={"periods": len(daily_pnl), "field_mapping": compiled.field_mapping},
        )
