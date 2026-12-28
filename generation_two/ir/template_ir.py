"""Platform-agnostic Template IR separating fields, operators, params, and semantics.

Zero dependencies on WorldQuant, FastAPI, SQLite, or any private plugin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple, Union


class UnsupportedSemanticError(ValueError):
    """Raised when an adapter cannot faithfully compile or execute a template semantic."""

    def __init__(
        self,
        adapter: str,
        code: str,
        reason: str,
        detail: Optional[Dict[str, Any]] = None,
    ):
        self.adapter = adapter
        self.code = code
        self.reason = reason
        self.detail = dict(detail or {})
        super().__init__(f"[{adapter}:{code}] {reason}")


class MissingValuePolicy(str, Enum):
    """How NaN / missing values propagate through rolling and cross-sectional ops."""

    PROPAGATE = "propagate"  # NaN propagates (matches WQ nanHandling="OFF")
    FILL_ZERO = "fill_zero"  # Missing inputs treated as 0.0
    DROP = "drop"            # Drop missing observations before computing


class RankMethod(str, Enum):
    """Cross-sectional ranking semantics."""

    PCT = "pct"          # Percentile rank in [0, 1] with average ties (WQ rank())
    AVERAGE = "average"  # 1..N ordinal rank with average ties
    MIN = "min"          # 1..N competition rank (min tie)
    MAX = "max"          # 1..N max tie rank


@dataclass(frozen=True)
class WindowSpec:
    """Rolling time-window semantics."""

    strict_window: bool = True         # Require full window observations (WQ default)
    min_periods: Optional[int] = None  # Explicit minimum observations when non-strict


@dataclass(frozen=True)
class TemplateSemantics:
    """Explicit semantic contract carried alongside a logical expression tree."""

    missing_policy: MissingValuePolicy = MissingValuePolicy.PROPAGATE
    rank_method: RankMethod = RankMethod.PCT
    window_spec: WindowSpec = field(default_factory=WindowSpec)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "missing_policy": self.missing_policy.value,
            "rank_method": self.rank_method.value,
            "window_spec": {
                "strict_window": self.window_spec.strict_window,
                "min_periods": self.window_spec.min_periods,
            },
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TemplateSemantics":
        if not data:
            return cls()
        ws = data.get("window_spec") or {}
        return cls(
            missing_policy=MissingValuePolicy(data.get("missing_policy", MissingValuePolicy.PROPAGATE.value)),
            rank_method=RankMethod(data.get("rank_method", RankMethod.PCT.value)),
            window_spec=WindowSpec(
                strict_window=bool(ws.get("strict_window", True)),
                min_periods=ws.get("min_periods"),
            ),
        )


@dataclass(frozen=True)
class FieldRef:
    """Platform-independent logical data field reference."""

    name: str
    role: str = "matrix"  # "matrix" | "group" | "vector"

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": "field", "name": self.name, "role": self.role}


@dataclass(frozen=True)
class Literal:
    """Typed constant parameter (window size, scalar threshold, etc.)."""

    value: Union[int, float, str, bool]

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": "literal", "value": self.value}


@dataclass(frozen=True)
class OpCall:
    """Canonical platform-independent operator invocation."""

    op: str
    args: Tuple["ExprNode", ...] = ()
    params: Tuple[Tuple[str, Any], ...] = ()

    def params_dict(self) -> Dict[str, Any]:
        return dict(self.params)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "op",
            "op": self.op,
            "args": [a.to_dict() for a in self.args],
            "params": {k: v for k, v in self.params},
        }


ExprNode = Union[FieldRef, Literal, OpCall]


def expr_from_dict(data: Dict[str, Any]) -> ExprNode:
    kind = data.get("kind")
    if kind == "field":
        return FieldRef(name=str(data["name"]), role=str(data.get("role", "matrix")))
    if kind == "literal":
        return Literal(value=data["value"])
    if kind == "op":
        args = tuple(expr_from_dict(a) for a in data.get("args", ()))
        raw_params = data.get("params") or {}
        params = tuple(sorted(raw_params.items()))
        return OpCall(op=str(data["op"]), args=args, params=params)
    raise ValueError(f"Unknown IR node kind: {kind!r}")


@dataclass(frozen=True)
class LogicalTemplate:
    """Platform-agnostic alpha template combining expression AST and semantic contract."""

    root: ExprNode
    semantics: TemplateSemantics = field(default_factory=TemplateSemantics)
    name: str = ""
    metadata: Tuple[Tuple[str, Any], ...] = ()

    def referenced_fields(self) -> Set[str]:
        fields_out: Set[str] = set()

        def _walk(node: ExprNode) -> None:
            if isinstance(node, FieldRef):
                fields_out.add(node.name)
            elif isinstance(node, OpCall):
                for arg in node.args:
                    _walk(arg)

        _walk(self.root)
        return fields_out

    def referenced_operators(self) -> Set[str]:
        ops_out: Set[str] = set()

        def _walk(node: ExprNode) -> None:
            if isinstance(node, OpCall):
                ops_out.add(node.op)
                for arg in node.args:
                    _walk(arg)

        _walk(self.root)
        return ops_out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "root": self.root.to_dict(),
            "semantics": self.semantics.to_dict(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LogicalTemplate":
        return cls(
            root=expr_from_dict(data["root"]),
            semantics=TemplateSemantics.from_dict(data.get("semantics")),
            name=str(data.get("name", "")),
            metadata=tuple(sorted((data.get("metadata") or {}).items())),
        )


# ---------------------------------------------------------------------------
# Lightweight FASTEXPR -> LogicalTemplate parser (stdlib only, no WQ deps)
# ---------------------------------------------------------------------------

_FASTEXPR_TO_CANONICAL_OP: Dict[str, str] = {
    "rank": "cs_rank",
    "zscore": "cs_zscore",
    "ts_mean": "ts_mean",
    "ts_std_dev": "ts_std",
    "ts_std": "ts_std",
    "ts_delta": "ts_delta",
    "ts_delay": "ts_delay",
    "ts_corr": "ts_corr",
    "ts_sum": "ts_sum",
    "ts_min": "ts_min",
    "ts_max": "ts_max",
    "group_neutralize": "group_neutralize",
    "abs": "abs",
    "log": "log",
    "sign": "sign",
    "signed_power": "signed_power",
    "winsorize": "winsorize",
}

_BINARY_TO_CANONICAL_OP: Dict[str, str] = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "^": "pow",
}

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<NUMBER>\d+(?:\.\d+)?)|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)|(?P<OP>[+\-*/^(),=]))"
)


def _tokenize(expr: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected character {expr[pos]!r} at position {pos} in {expr!r}")
        kind = m.lastgroup or ""
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


class _ExprParser:
    def __init__(self, tokens: List[Tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected_val: Optional[str] = None) -> Tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if expected_val is not None and tok[1] != expected_val:
            raise ValueError(f"Expected {expected_val!r}, got {tok[1]!r}")
        self.pos += 1
        return tok

    def parse(self) -> ExprNode:
        node = self._parse_add_sub()
        if self._peek() is not None:
            raise ValueError(f"Unexpected trailing token: {self._peek()!r}")
        return node

    def _parse_add_sub(self) -> ExprNode:
        left = self._parse_mul_div()
        while (tok := self._peek()) is not None and tok[1] in ("+", "-"):
            op = self._consume()[1]
            right = self._parse_mul_div()
            left = OpCall(op=_BINARY_TO_CANONICAL_OP[op], args=(left, right))
        return left

    def _parse_mul_div(self) -> ExprNode:
        left = self._parse_unary()
        while (tok := self._peek()) is not None and tok[1] in ("*", "/", "^"):
            op = self._consume()[1]
            right = self._parse_unary()
            left = OpCall(op=_BINARY_TO_CANONICAL_OP[op], args=(left, right))
        return left

    def _parse_unary(self) -> ExprNode:
        tok = self._peek()
        if tok is not None and tok[1] == "-":
            self._consume("-")
            return OpCall(op="neg", args=(self._parse_unary(),))
        if tok is not None and tok[1] == "+":
            self._consume("+")
            return self._parse_unary()
        return self._parse_primary()

    def _parse_primary(self) -> ExprNode:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        kind, val = tok
        if val == "(":
            self._consume("(")
            inner = self._parse_add_sub()
            self._consume(")")
            return inner
        if kind == "NUMBER":
            self._consume()
            return Literal(float(val) if "." in val else int(val))
        if kind == "IDENT":
            self._consume()
            if self._peek() is not None and self._peek()[1] == "(":
                self._consume("(")
                args: List[ExprNode] = []
                params: List[Tuple[str, Any]] = []
                if self._peek() is not None and self._peek()[1] != ")":
                    while True:
                        # Check named parameter: ident = value
                        if (
                            self._peek() is not None
                            and self._peek()[0] == "IDENT"
                            and self.pos + 1 < len(self.tokens)
                            and self.tokens[self.pos + 1][1] == "="
                        ):
                            pname = self._consume()[1]
                            self._consume("=")
                            pval_node = self._parse_add_sub()
                            if isinstance(pval_node, Literal):
                                params.append((pname, pval_node.value))
                            elif isinstance(pval_node, FieldRef):
                                params.append((pname, pval_node.name))
                            else:
                                params.append((pname, pval_node))
                        else:
                            args.append(self._parse_add_sub())
                        if self._peek() is not None and self._peek()[1] == ",":
                            self._consume(",")
                            continue
                        break
                self._consume(")")
                canonical = _FASTEXPR_TO_CANONICAL_OP.get(val, val)
                return OpCall(op=canonical, args=tuple(args), params=tuple(params))
            return FieldRef(name=val)
        raise ValueError(f"Unexpected token: {tok!r}")


def parse_fastexpr_to_ir(
    expr: str,
    *,
    semantics: Optional[TemplateSemantics] = None,
    name: str = "",
) -> LogicalTemplate:
    """Lift a FASTEXPR string into a platform-agnostic :class:`LogicalTemplate`."""
    text = (expr or "").strip()
    if not text:
        raise ValueError("Expression cannot be empty")
    tokens = _tokenize(text)
    root = _ExprParser(tokens).parse()
    return LogicalTemplate(root=root, semantics=semantics or TemplateSemantics(), name=name)
