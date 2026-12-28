"""Platform-agnostic backtest adapter contract and injectable registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from ..ir.template_ir import LogicalTemplate


@dataclass
class BacktestRequest:
    """Platform-independent backtest execution request."""

    template: LogicalTemplate
    region: str = "USA"
    universe: str = "TOP3000"
    delay: int = 1
    decay: int = 0
    neutralization: str = "INDUSTRY"
    truncation: float = 0.08
    test_period: str = "P1Y0M0D"
    simulation_mode: str = "FULL"
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CompiledTemplate:
    """Adapter-specific compilation artifact produced from a :class:`LogicalTemplate`."""

    adapter: str
    target_repr: Any
    field_mapping: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


@dataclass
class BacktestOutcome:
    """Standardized backtest result returned by every platform adapter."""

    adapter: str
    success: bool
    sharpe: float = 0.0
    fitness: float = 0.0
    turnover: float = 0.0
    returns: float = 0.0
    drawdown: float = 0.0
    long_count: int = 0
    short_count: int = 0
    compiled_expr: str = ""
    error_message: str = ""
    alpha_id: str = ""
    checks: List[Dict[str, Any]] = field(default_factory=list)
    raw_data: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class BacktestAdapter(Protocol):
    """Contract implemented by WorldQuant, local, and third-party backtest adapters."""

    name: str

    def capabilities(self) -> Dict[str, Any]: ...

    def compile(
        self,
        template: LogicalTemplate,
        request: Optional[BacktestRequest] = None,
    ) -> CompiledTemplate: ...

    def run(self, request: BacktestRequest) -> BacktestOutcome: ...


class AdapterRegistry:
    """Injectable registry mapping adapter names to :class:`BacktestAdapter` instances."""

    def __init__(self) -> None:
        self._adapters: Dict[str, BacktestAdapter] = {}
        self._default: Optional[str] = None

    def register(self, adapter: BacktestAdapter, *, default: bool = False) -> None:
        self._adapters[adapter.name] = adapter
        if default or self._default is None:
            self._default = adapter.name

    def get(self, name: Optional[str] = None) -> BacktestAdapter:
        key = name or self._default
        if not key or key not in self._adapters:
            raise KeyError(f"Unknown backtest adapter: {key!r} (registered: {sorted(self._adapters)})")
        return self._adapters[key]

    def names(self) -> List[str]:
        return sorted(self._adapters)

    def has(self, name: str) -> bool:
        return name in self._adapters
