"""Versioned plugin contract for independent private strategy & prompt repos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

PLUGIN_API_VERSION = "1.0"


class PluginLoadError(RuntimeError):
    """Raised when a plugin fails API compatibility validation or loading."""


@dataclass(frozen=True)
class PluginMetadata:
    """Declarative metadata exposed by every plugin."""

    name: str
    version: str
    api_version: str = PLUGIN_API_VERSION
    description: str = ""
    author: str = ""
    private: bool = True


@runtime_checkable
class PromptProviderPort(Protocol):
    """Provides custom hypothesis or expression prompts without modifying core."""

    def get_hypothesis_prompt(self, context: Dict[str, Any]) -> Optional[str]: ...

    def get_expression_prompt(self, context: Dict[str, Any]) -> Optional[str]: ...


@runtime_checkable
class StrategyPluginPort(Protocol):
    """Provides custom candidate filtering / ranking hooks."""

    def filter_candidates(self, candidates: List[Any], context: Dict[str, Any]) -> List[Any]: ...

    def rank_candidates(self, candidates: List[Any], context: Dict[str, Any]) -> List[Any]: ...


@runtime_checkable
class FactorMiningPlugin(Protocol):
    """Top-level contract implemented by an external private plugin module/package."""

    metadata: PluginMetadata

    def register(self, registry: Any) -> None: ...
