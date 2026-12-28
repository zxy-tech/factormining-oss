"""Private plugin contract and injectable registry (zero reverse core dependency).

Core runs standalone with zero plugins loaded. Independent private plugin
repositories register prompts, strategies, reward policies, and backtest
adapters via :class:`PluginRegistry`.
"""

from .contract import (
    PLUGIN_API_VERSION,
    FactorMiningPlugin,
    PluginLoadError,
    PluginMetadata,
    PromptProviderPort,
    StrategyPluginPort,
)
from .registry import PluginRegistry

__all__ = [
    "PLUGIN_API_VERSION",
    "FactorMiningPlugin",
    "PluginLoadError",
    "PluginMetadata",
    "PluginRegistry",
    "PromptProviderPort",
    "StrategyPluginPort",
]
