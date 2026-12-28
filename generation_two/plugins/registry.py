"""Injectable plugin registry supporting programmatic DI, external paths, and entry points.

Core never imports any private plugin package directly. When no plugins are
registered, every lookup cleanly falls back to core defaults.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..adapters.base import AdapterRegistry, BacktestAdapter
from .contract import (
    PLUGIN_API_VERSION,
    FactorMiningPlugin,
    PluginLoadError,
    PluginMetadata,
    PromptProviderPort,
    StrategyPluginPort,
)

logger = logging.getLogger(__name__)


def _major_version(ver: str) -> str:
    return str(ver or "").split(".", 1)[0].strip()


class PluginRegistry:
    """Central injectable container for private prompts, strategies, rewards, and adapters."""

    def __init__(self, *, adapter_registry: Optional[AdapterRegistry] = None):
        self.adapter_registry: AdapterRegistry = adapter_registry or AdapterRegistry()
        self._plugins: Dict[str, PluginMetadata] = {}
        self._prompt_providers: Dict[str, PromptProviderPort] = {}
        self._strategies: Dict[str, StrategyPluginPort] = {}
        self._reward_policies: Dict[str, Tuple[str, Callable[..., float]]] = {}
        self._load_errors: List[str] = []

    # ---------------------------------------------------------------- registration
    def register(self, plugin: FactorMiningPlugin) -> PluginMetadata:
        meta = getattr(plugin, "metadata", None)
        if not isinstance(meta, PluginMetadata) or not meta.name:
            raise PluginLoadError("Plugin must expose a valid PluginMetadata with a non-empty name.")
        if _major_version(meta.api_version) != _major_version(PLUGIN_API_VERSION):
            raise PluginLoadError(
                f"Plugin {meta.name!r} targets API {meta.api_version!r}, "
                f"incompatible with core API {PLUGIN_API_VERSION!r}."
            )
        if meta.name in self._plugins:
            raise PluginLoadError(f"Plugin {meta.name!r} is already registered.")
        plugin.register(self)
        self._plugins[meta.name] = meta
        logger.info("Registered plugin %s@%s (api=%s)", meta.name, meta.version, meta.api_version)
        return meta

    def register_prompt_provider(self, name: str, provider: PromptProviderPort) -> None:
        self._prompt_providers[name] = provider

    def register_strategy(self, name: str, strategy: StrategyPluginPort) -> None:
        self._strategies[name] = strategy

    def register_reward_policy(
        self,
        name: str,
        label: str,
        fn: Callable[..., float],
        *,
        sync_global: bool = False,
    ) -> None:
        self._reward_policies[name] = (label, fn)
        if sync_global:
            from ..core.reward_policy import register_policy

            register_policy(name, label, fn)

    def register_adapter(self, adapter: BacktestAdapter, *, default: bool = False) -> None:
        self.adapter_registry.register(adapter, default=default)

    # ------------------------------------------------------------------ inspection
    def list_plugins(self) -> List[PluginMetadata]:
        return [self._plugins[k] for k in sorted(self._plugins)]

    def prompt_providers(self) -> Dict[str, PromptProviderPort]:
        return dict(self._prompt_providers)

    def strategies(self) -> Dict[str, StrategyPluginPort]:
        return dict(self._strategies)

    def reward_policies(self) -> Dict[str, Tuple[str, Callable[..., float]]]:
        return dict(self._reward_policies)

    @property
    def load_errors(self) -> List[str]:
        return list(self._load_errors)

    # ------------------------------------------------------------- safe execution
    def resolve_hypothesis_prompt(self, context: Dict[str, Any], default: str = "") -> str:
        for name in sorted(self._prompt_providers):
            out = self._prompt_providers[name].get_hypothesis_prompt(context)
            if out:
                return out
        return default

    def resolve_expression_prompt(self, context: Dict[str, Any], default: str = "") -> str:
        for name in sorted(self._prompt_providers):
            out = self._prompt_providers[name].get_expression_prompt(context)
            if out:
                return out
        return default

    def apply_strategy_pipeline(self, candidates: List[Any], context: Dict[str, Any]) -> List[Any]:
        current = list(candidates)
        for name in sorted(self._strategies):
            strat = self._strategies[name]
            current = strat.filter_candidates(current, context)
            current = strat.rank_candidates(current, context)
        return current

    # --------------------------------------------------------- external discovery
    def load_from_paths(self, paths: Sequence[Path | str], *, strict: bool = False) -> List[PluginMetadata]:
        """Load plugins from external private repository directories or .py files.

        A plugin file must expose either ``PLUGIN`` (an instance) or
        ``create_plugin()`` (a zero-arg factory returning a :class:`FactorMiningPlugin`).
        """
        loaded: List[PluginMetadata] = []
        for raw in paths:
            p = Path(raw).expanduser().resolve()
            if not p.exists():
                msg = f"Plugin path does not exist: {p}"
                self._load_errors.append(msg)
                if strict:
                    raise PluginLoadError(msg)
                logger.warning(msg)
                continue
            files = [p] if p.is_file() else self._discover_plugin_files(p)
            for file_path in files:
                try:
                    plugin = self._load_plugin_file(file_path)
                    loaded.append(self.register(plugin))
                except Exception as exc:
                    msg = f"Failed to load plugin from {file_path}: {exc}"
                    self._load_errors.append(msg)
                    if strict:
                        raise PluginLoadError(msg) from exc
                    logger.warning(msg)
        return loaded

    def load_from_env(
        self,
        env_var: str = "FACTORMINING_PLUGIN_PATHS",
        *,
        strict: bool = False,
    ) -> List[PluginMetadata]:
        raw = os.environ.get(env_var, "").strip()
        if not raw:
            return []
        parts = [s.strip() for s in raw.split(os.pathsep) if s.strip()]
        return self.load_from_paths(parts, strict=strict)

    def load_entry_points(
        self,
        group: str = "factormining.plugins",
        *,
        strict: bool = False,
    ) -> List[PluginMetadata]:
        loaded: List[PluginMetadata] = []
        eps = importlib.metadata.entry_points()
        selected: Iterable[Any] = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, ())
        for ep in selected:
            try:
                obj = ep.load()
                plugin = obj() if callable(obj) else obj
                loaded.append(self.register(plugin))
            except Exception as exc:
                msg = f"Failed to load entry-point plugin {ep.name!r}: {exc}"
                self._load_errors.append(msg)
                if strict:
                    raise PluginLoadError(msg) from exc
                logger.warning(msg)
        return loaded

    @staticmethod
    def _discover_plugin_files(directory: Path) -> List[Path]:
        entry = directory / "plugin.py"
        if entry.is_file():
            return [entry]
        return sorted(
            f for f in directory.glob("*.py")
            if f.is_file() and not f.name.startswith("_")
        )

    @staticmethod
    def _load_plugin_file(file_path: Path) -> FactorMiningPlugin:
        mod_name = f"_factormining_ext_plugin_{file_path.stem}_{abs(hash(str(file_path))) % 100000}"
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        if spec is None or spec.loader is None:
            raise PluginLoadError(f"Unable to create module spec for {file_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if hasattr(module, "create_plugin") and callable(module.create_plugin):
            return module.create_plugin()
        if hasattr(module, "PLUGIN"):
            return module.PLUGIN
        raise PluginLoadError(f"{file_path} must define PLUGIN or create_plugin()")
