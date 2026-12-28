"""
Workspace — single source of truth for filesystem paths.

All persisted artifacts (databases, logs, config, theory corpus, run markers)
live under one canonical root so they stop scattering across the working
directory.  The old code defaulted db paths to a bare relative
``generation_two_backtests.db`` and dropped ``.tables_created`` sidecar files
next to them; new code should resolve paths through :class:`Workspace` (or the
``default_*`` helpers) instead of hardcoding filenames.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

# Canonical workspace root under the user's home, stable regardless of where the
# app / headless process is launched from.
ROOT = Path.home() / '.factormining'
LEGACY_ROOT = Path.home() / '.generation_two'


class Workspace:
    """Resolve all persisted paths under one root, creating dirs on demand."""

    def __init__(self, root: Path = ROOT, legacy_root: Path = LEGACY_ROOT):
        self.root = Path(root)
        self.legacy_root = Path(legacy_root)

    @property
    def db_dir(self) -> Path:
        return self.root / 'db'

    @property
    def logs_dir(self) -> Path:
        return self.root / 'logs'

    @property
    def config_dir(self) -> Path:
        return self.root / 'config'

    @property
    def cache_dir(self) -> Path:
        return self.root / 'cache'

    @property
    def constants_dir(self) -> Path:
        return self.cache_dir / 'constants'

    @property
    def corpus_dir(self) -> Path:
        return self.root / 'corpus'

    @property
    def run_dir(self) -> Path:
        return self.root / 'run'

    def ensure_dirs(self) -> None:
        for d in (
            self.db_dir,
            self.logs_dir,
            self.config_dir,
            self.cache_dir,
            self.constants_dir,
            self.corpus_dir,
            self.run_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def db_path(self, name: str) -> str:
        self.ensure_dirs()
        return str(self.db_dir / name)

    def config_path(self, name: str) -> str:
        self.ensure_dirs()
        return str(self.config_dir / name)

    def cache_path(self, name: str) -> str:
        self.ensure_dirs()
        return str(self.cache_dir / name)

    def log_path(self, name: str) -> str:
        self.ensure_dirs()
        return str(self.logs_dir / name)

    def corpus_path(self, name: str) -> str:
        self.ensure_dirs()
        return str(self.corpus_dir / name)

    def resolve_config_file(self, name: str, legacy_name: str = None) -> Path:
        """Return canonical ``~/.factormining/config/<name>``, seeding once from legacy ``~/.generation_two/``."""
        self.ensure_dirs()
        dst = self.config_dir / name
        if not dst.exists():
            src = self.legacy_root / (legacy_name or name)
            if src.exists() and src.is_file():
                try:
                    shutil.copy2(str(src), str(dst))
                    logger.info("Migrated legacy config %s -> %s", src, dst)
                except Exception as e:
                    logger.warning("Failed to copy legacy config %s: %s", src, e)
        return dst

    def resolve_cache_file(self, name: str, legacy_rel: str = None) -> Path:
        """Return canonical ``~/.factormining/cache/<name>``, seeding once from legacy ``~/.generation_two/``."""
        self.ensure_dirs()
        dst = self.cache_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            src = self.legacy_root / (legacy_rel or name)
            if src.exists() and src.is_file():
                try:
                    shutil.copy2(str(src), str(dst))
                    logger.info("Migrated legacy cache %s -> %s", src, dst)
                except Exception as e:
                    logger.warning("Failed to copy legacy cache %s: %s", src, e)
        return dst

    def resolve_constants_dir(self) -> Path:
        """Return canonical ``~/.factormining/cache/constants``, copying legacy cache files if empty."""
        self.ensure_dirs()
        legacy_const = self.legacy_root / 'constants'
        if legacy_const.exists() and legacy_const.is_dir():
            for src in legacy_const.glob('*.json'):
                dst = self.constants_dir / src.name
                if not dst.exists():
                    try:
                        shutil.copy2(str(src), str(dst))
                    except Exception as e:
                        logger.debug("Failed to copy legacy constant %s: %s", src, e)
        return self.constants_dir

    def migrate_legacy_configs(self) -> dict:
        """Copy all known legacy ``~/.generation_two`` config/cache files into ``~/.factormining``."""
        copied = []
        for name in ('mining_config.json', 'blueprints.json', 'generation_two_config.json'):
            dst = self.config_dir / name
            existed = dst.exists()
            resolved = self.resolve_config_file(name)
            if not existed and resolved.exists():
                copied.append(str(resolved))
        pat_dst = self.cache_dir / 'fast_expr_patterns.json'
        pat_existed = pat_dst.exists()
        if not pat_existed and self.resolve_cache_file('fast_expr_patterns.json').exists():
            copied.append(str(pat_dst))
        self.resolve_constants_dir()
        return {'root': str(self.root), 'copied': copied}

    def migrate_legacy(self) -> int:
        """Move legacy dbs found near the project into the canonical db dir.

        Explicitly called (never automatic) to avoid surprising moves; returns
        the number of files moved.
        """
        self.ensure_dirs()
        moved = 0
        legacy_names = ['generation_two_backtests.db', 'generation_two_experiences.db']
        here = Path(__file__).resolve()
        search_dirs = [Path.cwd(), here.parents[1], here.parents[2]]
        seen = set()
        for base in search_dirs:
            for name in legacy_names:
                src = base / name
                dst = self.db_dir / name
                if src.exists() and str(src) not in seen and src != dst:
                    seen.add(str(src))
                    try:
                        shutil.move(str(src), str(dst))
                        logger.info("Migrated %s -> %s", src, dst)
                        moved += 1
                    except Exception as e:
                        logger.warning("Failed to migrate %s: %s", src, e)
        return moved


_workspace = Workspace()


def default_db_path(name: str = 'factormining.db') -> str:
    return _workspace.db_path(name)


def default_config_path(name: str) -> str:
    return _workspace.config_path(name)


def default_log_path(name: str) -> str:
    return _workspace.log_path(name)


def default_corpus_path(name: str) -> str:
    return _workspace.corpus_path(name)


def run_dir() -> Path:
    _workspace.ensure_dirs()
    return _workspace.run_dir


def resolve_config_file(name: str, legacy_name: str = None) -> Path:
    return _workspace.resolve_config_file(name, legacy_name=legacy_name)


def resolve_cache_file(name: str, legacy_rel: str = None) -> Path:
    return _workspace.resolve_cache_file(name, legacy_rel=legacy_rel)


def resolve_constants_dir() -> Path:
    return _workspace.resolve_constants_dir()
