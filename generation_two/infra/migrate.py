"""
One-time migration of legacy databases into the canonical single
``factormining.db``.

Usage::

    python -m generation_two.infra.migrate

Copies every table from any legacy ``generation_two_backtests.db`` /
``generation_two_experiences.db`` found near the project or the current working
directory into the canonical db (``~/.factormining/db/factormining.db``),
preserving existing rows via ``INSERT OR IGNORE``.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import List

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

LEGACY_NAMES = ['generation_two_backtests.db', 'generation_two_experiences.db']


def _find_legacy() -> List[Path]:
    here = Path(__file__).resolve()
    bases = [Path.cwd(), here.parents[1], here.parents[2]]
    found: List[Path] = []
    seen = set()
    for base in bases:
        for name in LEGACY_NAMES:
            p = base / name
            if p.exists() and str(p) not in seen:
                seen.add(str(p))
                found.append(p)
    return found


def _copy_tables(src: Path, dst: Path) -> int:
    """Copy every table from ``src`` into ``dst`` (generic, preserves rows)."""
    s = sqlite3.connect(str(src))
    tables = [r[0] for r in s.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    d = sqlite3.connect(str(dst))
    existing = {r[0] for r in d.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    copied = 0
    for t in tables:
        create_sql = s.execute("SELECT sql FROM sqlite_master WHERE name=?", (t,)).fetchone()
        if create_sql and create_sql[0] and t not in existing:
            try:
                d.execute(create_sql[0])
                existing.add(t)
            except Exception as e:
                logger.warning("  skip create %s: %s", t, e)
                continue
        cols = [r[1] for r in s.execute(f"PRAGMA table_info({t})").fetchall()]
        # Exclude the auto-increment 'id' column so the target assigns fresh ids
        # (avoids primary-key clashes that would silently drop rows).
        data_cols = [c for c in cols if c != 'id']
        rows = s.execute(f"SELECT {','.join(data_cols)} FROM {t}").fetchall()
        if rows:
            placeholders = ','.join('?' * len(data_cols))
            d.executemany(
                f"INSERT OR IGNORE INTO {t} ({','.join(data_cols)}) VALUES ({placeholders})", rows)
            copied += len(rows)
    d.commit()
    d.close()
    s.close()
    return copied


def migrate() -> dict:
    from .workspace import Workspace, default_db_path
    ws = Workspace()
    cfg_result = ws.migrate_legacy_configs()
    target = Path(default_db_path())
    legacy = _find_legacy()
    if not legacy:
        return {
            'target': str(target),
            'copied': 0,
            'configs_copied': cfg_result['copied'],
            'status': 'ok' if cfg_result['copied'] else 'no_legacy_found',
        }

    total = 0
    sources = []
    for src in legacy:
        n = _copy_tables(src, target)
        total += n
        sources.append(str(src))
        logger.info("Copied %d rows from %s", n, src)
    return {
        'target': str(target),
        'copied': total,
        'sources': sources,
        'configs_copied': cfg_result['copied'],
        'status': 'ok',
    }


if __name__ == '__main__':
    print(migrate())
