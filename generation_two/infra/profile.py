"""Profile-scoped isolated storage, config, credential, and checkpoint paths."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _sanitize_profile_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", (name or "default").strip())
    if not clean or clean in (".", ".."):
        return "default"
    return clean


@dataclass(frozen=True)
class DeploymentProfile:
    """Isolates all mutable runtime files (DB, config, credentials, checkpoints) per profile."""

    name: str
    root: Path

    @classmethod
    def resolve(
        cls,
        profile: Optional[str] = None,
        *,
        base_home: Optional[Path | str] = None,
    ) -> "DeploymentProfile":
        prof = _sanitize_profile_name(profile or os.environ.get("FACTORMINING_PROFILE", "default"))
        home = Path(base_home or os.environ.get("FACTORMINING_HOME") or (Path.home() / ".factormining"))
        root = (home / "profiles" / prof).expanduser().resolve()
        return cls(name=prof, root=root)

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def run_dir(self) -> Path:
        return self.root / "run"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "factormining.db"

    @property
    def system_config_path(self) -> Path:
        return self.config_dir / "system.json"

    @property
    def credential_path(self) -> Path:
        return self.config_dir / "credential.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "task_checkpoint.json"

    def ensure_dirs(self) -> None:
        for d in (self.root, self.config_dir, self.data_dir, self.run_dir):
            d.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(self.config_dir, 0o700)
