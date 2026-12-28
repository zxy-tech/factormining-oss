"""Isolated credential providers and secret redaction for private deployments."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


class CredentialSecurityError(PermissionError):
    """Raised when a credential file violates owner-only isolation permissions."""


_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE),
    re.compile(r"([\"']?(?:password|api_key|token|secret|pat)[\"']?\s*[:=]\s*[\"']?)([^\"'\s,}]+)", re.IGNORECASE),
)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact known secret patterns and explicit secret literals from logs/errors."""
    out = str(text or "")
    for sec in extra_secrets:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "***REDACTED***")
    out = _SECRET_PATTERNS[0].sub(r"\1***REDACTED***", out)
    out = _SECRET_PATTERNS[1].sub(r"\1***REDACTED***", out)
    return out


class EnvCredentialProvider:
    """Loads credentials exclusively from environment variables (zero disk writes)."""

    def __init__(
        self,
        *,
        email_env: str = "FACTORMINING_WQ_EMAIL",
        password_env: str = "FACTORMINING_WQ_PASSWORD",
    ):
        self.email_env = email_env
        self.password_env = password_env
        self._override: Optional[List[str]] = None

    def set(self, email: str, password: str) -> None:
        self._override = [email, password]

    def load(self) -> Optional[List[str]]:
        if self._override:
            return list(self._override)
        email = os.environ.get(self.email_env, "").strip()
        password = os.environ.get(self.password_env, "").strip()
        if email and password:
            return [email, password]
        return None

    def __repr__(self) -> str:
        return f"EnvCredentialProvider(email_env={self.email_env!r}, password_env={self.password_env!r})"


class IsolatedFileCredentialProvider:
    """Profile-scoped credential file provider enforcing POSIX 0600 permissions."""

    def __init__(self, path: Path | str, *, strict_permissions: bool = True):
        self.path = Path(path).expanduser().resolve()
        self.strict_permissions = strict_permissions
        self._override: Optional[List[str]] = None

    def _check_permissions(self) -> None:
        if os.name == "nt" or not self.strict_permissions or not self.path.exists():
            return
        mode = stat.S_IMODE(self.path.stat().st_mode)
        if mode & 0o077:
            raise CredentialSecurityError(
                f"Credential file {self.path} has overly permissive mode {oct(mode)}; "
                "expected owner-only 0600."
            )

    def save(self, email: str, password: str) -> None:
        """Persist credentials atomically with 0700 parent dir and 0600 file permissions."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(self.path.parent, 0o700)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps({"email": email, "password": password}, ensure_ascii=False)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        fd = os.open(str(tmp), flags, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)
        self._override = [email, password]

    def set(self, email: str, password: str) -> None:
        self._override = [email, password]

    def load(self) -> Optional[List[str]]:
        if self._override:
            return list(self._override)
        if not self.path.exists():
            return None
        self._check_permissions()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if isinstance(data, list) and len(data) >= 2:
            return [str(data[0]), str(data[1])]
        if isinstance(data, dict):
            user = data.get("email") or data.get("username")
            pwd = data.get("password")
            if user and pwd:
                return [str(user), str(pwd)]
        return None

    def __repr__(self) -> str:
        return f"IsolatedFileCredentialProvider(path={str(self.path)!r}, strict={self.strict_permissions})"


class ChainedCredentialProvider:
    """Tries multiple injectable credential providers in order (e.g. env -> isolated file)."""

    def __init__(self, providers: Sequence[object]):
        self.providers = list(providers)
        self._override: Optional[List[str]] = None

    def set(self, email: str, password: str) -> None:
        self._override = [email, password]
        for p in self.providers:
            if hasattr(p, "set"):
                p.set(email, password)

    def load(self) -> Optional[List[str]]:
        if self._override:
            return list(self._override)
        for p in self.providers:
            creds = p.load()
            if creds:
                return creds
        return None
