"""Role-based token authentication for private HTTP / WebSocket deployments.

Disabled by default when no API tokens are configured (100% backward compatible
with local single-user workflows). When enabled via ``FACTORMINING_API_TOKEN``,
``FACTORMINING_AUTH_TOKENS``, or explicit DI, enforces constant-time token
verification and RBAC (viewer / operator / admin) across all protected routes.
"""

from __future__ import annotations

import hmac
import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, Mapping, Optional, Set, Tuple


class Role(str, Enum):
    VIEWER = "viewer"
    OPERATOR = "operator"
    ADMIN = "admin"


_ROLE_PERMISSIONS: Dict[Role, FrozenSet[str]] = {
    Role.VIEWER: frozenset({"read"}),
    Role.OPERATOR: frozenset({"read", "control"}),
    Role.ADMIN: frozenset({"read", "control", "configure", "admin"}),
}


@dataclass(frozen=True)
class AuthIdentity:
    """Authenticated caller identity (never stores raw secret token)."""

    role: Role
    subject: str = "token"

    def has_permission(self, permission: str) -> bool:
        return permission in _ROLE_PERMISSIONS[self.role]


_PUBLIC_EXACT_PATHS: FrozenSet[str] = frozenset({
    "/",
    "/api/health",
    "/api/v1/health",
    "/api/v1/meta",
})


def required_permission_for_request(method: str, path: str) -> Optional[str]:
    """Map an HTTP/WS request to its required permission (None = public)."""
    m = (method or "GET").upper()
    p = (path or "/").rstrip("/") or "/"

    if m == "OPTIONS":
        return None
    if p in _PUBLIC_EXACT_PATHS or p.startswith("/static/"):
        return None
    if p in ("/ws", "/api/v1/ws"):
        return "read"
    if not p.startswith("/api"):
        return None

    # Read-only queries
    if m == "GET":
        return "read"

    # Operational lifecycle control (start/stop mining, studies, recovery resume)
    control_prefixes = (
        "/api/mining/",
        "/api/v1/mining/",
        "/api/studies/",
        "/api/v1/studies/",
        "/api/v1/recovery/",
        "/api/fields/fetch",
    )
    if any(p.startswith(prefix) for prefix in control_prefixes):
        return "control"

    # Configuration, credentials, deletions, presets, A/B mutation -> admin
    return "admin"


class TokenAuthenticator:
    """Constant-time bearer / API-key RBAC authenticator."""

    def __init__(self, tokens: Optional[Mapping[str, Role]] = None):
        self._tokens: Dict[str, Role] = {}
        for tok, role in (tokens or {}).items():
            clean = str(tok or "").strip()
            if clean:
                self._tokens[clean] = role if isinstance(role, Role) else Role(str(role).lower())

    @property
    def enabled(self) -> bool:
        return bool(self._tokens)

    @classmethod
    def from_env(cls) -> "TokenAuthenticator":
        """Build from FACTORMINING_API_TOKEN (admin) and/or FACTORMINING_AUTH_TOKENS."""
        mapping: Dict[str, Role] = {}
        single = os.environ.get("FACTORMINING_API_TOKEN", "").strip()
        if single:
            mapping[single] = Role.ADMIN

        multi = os.environ.get("FACTORMINING_AUTH_TOKENS", "").strip()
        if multi:
            for item in multi.split(","):
                part = item.strip()
                if not part:
                    continue
                if ":" in part:
                    tok, role_str = part.rsplit(":", 1)
                    mapping[tok.strip()] = Role(role_str.strip().lower())
                else:
                    mapping[part] = Role.ADMIN
        return cls(mapping)

    def authenticate(self, raw_token: Optional[str]) -> Optional[AuthIdentity]:
        if not self.enabled:
            return AuthIdentity(role=Role.ADMIN, subject="local-open")
        candidate = (raw_token or "").strip()
        if not candidate:
            return None
        for stored_tok, role in self._tokens.items():
            if hmac.compare_digest(candidate, stored_tok):
                return AuthIdentity(role=role, subject=f"{role.value}-token")
        return None

    @staticmethod
    def extract_token(
        authorization: Optional[str] = None,
        api_key: Optional[str] = None,
        query_token: Optional[str] = None,
    ) -> Optional[str]:
        if authorization:
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                return parts[1].strip()
        if api_key:
            return api_key.strip()
        if query_token:
            return query_token.strip()
        return None

    def authorize(
        self,
        method: str,
        path: str,
        *,
        authorization: Optional[str] = None,
        api_key: Optional[str] = None,
        query_token: Optional[str] = None,
    ) -> Tuple[bool, int, str, Optional[AuthIdentity]]:
        """Authorize a request, returning ``(allowed, http_status, message, identity)``."""
        perm = required_permission_for_request(method, path)
        if perm is None or not self.enabled:
            return True, 200, "ok", AuthIdentity(role=Role.ADMIN, subject="open")
        token = self.extract_token(authorization=authorization, api_key=api_key, query_token=query_token)
        identity = self.authenticate(token)
        if identity is None:
            return False, 401, "unauthorized: valid bearer token or X-API-Key required", None
        if not identity.has_permission(perm):
            return False, 403, f"forbidden: role '{identity.role.value}' lacks '{perm}' permission", identity
        return True, 200, "ok", identity
