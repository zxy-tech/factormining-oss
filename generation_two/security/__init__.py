"""Security primitives for private deployment: credential isolation and RBAC auth."""

from .auth import (
    AuthIdentity,
    Role,
    TokenAuthenticator,
    required_permission_for_request,
)
from .credentials import (
    ChainedCredentialProvider,
    CredentialSecurityError,
    EnvCredentialProvider,
    IsolatedFileCredentialProvider,
    redact_secrets,
)

__all__ = [
    "AuthIdentity",
    "ChainedCredentialProvider",
    "CredentialSecurityError",
    "EnvCredentialProvider",
    "IsolatedFileCredentialProvider",
    "Role",
    "TokenAuthenticator",
    "redact_secrets",
    "required_permission_for_request",
]
