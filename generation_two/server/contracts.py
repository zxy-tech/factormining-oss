"""Versioned API and WebSocket event contracts for decoupled Web frontends."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict

API_VERSION = "1.0"
EVENT_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class EventEnvelope:
    """Versioned realtime event frame sent over /api/v1/ws."""

    type: str
    data: Any
    schema_version: str = EVENT_SCHEMA_VERSION
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "type": self.type,
            "ts": self.ts,
            "data": self.data,
        }


def build_meta_payload(*, mock_mode: bool = False) -> Dict[str, Any]:
    """Return versioned API discovery metadata for standalone frontends."""
    return {
        "app": "factormining",
        "api_version": API_VERSION,
        "event_schema_version": EVENT_SCHEMA_VERSION,
        "mode": "mock" if mock_mode else "live",
        "api_prefix": "/api/v1",
        "ws_path": "/api/v1/ws",
        "legacy_api_prefix": "/api",
        "legacy_ws_path": "/ws",
    }
