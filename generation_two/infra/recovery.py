"""Atomic task checkpointing and crash recovery for private deployments."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def _default_pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@dataclass
class TaskCheckpoint:
    """Durable state snapshot for a running, stopped, or interrupted task."""

    task_id: str
    task_type: str = "mining"
    status: str = "running"  # running | stopped | interrupted | completed | failed
    profile: str = "default"
    regions: List[str] = field(default_factory=list)
    params_snapshot: Dict[str, Any] = field(default_factory=dict)
    pid: int = field(default_factory=os.getpid)
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    heartbeat_at: float = field(default_factory=time.time)
    recovered_count: int = 0
    last_error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskCheckpoint":
        return cls(
            task_id=str(data.get("task_id") or uuid.uuid4().hex[:12]),
            task_type=str(data.get("task_type") or "mining"),
            status=str(data.get("status") or "stopped"),
            profile=str(data.get("profile") or "default"),
            regions=list(data.get("regions") or []),
            params_snapshot=dict(data.get("params_snapshot") or {}),
            pid=int(data.get("pid") or 0),
            started_at=float(data.get("started_at") or 0.0),
            updated_at=float(data.get("updated_at") or 0.0),
            heartbeat_at=float(data.get("heartbeat_at") or 0.0),
            recovered_count=int(data.get("recovered_count") or 0),
            last_error=str(data.get("last_error") or ""),
        )


@dataclass
class RecoveryReport:
    """Result of inspecting a checkpoint store on startup or via API."""

    recoverable: bool
    reason: str
    checkpoint: Optional[TaskCheckpoint] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recoverable": self.recoverable,
            "reason": self.reason,
            "checkpoint": self.checkpoint.to_dict() if self.checkpoint else None,
        }


class TaskCheckpointStore:
    """Atomic JSON checkpoint store supporting crash detection and resume."""

    def __init__(
        self,
        path: Path | str,
        *,
        stale_after_seconds: float = 300.0,
        pid_alive_fn: Optional[Callable[[int], bool]] = None,
    ):
        self.path = Path(path).expanduser().resolve()
        self.stale_after_seconds = float(stale_after_seconds)
        self._pid_alive = pid_alive_fn or _default_pid_alive

    def load(self) -> Optional[TaskCheckpoint]:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return TaskCheckpoint.from_dict(data)
        except Exception:
            return None

    def save(self, checkpoint: TaskCheckpoint) -> TaskCheckpoint:
        checkpoint.updated_at = time.time()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(checkpoint.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        return checkpoint

    def mark_started(
        self,
        *,
        task_type: str = "mining",
        profile: str = "default",
        regions: Optional[List[str]] = None,
        params_snapshot: Optional[Dict[str, Any]] = None,
        recovered_from: Optional[TaskCheckpoint] = None,
    ) -> TaskCheckpoint:
        now = time.time()
        cp = TaskCheckpoint(
            task_id=(recovered_from.task_id if recovered_from else uuid.uuid4().hex[:12]),
            task_type=task_type,
            status="running",
            profile=profile,
            regions=list(regions or []),
            params_snapshot=dict(params_snapshot or {}),
            pid=os.getpid(),
            started_at=(recovered_from.started_at if recovered_from else now),
            updated_at=now,
            heartbeat_at=now,
            recovered_count=(recovered_from.recovered_count + 1 if recovered_from else 0),
        )
        return self.save(cp)

    def heartbeat(self) -> Optional[TaskCheckpoint]:
        cp = self.load()
        if cp is None or cp.status != "running":
            return cp
        cp.heartbeat_at = time.time()
        return self.save(cp)

    def mark_stopped(self, *, status: str = "stopped", last_error: str = "") -> Optional[TaskCheckpoint]:
        cp = self.load()
        if cp is None:
            return None
        cp.status = status
        cp.last_error = last_error
        return self.save(cp)

    def inspect_recovery(self, *, now: Optional[float] = None) -> RecoveryReport:
        cp = self.load()
        if cp is None:
            return RecoveryReport(recoverable=False, reason="no_checkpoint", checkpoint=None)
        if cp.status == "interrupted":
            return RecoveryReport(recoverable=True, reason="previously_interrupted", checkpoint=cp)
        if cp.status != "running":
            return RecoveryReport(recoverable=False, reason=f"status_{cp.status}", checkpoint=cp)

        current_time = now if now is not None else time.time()
        pid_alive = self._pid_alive(cp.pid)
        stale = (current_time - cp.heartbeat_at) > self.stale_after_seconds
        if not pid_alive or stale:
            cp.status = "interrupted"
            cp.last_error = "process_exited_unexpectedly" if not pid_alive else "heartbeat_stale"
            self.save(cp)
            return RecoveryReport(recoverable=True, reason=cp.last_error, checkpoint=cp)

        return RecoveryReport(recoverable=False, reason="still_running", checkpoint=cp)
