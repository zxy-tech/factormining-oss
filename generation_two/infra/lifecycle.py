"""
Process lifecycle management for the headless mining service.

Replaces the ad-hoc ``~/.generation_two/mining.stop`` marker + ``pythonw``
approach with a PID file + stop marker + status query, all under the workspace
``run`` directory.  The FastAPI backend will expose these as start/stop/status
endpoints; for now the headless script and small helpers are enough.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import psutil
    _HAS_PSUTIL = True
except Exception:  # pragma: no cover - optional dependency
    _HAS_PSUTIL = False

try:
    import ctypes
    _HAS_CTYPES = True
except Exception:  # pragma: no cover
    _HAS_CTYPES = False


def _pid_alive(pid: int) -> bool:
    """Best-effort check whether a process id is still alive (Windows-friendly)."""
    if pid <= 0:
        return False
    if _HAS_PSUTIL:
        return psutil.pid_exists(pid)
    if _HAS_CTYPES and os.name == 'nt':
        try:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if handle == 0:
                return False
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


class Lifecycle:
    """Manage the headless mining service lifecycle (PID + stop marker + status)."""

    def __init__(self, run_dir: Optional[Path] = None):
        from .workspace import Workspace
        self.run_dir = Path(run_dir) if run_dir else Workspace().run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @property
    def pid_file(self) -> Path:
        return self.run_dir / 'mining.pid'

    @property
    def stop_marker(self) -> Path:
        return self.run_dir / 'mining.stop'

    def write_pid(self, pid: Optional[int] = None) -> None:
        pid = pid if pid is not None else os.getpid()
        self.pid_file.write_text(str(pid), encoding='utf-8')

    def read_pid(self) -> Optional[int]:
        try:
            return int(self.pid_file.read_text(encoding='utf-8').strip())
        except Exception:
            return None

    def clear_pid(self) -> None:
        try:
            self.pid_file.unlink()
        except FileNotFoundError:
            pass

    def request_stop(self) -> None:
        self.stop_marker.write_text('', encoding='utf-8')

    def clear_stop(self) -> None:
        try:
            self.stop_marker.unlink()
        except FileNotFoundError:
            pass

    def is_running(self) -> bool:
        pid = self.read_pid()
        return bool(pid and _pid_alive(pid))

    def status(self) -> dict:
        pid = self.read_pid()
        return {
            'running': bool(pid and _pid_alive(pid)),
            'pid': pid,
            'stop_requested': self.stop_marker.exists(),
        }
