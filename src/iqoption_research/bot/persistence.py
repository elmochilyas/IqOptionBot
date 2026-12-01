"""Atomic, session-owned persistence for the latest bot session pointers.

The ``latest_session.json`` and ``latest_snapshot.json`` files are global
operator-facing pointers.  They must never regress to an older session, and a
reader must never observe a partially written JSON document.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

LATEST_SESSION_FILENAME = "latest_session.json"
LATEST_SNAPSHOT_FILENAME = "latest_snapshot.json"

_LOCKS: dict[Path, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(directory: Path) -> threading.RLock:
    key = directory.resolve()
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        return lock


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> Path:
    """Write JSON through a unique sibling temp file and an atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        Path(temp).replace(target)
        try:
            dir_fd = os.open(target.parent, os.O_RDONLY)
        except OSError:
            dir_fd = None
        if dir_fd is not None:
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
        raise
    return target


def read_json_mapping(path: Path | str) -> dict[str, Any] | None:
    """Return a JSON object from ``path``, or ``None`` when absent/corrupt."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _as_started_at(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        started = float(value)
    except (TypeError, ValueError):
        return None
    return started if started >= 0 else None


def claim_is_allowed(
    existing: dict[str, Any] | None,
    *,
    session_id: str | None,
    started_at_ts: float | None,
) -> bool:
    """Return whether an incoming session may claim a global pointer."""
    if not isinstance(existing, dict):
        return True
    existing_id = existing.get("session_id")
    if existing_id is not None and existing_id == session_id:
        return True
    if started_at_ts is None:
        return False
    existing_started = _as_started_at(existing.get("started_at_ts"))
    if existing_started is None:
        # A legacy pointer has no comparable start time. Fail closed instead of
        # letting a stale session silently take ownership of it.
        return False
    return float(started_at_ts) >= existing_started


def write_latest_snapshot(
    sessions_dir: Path | str,
    payload: dict[str, Any],
    *,
    session_id: str | None,
    started_at_ts: float | None,
    enforce_owner: bool = True,
) -> bool:
    """Atomically publish a snapshot only if this session owns the pointers."""
    directory = Path(sessions_dir)
    with _lock_for(directory):
        if enforce_owner:
            for name in (LATEST_SESSION_FILENAME, LATEST_SNAPSHOT_FILENAME):
                existing = read_json_mapping(directory / name)
                if not claim_is_allowed(
                    existing, session_id=session_id, started_at_ts=started_at_ts
                ):
                    return False
        data = dict(payload)
        if session_id is not None:
            data.setdefault("session_id", session_id)
        if started_at_ts is not None:
            data["started_at_ts"] = started_at_ts
        atomic_write_json(directory / LATEST_SNAPSHOT_FILENAME, data)
        return True


def write_latest_session(
    sessions_dir: Path | str,
    payload: dict[str, Any],
    *,
    session_id: str | None,
    started_at_ts: float | None,
    enforce_owner: bool = True,
) -> bool:
    """Atomically publish a session pointer only for the owning session."""
    directory = Path(sessions_dir)
    with _lock_for(directory):
        if enforce_owner:
            for name in (LATEST_SESSION_FILENAME, LATEST_SNAPSHOT_FILENAME):
                existing = read_json_mapping(directory / name)
                if not claim_is_allowed(
                    existing, session_id=session_id, started_at_ts=started_at_ts
                ):
                    return False
        data = dict(payload)
        if session_id is not None:
            data.setdefault("session_id", session_id)
        if started_at_ts is not None:
            data["started_at_ts"] = started_at_ts
        atomic_write_json(directory / LATEST_SESSION_FILENAME, data)
        return True


def write_latest_pair(
    sessions_dir: Path | str,
    *,
    session_payload: dict[str, Any],
    snapshot_payload: dict[str, Any],
    session_id: str | None,
    started_at_ts: float | None,
) -> bool:
    """Atomically publish both terminal pointers for one owning session."""
    directory = Path(sessions_dir)
    with _lock_for(directory):
        for name in (LATEST_SESSION_FILENAME, LATEST_SNAPSHOT_FILENAME):
            existing = read_json_mapping(directory / name)
            if not claim_is_allowed(existing, session_id=session_id, started_at_ts=started_at_ts):
                return False

        session_data = dict(session_payload)
        snapshot_data = dict(snapshot_payload)
        if session_id is not None:
            session_data.setdefault("session_id", session_id)
            snapshot_data.setdefault("session_id", session_id)
        if started_at_ts is not None:
            session_data["started_at_ts"] = started_at_ts
            snapshot_data["started_at_ts"] = started_at_ts
        atomic_write_json(directory / LATEST_SESSION_FILENAME, session_data)
        atomic_write_json(directory / LATEST_SNAPSHOT_FILENAME, snapshot_data)
        return True
