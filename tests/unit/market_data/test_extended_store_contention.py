"""Offline regressions for Windows atomic_json contention and sanitized failure details."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from iqoption_research.market_data import extended, extended_store
from iqoption_research.market_data.extended_store import atomic_json


def test_atomic_json_recovers_from_transient_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    real_replace = Path.replace
    attempts = {"count": 0}

    def flaky_replace(self: Path, dest: Path | str) -> Path:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise PermissionError(5, "Access is denied", str(dest))
        return real_replace(self, dest)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    monkeypatch.setattr(extended_store.time, "sleep", lambda _s: None)

    atomic_json(target, {"valid_candles": 12, "status": "ok"})

    assert attempts["count"] == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {"valid_candles": 12, "status": "ok"}


def test_atomic_json_fails_closed_after_bounded_permission_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "status.json"

    def always_locked(self: Path, dest: Path | str) -> Path:
        raise PermissionError(32, "Sharing violation", str(dest))

    monkeypatch.setattr(Path, "replace", always_locked)
    monkeypatch.setattr(extended_store.time, "sleep", lambda _s: None)

    with pytest.raises(PermissionError, match=r"atomic_replace failed on status\.json"):
        atomic_json(target, {"valid_candles": 1})


@pytest.mark.asyncio
async def test_extended_collection_records_sanitized_failure_details_on_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start_ts = datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp()
    acct = uuid.uuid4().hex
    status_path = tmp_path / "status.json"
    col = extended.ExtendedCollection(
        tmp_path,
        30,
        acct,
        wall=lambda: start_ts,
        mono=lambda: 1000.0,
        status_path=status_path,
    )

    class _FakeBroker:
        def assert_read_only(self) -> None:
            pass

        async def __aenter__(self) -> _FakeBroker:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def measurement_wallet_status(self) -> object:
            return type("W", (), {"name": "CONFLICTING_ACCOUNT_INDICATORS"})()

        async def wait_for_server_time_sync(self, timeout: float) -> bool:
            return True

    monkeypatch.setattr(extended, "supervised_client", AsyncMock(return_value=_FakeBroker()))
    monkeypatch.setattr(
        col,
        "observe",
        AsyncMock(side_effect=PermissionError("atomic_replace failed on status.json")),
    )

    with pytest.raises(RuntimeError, match="Collection failed \\(PermissionError\\)"):
        await col.run()

    details = col.state.get("failure_details")
    assert isinstance(details, dict)
    assert details["operation"] == "collection_runtime"
    assert details["exception_type"] == "PermissionError"
    assert details["resource"] == "status.json"
    assert details["data_preserved"] is False
    assert "recovery_action" in details
