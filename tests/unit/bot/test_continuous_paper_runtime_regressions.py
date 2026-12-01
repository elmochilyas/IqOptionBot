"""Deterministic regressions for stale Continuous PAPER observation.

All tests are offline: they use in-memory auth/client doubles and local JSON
files only. No broker socket is opened and no genuine order is submitted.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import iqoption_research.bot.persistence as persistence_module
import iqoption_research.bot.runtime as runtime_module
from iqoption_research.auth.state import AuthStatus
from iqoption_research.bot.controller import BotConfig, BotController, BotMode
from iqoption_research.bot.persistence import (
    atomic_write_json,
    write_latest_pair,
    write_latest_snapshot,
)
from iqoption_research.bot.runtime import ContinuousBotRuntime, RuntimeConfig, RuntimeState
from iqoption_research.connectors.iqoption.exceptions import ReconnectExhaustedError
from iqoption_research.desktop.continuous_paper import ContinuousPaperSession
from iqoption_research.desktop_observation.journal import SidecarJournal
from iqoption_research.desktop_observation.service import (
    DesktopObservationService,
    unavailable_snapshot,
)
from iqoption_research.models.connection import ConnectionState
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.observation.adapter import (
    MarketObservationAdapter,
    ObservationAuthorizationToken,
    ObservationMode,
)
from iqoption_research.observation.heartbeat import FeedHealthStatus

TOKEN = ObservationAuthorizationToken(
    token_hash="offline-regression-token",
    authorized_by="TestOperator",
)


class _ReadonlyAuthManager:
    """Auth double that proves AUTHENTICATED is not feed health."""

    def __init__(self) -> None:
        self.state_machine = SimpleNamespace(current_state=AuthStatus.CONNECTED_READ_ONLY)
        self.session = SimpleNamespace(
            is_active=True,
            account_id=None,
            is_practice_verified=False,
            practice_verification_status="CONFLICTING_ACCOUNT_INDICATORS",
            server_account_type="UNKNOWN",
        )


class _SilentClient:
    """Read-only client double that reports liveness without producing candles."""

    def __init__(self, *, reconnect_error: Exception | None = None) -> None:
        self.state = ConnectionState.READY
        self.fail_reason = None
        self.is_closed = False
        self.reconnect_attempts = 2
        self.last_message_at = time.monotonic() - 1.0
        self.reconnect_requests = 0
        self._reconnect_error = reconnect_error

    async def request_reconnect(self, _reason: object) -> None:
        if self._reconnect_error is not None:
            raise self._reconnect_error
        self.reconnect_requests += 1

    async def close(self) -> None:
        self.is_closed = True


def _build_runtime(tmp_path: Path, *, client: _SilentClient) -> ContinuousBotRuntime:
    config = RuntimeConfig(
        symbol="EURUSD",
        candle_size_seconds=60,
        mode=BotMode.OBSERVE_ONLY,
        observation_token=TOKEN,
        dev_mock=True,
        require_practice_verification=False,
        max_runtime_seconds=1800.0,
    )
    runtime = ContinuousBotRuntime(
        config=config,
        auth_manager=_ReadonlyAuthManager(),
        client=client,
        sessions_dir=tmp_path,
    )
    controller = BotController(
        config=BotConfig(
            symbol="EURUSD",
            candle_size_seconds=60,
            mode=BotMode.OBSERVE_ONLY,
            observation_token=TOKEN,
            sessions_dir=tmp_path,
        ),
        observation_adapter=MarketObservationAdapter(
            mode=ObservationMode.OBSERVE_ONLY,
            symbol="EURUSD",
            candle_size_seconds=60,
            authorization_token=TOKEN,
        ),
    )
    controller.start()
    runtime._controller = controller
    runtime._session_id = controller.session.session_id
    runtime._started_at = time.time()
    return runtime


def _read_latest_snapshot(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "latest_snapshot.json").read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_heartbeat_snapshot_uses_runtime_context_during_candle_silence(
    tmp_path: Path,
) -> None:
    """Liveness must refresh on a timer without inventing completed candles."""
    client = _SilentClient()
    runtime = _build_runtime(tmp_path, client=client)
    runtime._publish_runtime_snapshot()

    first = _read_latest_snapshot(tmp_path)
    assert first["connection_status"] == ConnectionState.READY.value
    assert first["reconnection_attempts"] == 2
    assert first["last_message_time"] is not None
    assert first["authentication_status"] == AuthStatus.CONNECTED_READ_ONLY.value
    assert first["read_only_market_permission"] == "GRANTED"
    assert first["practice_wallet_authority"] == "CONFLICTING"
    assert first["local_paper_execution"] == "LOCAL_PAPER_ONLY"
    assert first["genuine_broker_execution"] == "DISABLED"
    assert first["time_remaining_seconds"] is not None
    assert first["accepted_candles_count"] == 0
    assert first["forming_candles_count"] == 0
    assert first["last_completed_candle_time"] is None

    # No candle arrives; only the broker's last-message clock advances.
    client.last_message_at = time.monotonic() - 0.05
    runtime._publish_runtime_snapshot()
    second = _read_latest_snapshot(tmp_path)

    assert second["last_message_time"] != first["last_message_time"]
    assert second["accepted_candles_count"] == first["accepted_candles_count"]
    assert second["forming_candles_count"] == first["forming_candles_count"]
    assert second["last_completed_candle_time"] is None


def test_forming_only_candle_never_becomes_completed_evidence(tmp_path: Path) -> None:
    """A forming frame may be counted, but must not mint a candle or a snapshot."""
    controller = BotController(
        config=BotConfig(symbol="EURUSD", candle_size_seconds=60, sessions_dir=tmp_path),
        observation_adapter=MarketObservationAdapter(
            mode=ObservationMode.OFFLINE_REPLAY,
            symbol="EURUSD",
            candle_size_seconds=60,
            authorization_token=TOKEN,
        ),
    )
    controller.start()
    to_ts = int(time.time()) // 60 * 60
    forming = Candle(
        active_id=1,
        symbol="EURUSD",
        size=CandleSize.MIN_1,
        from_ts=to_ts - 60,
        to_ts=to_ts,
        at_ts=to_ts * 1_000_000_000,
        open=1.1000,
        high=1.1010,
        low=1.0990,
        close=1.1005,
        volume=10,
        bid=1.1004,
        ask=1.1006,
        is_complete=False,
        provenance="streaming",
    )

    result = controller.process_candle(forming, now_ts=float(to_ts), persist_snapshot=False)
    snapshot = controller.get_status_snapshot()

    assert result is None
    assert snapshot.accepted_candles_count == 0
    assert snapshot.forming_candles_count == 1
    assert snapshot.last_completed_candle_time is None
    assert snapshot.prediction_count == 0
    assert not (tmp_path / "latest_snapshot.json").exists()


@pytest.mark.asyncio
async def test_deterministic_stale_stream_latches_without_new_completed_candles(
    tmp_path: Path,
) -> None:
    """A forming-only tail cannot mint completed evidence or clear the feed latch."""
    client = _SilentClient()
    runtime = _build_runtime(tmp_path, client=client)
    controller = runtime._controller
    assert isinstance(controller, BotController)

    anchor = int(time.time()) - 180
    anchor -= anchor % 60

    def _candle(index: int, *, complete: bool) -> Candle:
        to_ts = anchor + index * 60
        close = round(1.0850 + (0.0001 * index), 6)
        return Candle(
            active_id=1,
            symbol="EURUSD",
            size=CandleSize.MIN_1,
            from_ts=to_ts - 60,
            to_ts=to_ts,
            at_ts=to_ts * 1_000_000_000,
            open=1.0850,
            high=max(1.0850, close) + 0.0002,
            low=min(1.0850, close) - 0.0002,
            close=close,
            volume=100 + index,
            bid=close - 0.00005,
            ask=close + 0.00005,
            is_complete=complete,
            provenance="streaming",
        )

    completed = [_candle(0, complete=True), _candle(1, complete=True)]
    for candle in completed:
        result = controller.process_candle(
            candle, now_ts=float(candle.to_ts + 1), persist_snapshot=False
        )
        assert result is not None
    before = controller.get_status_snapshot()
    assert before.accepted_candles_count == 2
    assert before.forming_candles_count == 0

    # Simulate silence after the last completed candle. Forming frames continue,
    # but they never refresh the completed-candle heartbeat.
    controller.observation_adapter.heartbeat_monitor._last_arrival_ts = time.time() - 200.0
    for index in range(2, 7):
        forming = _candle(index, complete=False)
        result = controller.process_candle(
            forming, now_ts=float(forming.to_ts + 1), persist_snapshot=False
        )
        assert result is None

    after = controller.get_status_snapshot()
    assert after.accepted_candles_count == 2
    assert after.forming_candles_count == 5
    assert after.last_completed_candle_time == before.last_completed_candle_time

    # Timer-driven watchdog, not candle arrival, latches the PAPER kill switch.
    await _run_one_watchdog_poll(runtime)
    assert controller.ingestion_blocked_reason is not None
    assert "stale" in controller.ingestion_blocked_reason.lower()
    assert client.reconnect_requests == 1
    assert runtime._watchdog is not None and runtime._watchdog.is_latched

    # A genuinely completed candle refreshes feed health but cannot bypass the
    # PAPER decision latch without explicit authorization.
    # Simulate the transport delivering a newly closed candle after recovery.
    # Clearing the synthetic sequence anchor isolates the recovery claim from the
    # older deterministic timeline used to create the stale latch.
    fresh_to_ts = int(time.time()) - 1
    controller.observation_adapter._previous_candle = None
    fresh_completed = Candle(
        active_id=1,
        symbol="EURUSD",
        size=CandleSize.MIN_1,
        from_ts=fresh_to_ts - 60,
        to_ts=fresh_to_ts,
        at_ts=fresh_to_ts * 1_000_000_000,
        open=1.0850,
        high=1.0853,
        low=1.0848,
        close=1.0852,
        volume=200,
        bid=1.08515,
        ask=1.08525,
        is_complete=True,
        provenance="streaming",
    )
    predictions_before_recovery = controller.get_status_snapshot().prediction_count
    assert (
        controller.process_candle(
            fresh_completed,
            now_ts=float(fresh_completed.to_ts + 1),
            persist_snapshot=False,
        )
        is None
    )
    assert controller.observation_adapter.accepted_count == 3
    assert controller.get_status_snapshot().prediction_count == predictions_before_recovery
    assert controller.ingestion_blocked_reason is not None

    # The authorized watchdog reset now succeeds because a real completed candle
    # restored candle health. Forming frames never produced this transition.
    assert runtime._watchdog is not None
    assert runtime._watchdog.reset(authorization_token=TOKEN.token_hash) is True
    controller.unblock_ingestion()
    assert controller.ingestion_blocked_reason is None
    assert runtime._watchdog.is_latched is False


class _StaleFeedController:
    """Controller double exposing only the watchdog's ingestion contract."""

    def __init__(self, *, stale: bool) -> None:
        self.observation_adapter = SimpleNamespace(
            evaluate_feed_health=lambda _now: SimpleNamespace(
                status=FeedHealthStatus.STALE if stale else FeedHealthStatus.HEALTHY,
                message="offline stale feed",
                seconds_since_last_candle=1000.0,
            ),
            heartbeat_monitor=SimpleNamespace(last_arrival_ts=time.time() - 1000.0),
            max_staleness_seconds=150.0,
        )
        self._blocked: str | None = None

    @property
    def ingestion_blocked_reason(self) -> str | None:
        return self._blocked

    def block_ingestion(self, reason: str) -> None:
        self._blocked = reason

    def unblock_ingestion(self) -> None:
        self._blocked = None

    def get_status_snapshot(self, **_kwargs: Any) -> Any:
        raise AssertionError("heartbeat publication is stubbed in this regression")


async def _run_one_watchdog_poll(runtime: ContinuousBotRuntime) -> None:
    task = asyncio.create_task(runtime._watchdog_loop())
    await asyncio.sleep(0.01)
    runtime._shutdown_event.set()
    await task


@pytest.mark.asyncio
async def test_stale_feed_uses_bounded_reconnect_and_keeps_ingestion_blocked(
    tmp_path: Path,
) -> None:
    client = _SilentClient()
    runtime = _build_runtime(tmp_path, client=client)
    controller = _StaleFeedController(stale=True)
    runtime._controller = controller
    runtime._publish_runtime_snapshot = lambda: None  # type: ignore[method-assign]

    await _run_one_watchdog_poll(runtime)

    assert client.reconnect_requests == 1
    assert controller.ingestion_blocked_reason is not None
    assert "Feed health stale" in controller.ingestion_blocked_reason

    # Authorization alone cannot clear the latch without a fresh completed candle.
    assert (
        runtime._watchdog.reset(authorization_token=TOKEN.token_hash) is False
        if runtime._watchdog is not None
        else False
    )
    assert controller.ingestion_blocked_reason is not None


@pytest.mark.asyncio
async def test_noop_reconnect_does_not_consume_watchdog_recovery_opportunity(
    tmp_path: Path,
) -> None:
    """A no-op request is a true no-op, not a spent stale-feed recovery cycle."""

    class _NoopClient(_SilentClient):
        def __init__(self) -> None:
            super().__init__()
            self.results: list[bool] = []

        async def request_reconnect(self, _reason: object) -> bool:
            self.results.append(False)
            return False

    client = _NoopClient()
    runtime = _build_runtime(tmp_path, client=client)
    controller = _StaleFeedController(stale=True)
    runtime._controller = controller
    runtime._publish_runtime_snapshot = lambda: None  # type: ignore[method-assign]

    await _run_one_watchdog_poll(runtime)

    assert client.results == [False]
    assert client.reconnect_requests == 0
    assert runtime._feed_recovery_attempts == set()
    assert controller.ingestion_blocked_reason is not None


@pytest.mark.asyncio
async def test_stale_feed_reconnect_exhaustion_terminates_runtime(tmp_path: Path) -> None:
    client = _SilentClient(
        reconnect_error=ReconnectExhaustedError("offline reconnect budget exhausted")
    )
    runtime = _build_runtime(tmp_path, client=client)
    runtime._controller = _StaleFeedController(stale=True)
    runtime._publish_runtime_snapshot = lambda: None  # type: ignore[method-assign]

    await _run_one_watchdog_poll(runtime)

    assert runtime.state == RuntimeState.ERROR
    assert runtime._termination_reason == "RECONNECT_EXHAUSTED: offline reconnect budget exhausted"
    assert "stale" not in str(runtime._termination_reason).lower()


def test_latest_pointer_ownership_never_regresses_to_older_session(tmp_path: Path) -> None:
    older = {"session_id": "session_100", "state": "stopped"}
    newer = {"session_id": "session_200", "state": "running"}

    assert write_latest_pair(
        tmp_path,
        session_payload=older,
        snapshot_payload=older,
        session_id="session_100",
        started_at_ts=100.0,
    )
    assert write_latest_pair(
        tmp_path,
        session_payload=newer,
        snapshot_payload=newer,
        session_id="session_200",
        started_at_ts=200.0,
    )
    assert not write_latest_snapshot(
        tmp_path,
        {"state": "stale"},
        session_id="session_100",
        started_at_ts=100.0,
    )

    session_payload = json.loads((tmp_path / "latest_session.json").read_text(encoding="utf-8"))
    snapshot_payload = _read_latest_snapshot(tmp_path)
    assert session_payload["session_id"] == "session_200"
    assert snapshot_payload["session_id"] == "session_200"
    assert snapshot_payload["state"] == "running"
    assert not list(tmp_path.glob(".*.tmp"))


def test_legacy_pointer_without_start_time_fails_closed(tmp_path: Path) -> None:
    pointer = tmp_path / "latest_session.json"
    legacy = {"session_id": "session_legacy", "state": "stopped"}
    atomic_write_json(pointer, legacy)

    assert not write_latest_snapshot(
        tmp_path,
        {"state": "running"},
        session_id="session_new",
        started_at_ts=200.0,
    )
    assert json.loads(pointer.read_text(encoding="utf-8")) == legacy


def test_corrupt_pointer_is_treated_as_unowned(tmp_path: Path) -> None:
    (tmp_path / "latest_snapshot.json").write_text("{not json", encoding="utf-8")

    assert write_latest_snapshot(
        tmp_path,
        {"state": "running"},
        session_id="session_new",
        started_at_ts=200.0,
    )
    assert _read_latest_snapshot(tmp_path)["session_id"] == "session_new"


def test_failed_atomic_replace_keeps_previous_pointer_and_removes_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "latest_snapshot.json"
    atomic_write_json(target, {"state": "old"})

    def _fail_replace(_src: object, _dst: object) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(persistence_module.os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        atomic_write_json(target, {"state": "new"})

    assert json.loads(target.read_text(encoding="utf-8"))["state"] == "old"
    assert not list(tmp_path.glob(".*.tmp"))


def test_latest_pointers_are_isolated_by_configured_sessions_dir(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    assert write_latest_pair(
        first,
        session_payload={"session_id": "session_100"},
        snapshot_payload={"session_id": "session_100", "state": "stopped"},
        session_id="session_100",
        started_at_ts=100.0,
    )
    assert write_latest_pair(
        second,
        session_payload={"session_id": "session_200"},
        snapshot_payload={"session_id": "session_200", "state": "running"},
        session_id="session_200",
        started_at_ts=200.0,
    )

    # Each directory owns only its own session lineage; an older session from
    # the other configured directory cannot roll its pointer backwards.
    assert not write_latest_snapshot(
        second,
        {"state": "stale"},
        session_id="session_100",
        started_at_ts=100.0,
    )
    assert json.loads((first / "latest_snapshot.json").read_text(encoding="utf-8"))["state"] == (
        "stopped"
    )
    assert _read_latest_snapshot(second)["session_id"] == "session_200"
    assert _read_latest_snapshot(second)["state"] == "running"


@pytest.mark.asyncio
async def test_unbounded_offline_runtime_stop_publishes_full_terminal_reason(
    tmp_path: Path,
) -> None:
    runtime = ContinuousBotRuntime(
        config=RuntimeConfig(
            mode=BotMode.OFFLINE_REPLAY,
            max_runtime_seconds=None,
            dev_mock=True,
        ),
        sessions_dir=tmp_path,
    )

    async def _silent_replay(_candles: list[Any]) -> None:
        # Models a forming-only/silent stream: no candle ever reaches the controller.
        await runtime._shutdown_event.wait()

    runtime._run_replay_loop = _silent_replay  # type: ignore[method-assign]
    task = asyncio.create_task(runtime.run(candles_iterable=[]))
    for _ in range(100):
        if runtime.state == RuntimeState.RUNNING:
            break
        await asyncio.sleep(0.001)
    runtime.request_stop()
    await task

    latest_session = json.loads((tmp_path / "latest_session.json").read_text(encoding="utf-8"))
    latest_snapshot = _read_latest_snapshot(tmp_path)
    assert latest_session["session_id"] == runtime._session_id
    assert latest_session["termination_reason"].startswith("OPERATOR_STOP:")
    assert latest_snapshot["termination_reason"] == latest_session["termination_reason"]
    assert latest_snapshot["state"] == "stopped"

    assert runtime.final_report_path is not None
    assert runtime.final_journal_path is not None
    assert runtime.final_report_path.is_file()
    assert runtime.final_journal_path.is_file()
    summary = json.loads(runtime.final_report_path.read_text(encoding="utf-8"))
    assert summary["termination_reason"] == latest_session["termination_reason"]
    assert summary["snapshot"]["state"] == "stopped"


@pytest.mark.asyncio
async def test_monotonic_deadline_fires_without_any_market_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounded deadline must not depend on a forming-only or silent stream."""
    client = _SilentClient()
    runtime = _build_runtime(tmp_path, client=client)
    runtime.config = replace(runtime.config, max_runtime_seconds=1.0, startup_grace_seconds=30.0)
    runtime._first_candle_received = True
    runtime._publish_runtime_snapshot = lambda: None  # type: ignore[method-assign]

    real_sleep = asyncio.sleep
    clock = {"wall": 1000.0, "mono": 10.0}
    release = asyncio.Event()
    monkeypatch.setattr(runtime_module.time, "time", lambda: clock["wall"])
    monkeypatch.setattr(runtime_module.time, "monotonic", lambda: clock["mono"])

    async def _held_sleep(_seconds: float) -> None:
        await release.wait()

    monkeypatch.setattr(runtime_module.asyncio, "sleep", _held_sleep)
    task = asyncio.create_task(runtime._max_runtime_seconds_timeout())
    await real_sleep(0)

    clock["wall"] += 2.0
    clock["mono"] += 2.0
    release.set()
    await task

    assert runtime._shutdown_event.is_set()
    assert runtime.state == RuntimeState.STOPPING
    assert str(runtime._termination_reason).startswith("MAX_RUNTIME_REACHED:")
    assert client.reconnect_requests == 0


@pytest.mark.asyncio
async def test_emergency_stop_during_silence_preserves_terminal_reason_and_error(
    tmp_path: Path,
) -> None:
    """An operator kill must publish its own reason, never controller defaults."""
    client = _SilentClient()
    runtime = _build_runtime(tmp_path, client=client)
    runtime.emergency_stop("operator kill during silent feed")

    latest_session = json.loads((tmp_path / "latest_session.json").read_text(encoding="utf-8"))
    latest_snapshot = _read_latest_snapshot(tmp_path)
    assert latest_session["state"] == "stopped"
    assert (
        latest_session["termination_reason"] == "EMERGENCY_STOP: operator kill during silent feed"
    )
    assert latest_snapshot["termination_reason"] == latest_session["termination_reason"]
    assert latest_snapshot["last_error"] == "operator kill during silent feed"
    assert latest_snapshot["authentication_status"] == AuthStatus.CONNECTED_READ_ONLY.value
    assert latest_snapshot["feed_health"] != "authenticated"


def test_shadow_activation_reuses_one_dashboard_owned_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selecting shadow must not start a second capture worker."""
    service = DesktopObservationService(
        journal=SidecarJournal(tmp_path / "shadow"), interval_seconds=0.5
    )

    def _install_adapter() -> None:
        service.adapter = SimpleNamespace(
            observe=lambda: unavailable_snapshot("offline test observation")
        )

    monkeypatch.setattr(service, "install_windows_adapter", _install_adapter)
    try:
        service.activate()
        first_thread = service._thread
        assert first_thread is not None
        assert service.is_running is True

        service.activate()
        assert service._thread is first_thread
    finally:
        service.stop()


@pytest.mark.asyncio
async def test_continuous_paper_telemetry_failure_is_published_never_raised(
    tmp_path: Path,
) -> None:
    session = ContinuousPaperSession(tmp_path)

    class _BrokenRuntime:
        is_running = False
        final_report_path = None
        final_journal_path = None

        def get_status_snapshot(self) -> Any:
            raise RuntimeError("intentional telemetry failure")

    session._publish(_BrokenRuntime(), state="ERROR")  # type: ignore[arg-type]
    published = session.latest_snapshot().data
    assert published["session_state"] == "ERROR"
    assert "Telemetry failure" in published["last_error"]
