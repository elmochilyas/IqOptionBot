"""Deterministic offline regressions for completed-candle gap recovery.

No broker socket is opened. All historical backfill frames are in-memory
fixtures, all recovery calls are read-only, and no genuine order is submitted.
These tests prove that one missing bar cannot permanently latch later completed
candles, while PAPER decisions remain gated until verified data and buffer
readiness are restored.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.auth.state import AuthStatus
from iqoption_research.bot.controller import BotConfig, BotController, BotMode
from iqoption_research.bot.runtime import ContinuousBotRuntime, RuntimeConfig, RuntimeState
from iqoption_research.connectors.iqoption.exceptions import (
    ConnectionError as ClientConnectionError,
)
from iqoption_research.desktop_observation.journal import DECISIONS_FILE, SidecarJournal
from iqoption_research.desktop_observation.paper import ObservedPaperEngine
from iqoption_research.desktop_observation.service import (
    DesktopObservationService,
    NullAdapter,
)
from iqoption_research.inference.pipeline import InferenceResult
from iqoption_research.models.connection import ConnectionState
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.observation.adapter import (
    MarketObservationAdapter,
    ObservationAuthorizationToken,
    ObservationMode,
)
from iqoption_research.observation.candle_recovery import (
    CandleRecoveryStage,
    CandleRecoveryState,
)
from iqoption_research.observation.clock import ClockDriftResult, ClockDriftVerdict
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.streaming.events import (
    StreamValidationVerdict,
    validate_streaming_candle,
)

TOKEN = ObservationAuthorizationToken(
    token_hash="offline-gap-recovery-token",
    authorized_by="TestOperator",
)


class _AcceptAllClock:
    """Deterministic clock double; timestamp freshness is checked separately."""

    def evaluate(
        self,
        candle_to_ts: float,
        *,
        current_local_ts: float | None = None,
        is_replay: bool = False,
    ) -> ClockDriftResult:
        return ClockDriftResult(
            verdict=ClockDriftVerdict.SYNCHRONIZED,
            is_acceptable=True,
            drift_seconds=0.0,
            local_utc_ts=current_local_ts or candle_to_ts,
            candle_ts=candle_to_ts,
            message="deterministic offline clock",
        )


class _AuthDouble:
    """Read-only auth double with bounded in-memory logout."""

    def __init__(self) -> None:
        self.state_machine = SimpleNamespace(current_state=AuthStatus.CONNECTED_READ_ONLY)
        self.session = SimpleNamespace(
            is_active=True,
            account_id=None,
            is_practice_verified=False,
            practice_verification_status="CONFLICTING_ACCOUNT_INDICATORS",
            server_account_type="UNKNOWN",
        )
        self.logged_out = False

    async def logout(self) -> bool:
        self.logged_out = True
        return True


class _AlwaysCallPipeline:
    """Deterministic inference double; decision thresholds remain untouched."""

    model_name = "logistic_regression"

    def infer(self, feature_row: Any) -> InferenceResult:
        return InferenceResult(
            direction=SignalDirection.CALL,
            calibrated_probability=0.62,
            raw_probability=0.62,
            confidence=0.12,
            abstention_reason=None,
            latency_ms=0.0,
            candle_timestamp=int(feature_row.available_at_ts),
            model_name=self.model_name,
            feature_count=len(feature_row.features),
            calibrated_prob_up=0.62,
            side_probability=0.62,
        )


class _FakeClient:
    """Read-only client double with scripted historical frames and no socket."""

    def __init__(self, backfill: list[Candle] | None = None) -> None:
        self.state = ConnectionState.READY
        self.fail_reason: Any = None
        self.is_closed = False
        self.offline = False
        self.reconnect_attempts = 0
        self.reconnect_requests_total = 0
        self.reconnect_noops_total = 0
        self.reconnect_exhaustions_total = 0
        self.last_reconnect_result = "none"
        self.last_reconnect_reason: str | None = None
        self.last_message_at = time.monotonic()
        self.backfill = tuple(backfill or ())
        self.get_candle_calls: list[dict[str, Any]] = []

    async def get_candles(
        self,
        symbol: str,
        size: CandleSize,
        count: int,
        *,
        endtime: int | None = None,
    ) -> SimpleNamespace:
        self.get_candle_calls.append({
            "symbol": symbol,
            "size": size.value,
            "count": count,
            "endtime": endtime,
        })
        return SimpleNamespace(
            candles=self.backfill,
            errors=(),
            source="iqoption",
        )

    async def request_reconnect(self, reason: Any) -> bool:
        self.reconnect_requests_total += 1
        self.last_reconnect_result = "success"
        self.last_reconnect_reason = str(getattr(reason, "value", reason))
        return True

    async def close(self) -> None:
        self.is_closed = True


def _candle(
    to_ts: int,
    *,
    complete: bool = True,
    provenance: str = "streaming",
    symbol: str = "EURUSD",
    close: float | None = None,
) -> Candle:
    price = close if close is not None else 1.0850 + ((to_ts // 60) % 5) * 0.0001
    return Candle(
        active_id=1,
        symbol=symbol,
        size=CandleSize.MIN_1,
        from_ts=to_ts - 60,
        to_ts=to_ts,
        at_ts=to_ts * 1_000_000_000,
        open=price - 0.0001,
        high=price + 0.0002,
        low=price - 0.0002,
        close=price,
        volume=100,
        bid=price - 0.00005,
        ask=price + 0.00005,
        is_complete=complete,
        provenance=provenance,
        identity_provenance="explicit_broker_metadata",
    )


def _build_runtime(
    tmp_path: Path,
    client: _FakeClient,
    *,
    max_attempts: int = 3,
    allow_fresh_warmup: bool = True,
) -> tuple[ContinuousBotRuntime, BotController]:
    config = RuntimeConfig(
        symbol="EURUSD",
        candle_size_seconds=60,
        mode=BotMode.OBSERVE_ONLY,
        observation_token=TOKEN,
        dev_mock=True,
        require_practice_verification=False,
        max_runtime_seconds=None,
        max_candle_recovery_attempts=max_attempts,
        allow_fresh_warmup_after_gap=allow_fresh_warmup,
    )
    runtime = ContinuousBotRuntime(
        config=config,
        auth_manager=_AuthDouble(),  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        sessions_dir=tmp_path,
    )
    adapter = MarketObservationAdapter(
        mode=ObservationMode.OBSERVE_ONLY,
        symbol="EURUSD",
        candle_size_seconds=60,
        authorization_token=TOKEN,
        clock_validator=_AcceptAllClock(),  # type: ignore[arg-type]
    )
    controller = BotController(
        config=BotConfig(
            symbol="EURUSD",
            candle_size_seconds=60,
            mode=BotMode.OBSERVE_ONLY,
            observation_token=TOKEN,
            sessions_dir=tmp_path,
        ),
        observation_adapter=adapter,
    )
    controller.start()
    runtime._controller = controller
    runtime._session_id = controller.session.session_id
    runtime._started_at = time.time()
    return runtime, controller


def _feed_initial(controller: BotController, count: int, *, start_ts: int = 100) -> int:
    anchor = start_ts
    for index in range(count):
        candle = _candle(start_ts + index * 60)
        result = controller.process_candle(
            candle, now_ts=float(candle.to_ts + 1), persist_snapshot=False
        )
        assert result is not None
        anchor = candle.to_ts
    return anchor


def _gap_candidate(anchor_to_ts: int) -> Candle:
    # One bar is missing: [anchor_to_ts, anchor_to_ts + 60).
    return _candle(anchor_to_ts + 120)


def _read_snapshot(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "latest_snapshot.json").read_text(encoding="utf-8"))


def test_missing_bar_latches_all_later_completed_candles_until_explicit_resync() -> None:
    """Pre-fix mechanism reproduced at the validator boundary, without weakening it."""
    adapter = MarketObservationAdapter(
        mode=ObservationMode.OBSERVE_ONLY,
        symbol="EURUSD",
        candle_size_seconds=60,
        authorization_token=TOKEN,
        clock_validator=_AcceptAllClock(),  # type: ignore[arg-type]
    )
    for to_ts in (100, 160, 220):
        event = adapter.process_incoming_candle(_candle(to_ts), current_now_ts=float(to_ts))
        assert event.is_valid

    for to_ts in (280, 340, 400):
        forming = _candle(to_ts, complete=False)
        assert (
            adapter.process_incoming_candle(forming, current_now_ts=float(to_ts)).validation.verdict
            is StreamValidationVerdict.INCOMPLETE
        )

    rejected: list[tuple[int, StreamValidationVerdict, str]] = []
    for to_ts in (340, 400, 460):
        event = adapter.process_incoming_candle(
            _candle(to_ts, close=1.09 + (to_ts % 3) * 0.0001),
            current_now_ts=float(to_ts),
        )
        rejected.append((to_ts, event.validation.verdict, event.validation.message))

    assert adapter.latest_candle is not None and adapter.latest_candle.to_ts == 220
    assert adapter.accepted_count == 3
    assert adapter.gaps_count == 3
    assert all(item[1] is StreamValidationVerdict.GAP_DISCONTINUITY for item in rejected)
    assert all("previous to_ts=220" in item[2] for item in rejected)

    # The correction is an explicit continuity repair with a verified broker bar,
    # never a relaxation of the gap verdict itself.
    missing_bar = _candle(280, provenance="historical")
    assert validate_streaming_candle(missing_bar, is_replay=True).is_valid
    adapter.restore_continuity(missing_bar, now_ts=280.0, record_fresh_arrival=False)
    repaired = adapter.process_incoming_candle(_candle(340), current_now_ts=340.0)
    assert repaired.is_valid
    assert repaired.validation.verdict is StreamValidationVerdict.VALID
    assert adapter.latest_candle is not None and adapter.latest_candle.to_ts == 340


@pytest.mark.asyncio
async def test_verified_backfill_restores_continuity_without_retrospective_decisions(
    tmp_path: Path,
) -> None:
    """One missing bar is repaired from verified history; PAPER waits for fresh data."""
    missing_bar = _candle(1900, provenance="historical")
    client = _FakeClient([missing_bar])
    runtime, controller = _build_runtime(tmp_path, client)
    anchor = _feed_initial(controller, 30)
    assert anchor == 1840
    assert controller.engine.feature_buffer.status.value == "ready"

    predictions_before = controller.session.prediction_count
    trades_before = controller.engine.portfolio.total_trades
    candidate = _gap_candidate(anchor)
    assert (
        controller.process_candle(
            candidate, now_ts=float(candidate.to_ts + 1), persist_snapshot=False
        )
        is None
    )
    validation = controller.observation_adapter.last_validation
    assert validation is not None
    assert validation.verdict is StreamValidationVerdict.GAP_DISCONTINUITY

    await runtime._recover_completed_candle_gap(
        candidate, validation, observed_at_ts=float(candidate.to_ts)
    )

    state = runtime._candle_recovery
    assert state.stage is CandleRecoveryStage.CONTINUITY_RESTORED
    assert state.attempts == 1
    assert "verified_historical_backfill:1 bars" in state.backfill_result
    assert controller.observation_adapter.latest_candle is not None
    assert controller.observation_adapter.latest_candle.to_ts == candidate.to_ts
    assert controller.paper_decision_permission == "BLOCKED"
    assert controller.session.prediction_count == predictions_before
    assert controller.engine.portfolio.total_trades == trades_before

    diagnostic = state.diagnostics[-1].to_dict()
    assert diagnostic["verdict"] == "gap_discontinuity"
    assert diagnostic["expected_from_ts"] == anchor
    assert diagnostic["missing_interval"]["anchor_to_ts"] == anchor
    assert diagnostic["missing_interval"]["missing_to_ts_exclusive"] == candidate.from_ts
    assert diagnostic["recovery_stage"] == "continuity_restored"
    assert "verified_historical_backfill" in diagnostic["backfill_result"]

    published = _read_snapshot(tmp_path)
    assert published["candle_recovery_stage"] == "continuity_restored"
    assert published["candle_recovery_attempts"] == 1
    assert published["paper_decision_permission"] == "BLOCKED"
    assert published["candle_rejection_diagnostics"][-1]["verdict"] == "gap_discontinuity"
    assert published["candle_rejection_diagnostics"][-1]["reason"] == validation.message

    # The next genuine candle refreshes health but cannot trade while the
    # independent recovery gate is still active.
    fresh = _candle(candidate.to_ts + 60)
    assert (
        controller.process_candle(fresh, now_ts=float(fresh.to_ts + 1), persist_snapshot=False)
        is None
    )
    assert controller.observation_adapter.accepted_count == 31
    assert controller.session.prediction_count == predictions_before

    await runtime._after_accepted_completed_candle()
    assert state.stage is CandleRecoveryStage.RESUMED
    assert controller.paper_decision_permission == "ALLOWED"

    next_candle = _candle(fresh.to_ts + 60)
    assert (
        controller.process_candle(
            next_candle, now_ts=float(next_candle.to_ts + 1), persist_snapshot=False
        )
        is not None
    )
    assert controller.session.prediction_count == predictions_before + 1
    assert controller.engine.portfolio.total_trades == trades_before


@pytest.mark.asyncio
async def test_missing_backfill_uses_authorized_fresh_warmup_and_waits_for_buffer(
    tmp_path: Path,
) -> None:
    """A fresh warmup fallback never resumes PAPER before the buffer is ready."""
    client = _FakeClient([])
    runtime, controller = _build_runtime(tmp_path, client)
    anchor = _feed_initial(controller, 4)
    candidate = _gap_candidate(anchor)
    controller.process_candle(candidate, now_ts=float(candidate.to_ts + 1), persist_snapshot=False)
    validation = controller.observation_adapter.last_validation
    assert validation is not None

    await runtime._recover_completed_candle_gap(
        candidate, validation, observed_at_ts=float(candidate.to_ts)
    )
    assert runtime._candle_recovery.stage is CandleRecoveryStage.FRESH_WARMUP_STARTED
    assert "fresh_contiguous_warmup" in runtime._candle_recovery.backfill_result
    assert controller.paper_decision_permission == "BLOCKED"
    assert controller.engine.feature_buffer.status.value == "warming_up"

    # A successful transport reconnect is not completed-candle recovery.
    assert await client.request_reconnect("timeout") is True
    runtime._publish_runtime_snapshot()
    assert runtime._candle_recovery.stage is not CandleRecoveryStage.RESUMED
    assert controller.paper_decision_permission == "BLOCKED"

    resumed_at: int | None = None
    for index in range(1, 40):
        fresh = _candle(candidate.to_ts + index * 60)
        controller.process_candle(fresh, now_ts=float(fresh.to_ts + 1), persist_snapshot=False)
        await runtime._after_accepted_completed_candle()
        if runtime._candle_recovery.stage is CandleRecoveryStage.RESUMED:
            resumed_at = fresh.to_ts
            break

    assert resumed_at is not None
    assert controller.paper_decision_permission == "ALLOWED"
    assert controller.engine.feature_buffer.status.value == "ready"

    predictions_after_resume = controller.session.prediction_count
    next_candle = _candle(resumed_at + 60)
    assert (
        controller.process_candle(
            next_candle, now_ts=float(next_candle.to_ts + 1), persist_snapshot=False
        )
        is not None
    )
    assert controller.session.prediction_count > predictions_after_resume


@pytest.mark.asyncio
async def test_duplicate_and_out_of_order_backfill_is_sanitized(tmp_path: Path) -> None:
    """Broker duplicates are removed and reversed order is restored deterministically."""
    valid = _candle(1900, provenance="historical")
    duplicate = _candle(1900, provenance="historical")
    older = _candle(1840, provenance="historical")
    client = _FakeClient([valid, duplicate, older])  # deliberately not chronological
    runtime, controller = _build_runtime(tmp_path, client)
    anchor = _feed_initial(controller, 30)
    candidate = _gap_candidate(anchor)
    controller.process_candle(candidate, now_ts=float(candidate.to_ts + 1), persist_snapshot=False)
    validation = controller.observation_adapter.last_validation
    assert validation is not None

    await runtime._recover_completed_candle_gap(
        candidate, validation, observed_at_ts=float(candidate.to_ts)
    )

    assert runtime._candle_recovery.stage is CandleRecoveryStage.CONTINUITY_RESTORED
    assert runtime._candle_recovery.duplicates_removed == 1
    assert runtime._candle_recovery.out_of_order_reordered is True
    assert "duplicates_removed=1" in runtime._candle_recovery.backfill_result
    assert "out_of_order_reordered=1" in runtime._candle_recovery.backfill_result
    assert controller.paper_decision_permission == "BLOCKED"


@pytest.mark.asyncio
async def test_invalid_backfill_exhausts_bounded_budget(tmp_path: Path) -> None:
    """Invalid broker data fails closed and consumes one bounded recovery cycle."""
    wrong_symbol = _candle(1900, provenance="historical", symbol="EURUSD-OTC")
    client = _FakeClient([wrong_symbol])
    runtime, controller = _build_runtime(tmp_path, client, max_attempts=1, allow_fresh_warmup=False)
    anchor = _feed_initial(controller, 30)
    candidate = _gap_candidate(anchor)
    controller.process_candle(candidate, now_ts=float(candidate.to_ts + 1), persist_snapshot=False)
    validation = controller.observation_adapter.last_validation
    assert validation is not None

    await runtime._recover_completed_candle_gap(
        candidate, validation, observed_at_ts=float(candidate.to_ts)
    )

    assert runtime._candle_recovery.stage is CandleRecoveryStage.EXHAUSTED
    assert runtime._candle_recovery.attempts == 1
    assert "invalid_verified_backfill_candle" in runtime._candle_recovery.backfill_result
    assert runtime.state is RuntimeState.ERROR
    assert str(runtime._termination_reason).startswith("CANDLE_RECOVERY_EXHAUSTED:")
    assert controller.paper_decision_permission == "BLOCKED"

    # Repeats and forming frames cannot spend another recovery attempt.
    for index in range(5):
        controller.process_candle(
            _candle(candidate.to_ts + index * 60, complete=False),
            now_ts=float(candidate.to_ts + index),
            persist_snapshot=False,
        )
    await runtime._recover_completed_candle_gap(
        candidate, validation, observed_at_ts=float(candidate.to_ts)
    )
    assert runtime._candle_recovery.attempts == 1


def test_bounded_recovery_state_ignores_same_gap_and_expired_deadline() -> None:
    """The recovery budget is independent of forming frames and repeated gaps."""
    state = CandleRecoveryState(max_attempts=2, timeout_seconds=60.0)
    assert (
        state.begin_gap(
            anchor_to_ts=100,
            candidate_from_ts=160,
            candidate_to_ts=220,
            timeframe_seconds=60,
            now_monotonic=10.0,
        )
        is True
    )
    deadline = state.deadline_monotonic
    assert state.begin_attempt() is True
    assert (
        state.begin_gap(
            anchor_to_ts=100,
            candidate_from_ts=160,
            candidate_to_ts=220,
            timeframe_seconds=60,
            now_monotonic=999.0,
        )
        is False
    )
    assert state.deadline_monotonic == deadline
    assert state.attempts == 1
    assert state.is_exhausted(now_monotonic=10.0) is False
    assert state.is_exhausted(now_monotonic=DEADLINE_EPSILON_DELTA) is True


DEADLINE_EPSILON_DELTA = 10.0 + 60.0


@pytest.mark.asyncio
async def test_recovery_exhaustion_preserves_operator_emergency_stop(tmp_path: Path) -> None:
    """Completed-candle recovery never clears an emergency stop or its risk latch."""
    client = _FakeClient([_candle(1900, provenance="historical", symbol="EURUSD-OTC")])
    runtime, controller = _build_runtime(tmp_path, client, max_attempts=1, allow_fresh_warmup=False)
    anchor = _feed_initial(controller, 30)
    candidate = _gap_candidate(anchor)
    controller.process_candle(candidate, now_ts=float(candidate.to_ts + 1), persist_snapshot=False)
    validation = controller.observation_adapter.last_validation
    assert validation is not None

    runtime.emergency_stop("offline operator kill")
    halted = controller.risk_manager.is_halted
    await runtime._recover_completed_candle_gap(
        candidate, validation, observed_at_ts=float(candidate.to_ts)
    )

    assert halted is True
    assert controller.risk_manager.is_halted is True
    assert runtime._termination_reason == "EMERGENCY_STOP: offline operator kill"
    assert runtime.state is RuntimeState.STOPPED
    assert runtime._candle_recovery.stage is CandleRecoveryStage.EXHAUSTED
    assert controller.paper_decision_permission == "BLOCKED"


@pytest.mark.asyncio
async def test_operator_stop_socket_closure_is_classified_as_stopped(tmp_path: Path) -> None:
    """A socket closed because the operator stopped is not a runtime failure."""
    client = _FakeClient()
    runtime = ContinuousBotRuntime(
        config=RuntimeConfig(
            mode=BotMode.OBSERVE_ONLY,
            observation_token=TOKEN,
            dev_mock=True,
            require_practice_verification=False,
            max_runtime_seconds=None,
        ),
        auth_manager=_AuthDouble(),  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        sessions_dir=tmp_path,
    )

    async def _closing_stream() -> None:
        runtime.request_stop()
        runtime._last_error = "WebSocket connection closed"
        assert runtime._controller is not None
        runtime._controller.monitor.record_error("WebSocket connection closed")
        raise ClientConnectionError("WebSocket connection closed")

    runtime._run_live_observation_loop = _closing_stream  # type: ignore[method-assign]
    await runtime.run()

    latest = _read_snapshot(tmp_path)
    assert runtime.state is RuntimeState.STOPPED
    assert runtime._termination_reason is not None
    assert runtime._termination_reason.startswith("OPERATOR_STOP:")
    assert latest["state"] == "stopped"
    assert latest["termination_reason"].startswith("OPERATOR_STOP:")
    assert latest["last_error"] != "WebSocket connection closed"
    assert "WebSocket connection closed" in latest["error_history"][-1]


@pytest.mark.asyncio
async def test_unexpected_socket_closure_remains_an_error(tmp_path: Path) -> None:
    """A genuine unrequested closure must still fail closed."""
    client = _FakeClient()
    runtime = ContinuousBotRuntime(
        config=RuntimeConfig(
            mode=BotMode.OBSERVE_ONLY,
            observation_token=TOKEN,
            dev_mock=True,
            require_practice_verification=False,
            max_runtime_seconds=None,
        ),
        auth_manager=_AuthDouble(),  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        sessions_dir=tmp_path,
    )

    async def _broken_stream() -> None:
        raise ClientConnectionError("WebSocket connection closed")

    runtime._run_live_observation_loop = _broken_stream  # type: ignore[method-assign]
    with pytest.raises(ClientConnectionError, match="WebSocket connection closed"):
        await runtime.run()

    latest = _read_snapshot(tmp_path)
    assert runtime.state is RuntimeState.ERROR
    assert str(runtime._termination_reason).startswith("ERROR:")
    assert latest["state"] == "error"
    assert latest["last_error"] == "WebSocket connection closed"


@pytest.mark.asyncio
async def test_desktop_shadow_wrapper_forwards_recovery_gate_without_retrospective_orders(
    tmp_path: Path,
) -> None:
    """The supervised one-hour configuration accepts both decision permissions.

    Continuous PAPER runtime, Desktop Shadow wrapper, genuine observation, and
    candle-gap recovery are active. The wrapper must forward ``False`` during
    recovery so the engine warms/settles without inference or retrospective
    orders, then resume normal prospective decisions after verified recovery.
    """
    start_ts = 1_796_036_640
    client = _FakeClient()
    config = RuntimeConfig(
        symbol="EURUSD",
        candle_size_seconds=60,
        mode=BotMode.OBSERVE_ONLY,
        observation_token=TOKEN,
        dev_mock=True,
        require_practice_verification=False,
        max_runtime_seconds=None,
        desktop_observation_shadow=True,
        enable_candle_gap_recovery=True,
    )
    service = DesktopObservationService(NullAdapter(), journal=SidecarJournal(tmp_path / "sidecar"))
    controller = BotController(
        BotConfig(
            symbol="EURUSD",
            candle_size_seconds=60,
            mode=BotMode.OBSERVE_ONLY,
            observation_token=TOKEN,
            sessions_dir=tmp_path,
        ),
        inference_pipeline=_AlwaysCallPipeline(),  # type: ignore[arg-type]
        allow_actionable_signals=True,
        observation_adapter=MarketObservationAdapter(
            mode=ObservationMode.OBSERVE_ONLY,
            symbol="EURUSD",
            candle_size_seconds=60,
            authorization_token=TOKEN,
            clock_validator=_AcceptAllClock(),  # type: ignore[arg-type]
        ),
    )
    controller.start()
    runtime = ContinuousBotRuntime(
        config=config,
        auth_manager=_AuthDouble(),  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        sessions_dir=tmp_path,
        controller=controller,
        desktop_observation_service=service,
    )
    runtime._session_id = controller.session.session_id
    runtime._started_at = time.time()

    try:
        assert isinstance(controller.engine, ObservedPaperEngine)
        recorder = runtime.desktop_shadow_recorder
        assert recorder is controller.engine.shadow_recorder

        # Contiguous genuine completed candles open and settle PAPER orders before
        # the gap. Rising closes keep the deterministic CALL pipeline permitted.
        for index in range(30):
            candle = _candle(
                start_ts + index * 60,
                close=1.0800 + index * 0.0001,
            )
            assert (
                controller.process_candle(
                    candle, now_ts=float(candle.to_ts), persist_snapshot=False
                )
                is not None
            )

        predictions_before = controller.session.prediction_count
        new_orders_before = sum(
            1 for step in controller.engine.history if step.new_order is not None
        )
        settled_before = len(controller.session.settled_orders)
        anchor = start_ts + 29 * 60
        candidate = _candle(
            anchor + 120,
            close=1.0800 + 31 * 0.0001,
        )

        # The rejected completed stream candle starts bounded recovery, never a
        # retrospective decision.
        assert (
            controller.process_candle(
                candidate, now_ts=float(candidate.to_ts), persist_snapshot=False
            )
            is None
        )
        validation = controller.observation_adapter.last_validation
        assert validation is not None
        assert validation.verdict is StreamValidationVerdict.GAP_DISCONTINUITY

        client.backfill = (
            _candle(
                anchor + 60,
                provenance="historical",
                close=1.0800 + 30 * 0.0001,
            ),
        )
        await runtime._recover_completed_candle_gap(
            candidate, validation, observed_at_ts=float(candidate.to_ts)
        )
        assert runtime._candle_recovery.stage is CandleRecoveryStage.CONTINUITY_RESTORED
        assert controller.paper_decision_permission == "BLOCKED"
        assert controller.session.prediction_count == predictions_before
        assert (
            sum(1 for step in controller.engine.history if step.new_order is not None)
            == new_orders_before
        )

        # A later genuine completed candle is still blocked from decisions. The
        # forwarded False keeps causal warming active, but the skipped target
        # candle must never be substituted: the affected order stays unresolved.
        fresh = _candle(candidate.to_ts + 60, close=1.0800 + 32 * 0.0001)
        assert (
            controller.process_candle(fresh, now_ts=float(fresh.to_ts), persist_snapshot=False)
            is None
        )
        assert len(controller.session.settled_orders) == settled_before
        unresolved = [
            order
            for order in controller.engine.state_machine.all_orders
            if order.metadata.get("settlement_status") == "UNRESOLVED_NO_TARGET_CANDLE"
        ]
        assert unresolved
        assert unresolved[-1].exit_price is None
        assert unresolved[-1].simulated_pnl is None
        assert controller.session.prediction_count == predictions_before
        assert (
            sum(1 for step in controller.engine.history if step.new_order is not None)
            == new_orders_before
        )

        assert recorder is not None
        recorder.flush(timeout_seconds=2.0)
        decisions_path = service.journal.directory / DECISIONS_FILE
        blocked_decisions = [
            json.loads(line)["record"]
            for line in decisions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert blocked_decisions[-1]["order_id"] is None
        assert blocked_decisions[-1]["risk_status"] == "NO_ACTIONABLE_DECISION"

        # Verified recovery plus a fresh accepted candle restores PAPER permission.
        await runtime._after_accepted_completed_candle()
        assert runtime._candle_recovery.stage is CandleRecoveryStage.RESUMED
        assert controller.paper_decision_permission == "ALLOWED"

        prospective = _candle(fresh.to_ts + 60, close=1.0800 + 33 * 0.0001)
        assert (
            controller.process_candle(
                prospective,
                now_ts=float(prospective.to_ts),
                persist_snapshot=False,
            )
            is not None
        )
        assert controller.session.prediction_count == predictions_before + 1
        assert (
            sum(1 for step in controller.engine.history if step.new_order is not None)
            == new_orders_before + 1
        )

        recorder.flush(timeout_seconds=2.0)
        resumed_decisions = [
            json.loads(line)["record"]
            for line in decisions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert resumed_decisions[-1]["order_id"] is not None
    finally:
        if runtime.desktop_shadow_recorder is not None:
            runtime.desktop_shadow_recorder.close()
