"""Deterministic offline PAPER lifecycle and safety-audit regressions.

These tests use only local fixtures and in-memory doubles: no broker socket,
authoritative wallet refresh, genuine order, or real-money path is exercised.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from iqoption_research.bot.controller import BotConfig, BotController, BotMode
from iqoption_research.bot.journal import JournalRecord
from iqoption_research.bot.session import TradingSession
from iqoption_research.execution.engine import PaperTradingConfig, PaperTradingEngine
from iqoption_research.execution.models import OrderSide, OrderState
from iqoption_research.execution.risk import RiskConfig
from iqoption_research.execution.safety import (
    AccountEvidenceSource,
    PracticeSafetyVerdict,
)
from iqoption_research.execution.state_machine import ExecutionJournal
from iqoption_research.inference.pipeline import InferenceResult
from iqoption_research.models.market import Candle
from iqoption_research.observation.adapter import ObservationAuthorizationToken
from iqoption_research.research.backtest.models import SignalDirection
from tests.fixtures.synthetic_market import create_deterministic_synthetic_candles

TOKEN = ObservationAuthorizationToken(
    token_hash="offline-paper-lifecycle",
    authorized_by="TestOperator",
)


class _ScriptedPipeline:
    """Tiny inference double emitting directional calls only on chosen candles."""

    def __init__(self, decisions: dict[int, SignalDirection]) -> None:
        self.model_name = "candidate_h1_rf"
        self._decisions = decisions
        self.calls: list[int] = []

    def infer(self, feature_row: Any) -> InferenceResult:
        ts = int(feature_row.candle_to_ts)
        self.calls.append(ts)
        direction = self._decisions.get(ts, SignalDirection.HOLD)
        directional = direction is not SignalDirection.HOLD
        probability = 0.72 if directional else 0.5
        return InferenceResult(
            direction=direction,
            calibrated_probability=probability,
            raw_probability=probability,
            confidence=0.72 if directional else 0.0,
            abstention_reason=None if directional else "OFFLINE_TEST_HOLD",
            latency_ms=0.1,
            candle_timestamp=ts,
            model_name=self.model_name,
            feature_count=len(feature_row.features),
            calibrated_prob_up=probability,
            side_probability=probability,
        )


def _candles() -> list[Candle]:
    # Deterministic deltas: +0.00015, -0.00010, 0.0 repeating every three bars.
    return create_deterministic_synthetic_candles(
        count=36,
        start_ts=1_700_000_000,
    )


def test_offline_paper_lifecycle_covers_win_loss_and_tie(tmp_path: Path) -> None:
    """One deterministic session proves the complete local PAPER lifecycle."""
    candles = _candles()
    # Decision candles are chosen so the next completed candle is DOWN / flat / UP.
    decisions = {
        candles[24].to_ts: SignalDirection.PUT,  # win
        candles[25].to_ts: SignalDirection.CALL,  # tie
        candles[26].to_ts: SignalDirection.PUT,  # loss
    }
    pipeline = _ScriptedPipeline(decisions)
    journal_path = tmp_path / "prediction_journal.jsonl"
    orders_db = tmp_path / "paper_orders.sqlite"

    session = TradingSession(
        session_id="offline_paper_lifecycle",
        initial_balance=10_000.0,
        journal_path=journal_path,
        sessions_dir=tmp_path,
    )

    def _attach_order_journal(engine: PaperTradingEngine) -> PaperTradingEngine:
        engine.state_machine.journal = ExecutionJournal(orders_db)
        return engine

    controller = BotController(
        config=BotConfig(
            symbol="EURUSD",
            mode=BotMode.OFFLINE_REPLAY,
            candle_size_seconds=60,
            initial_balance=10_000.0,
            fixed_stake=10.0,
            payout_rate=0.85,
            risk_config=replace(RiskConfig(), loss_cooldown_seconds=0.0),
            sessions_dir=tmp_path,
        ),
        inference_pipeline=pipeline,  # type: ignore[arg-type]
        paper_engine_observer=_attach_order_journal,
        session=session,
        allow_actionable_signals=True,
    )
    controller.start()

    opened: list[int] = []
    for candle in candles:
        step = controller.process_candle(candle, now_ts=float(candle.to_ts), persist_snapshot=False)
        if step is not None and step.new_order is not None:
            opened.append(candle.to_ts)

    assert opened == sorted(decisions)
    assert len(controller.session.settled_orders) == 3
    assert {order.side for order in controller.session.settled_orders} == {
        OrderSide.PUT,
        OrderSide.CALL,
    }
    assert all(
        order.state in {OrderState.SETTLED, OrderState.SIMULATED_SETTLED}
        for order in controller.session.settled_orders
    )

    pnls = sorted(float(order.simulated_pnl or 0.0) for order in controller.session.settled_orders)
    assert pnls == [-10.0, 0.0, 8.5]
    assert controller.portfolio_balance == pytest.approx(9_998.5)
    assert controller.portfolio_balance == pytest.approx(10_000.0 + sum(pnls))

    session.save_to_disk()
    journal_rows = [
        json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(journal_rows) >= 3
    decision_rows = [row for row in journal_rows if row["candle_to_ts"] in decisions]
    assert len(decision_rows) == 3
    assert {row["direction"] for row in decision_rows} == {"UP", "DOWN"}
    assert {row["outcome_status"] for row in decision_rows} == {
        "correct",
        "incorrect",
        "tie",
    }
    assert all(row["verification_source"] == "local_simulation" for row in decision_rows)
    assert all(row["safety_verdict"] == "permitted_practice" for row in decision_rows)
    assert all(row["original_rejection_reason"] is None for row in decision_rows)

    connection = sqlite3.connect(orders_db)
    try:
        states = [
            row[0]
            for row in connection.execute("SELECT state FROM orders ORDER BY created_ts").fetchall()
        ]
    finally:
        connection.close()
    assert states == [OrderState.SIMULATED_SETTLED.value] * 3


def test_local_simulation_refresh_allows_but_authoritative_without_timestamp_fails_closed() -> None:
    candles = _candles()
    target_ts = candles[25].to_ts

    def _signal(row: Any) -> tuple[SignalDirection, float]:
        if int(row.candle_to_ts) == target_ts:
            return SignalDirection.CALL, 0.72
        return SignalDirection.HOLD, 0.5

    local_engine = PaperTradingEngine(PaperTradingConfig(is_replay=True), signal_generator=_signal)
    for candle in candles[:25]:
        local_engine.process_candle(candle, now_ts=float(candle.to_ts))
    # Simulate the original long-lived local fixture that used to look stale.
    local_engine._last_verification_ts = float(target_ts) - 10_000.0
    local_step = local_engine.process_candle(candles[25], now_ts=float(candles[25].to_ts))
    assert local_step.new_order is not None
    assert local_step.safety_permitted is True
    assert local_step.account_evidence_source is AccountEvidenceSource.LOCAL_SIMULATION
    assert local_step.safety_verification_age_seconds == pytest.approx(0.0)

    authoritative_engine = PaperTradingEngine(
        PaperTradingConfig(is_replay=True), signal_generator=_signal
    )
    for candle in candles[:25]:
        authoritative_engine.process_candle(candle, now_ts=float(candle.to_ts))
    stale_ts = float(target_ts) - 10_000.0
    authoritative_engine._last_verification_ts = stale_ts
    authoritative_engine.set_account_state(
        authoritative_engine._mock_profile,
        authoritative_engine._mock_balances,
        verification_ts=None,
    )
    # Omitting a server verification timestamp must not manufacture freshness.
    assert authoritative_engine._last_verification_ts == stale_ts
    assert (
        authoritative_engine.account_evidence_source is AccountEvidenceSource.AUTHORITATIVE_BROKER
    )
    blocked = authoritative_engine.process_candle(candles[25], now_ts=float(candles[25].to_ts))
    assert blocked.new_order is None
    assert blocked.safety_verdict is PracticeSafetyVerdict.BLOCKED_STALE_VERIFICATION
    assert blocked.safety_permitted is False
    assert "Verification age" in str(blocked.safety_message)
    assert "30.0s" in str(blocked.safety_message)
    assert blocked.risk_halt_reason is not None
    assert blocked.safety_message in blocked.risk_halt_reason
    assert blocked.risk_halt_ts == pytest.approx(float(candles[25].to_ts))
    assert authoritative_engine.risk_manager.is_halted is True


def test_legacy_journal_record_without_audit_fields_loads_without_rewrite() -> None:
    record = JournalRecord(
        session_id="legacy",
        record_index=0,
        symbol="EURUSD",
        candle_size_seconds=60,
        candle_from_ts=1_700_000_000,
        candle_to_ts=1_700_000_060,
        candle_close=1.085,
        prediction_ts="2026-11-30T00:00:00+00:00",
        model_name="candidate_h1_rf",
        model_version="1.0.0",
        model_provenance="authentic_trained",
        calibrated_probability=0.5,
        raw_probability=0.5,
        direction="HOLD",
        confidence=0.0,
        uncertainty=0.5,
        abstention_reason="NO_DEMONSTRATED_EDGE",
        trade_status="none_hold",
        trade_block_reason=None,
        paper_order_id=None,
        risk_state="active",
    )
    legacy = record.to_dict()
    audit_fields = (
        "original_rejection_reason",
        "safety_verdict",
        "safety_block_reason",
        "verification_source",
        "verification_age_seconds",
        "risk_halt_reason",
        "risk_halt_ts",
    )
    for field in audit_fields:
        legacy.pop(field)

    loaded = JournalRecord.from_dict(legacy)
    assert all(getattr(loaded, field) is None for field in audit_fields)
    assert loaded.direction == "HOLD"
    assert loaded.outcome_status == "pending"


@pytest.mark.asyncio
async def test_stale_feed_recovery_does_not_clear_operator_kill_switch(tmp_path: Path) -> None:
    """Watchdog recovery is transport-only and never resets a risk/operator latch."""
    from iqoption_research.bot.runtime import ContinuousBotRuntime, RuntimeConfig
    from iqoption_research.models.connection import ConnectionState
    from iqoption_research.observation.heartbeat import FeedHealthStatus

    class _AuthDouble:
        class _State:
            current_state = "connected_read_only"

        state_machine = _State()

    class _ClientDouble:
        def __init__(self) -> None:
            self.state = ConnectionState.READY
            self.is_closed = False
            self.fail_reason = None
            self.reconnect_attempts = 0
            self.reconnect_requests = 0
            self.last_reconnect_result = "none"
            self.last_reconnect_reason: str | None = None
            self.last_message_at = time.monotonic()

        async def request_reconnect(self, reason: Any) -> bool:
            self.reconnect_requests += 1
            self.last_reconnect_result = "success"
            self.last_reconnect_reason = str(getattr(reason, "value", reason))
            return True

        async def close(self) -> None:
            self.is_closed = True

    class _ControllerDouble:
        def __init__(self) -> None:
            self.observation_adapter = type(
                "Adapter",
                (),
                {
                    "evaluate_feed_health": staticmethod(
                        lambda _now: type(
                            "Health",
                            (),
                            {
                                "status": FeedHealthStatus.STALE,
                                "message": "offline stale stream",
                                "seconds_since_last_candle": 200.0,
                            },
                        )()
                    ),
                    "heartbeat_monitor": type(
                        "Heartbeat", (), {"last_arrival_ts": time.time() - 200.0}
                    )(),
                    "max_staleness_seconds": 150.0,
                },
            )()
            self.risk_manager = type("Risk", (), {"trip_circuit_breaker": lambda **_kwargs: None})()
            self._blocked: str | None = None

        @property
        def ingestion_blocked_reason(self) -> str | None:
            return self._blocked

        def block_ingestion(self, reason: str) -> None:
            self._blocked = reason

        def unblock_ingestion(self) -> None:
            self._blocked = None

        def get_status_snapshot(self, **_kwargs: Any) -> Any:
            raise AssertionError("snapshot publication is stubbed")

    client = _ClientDouble()
    runtime = ContinuousBotRuntime(
        config=RuntimeConfig(
            mode=BotMode.OBSERVE_ONLY,
            observation_token=TOKEN,
            dev_mock=True,
            max_runtime_seconds=1800.0,
        ),
        auth_manager=_AuthDouble(),  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        sessions_dir=tmp_path,
    )
    operator_stopped_risk = type(
        "RiskState", (), {"is_halted": True, "halt_reason": "operator emergency stop"}
    )()
    controller = _ControllerDouble()
    controller.risk_manager = operator_stopped_risk  # type: ignore[assignment]
    runtime._controller = controller  # type: ignore[assignment]
    runtime._publish_runtime_snapshot = lambda: None  # type: ignore[method-assign]

    task = asyncio.create_task(runtime._watchdog_loop())
    try:
        await asyncio.sleep(0.01)
    finally:
        runtime._shutdown_event.set()
        await task

    assert client.reconnect_requests == 1
    assert controller.ingestion_blocked_reason is not None
    assert operator_stopped_risk.is_halted is True
    assert operator_stopped_risk.halt_reason == "operator emergency stop"

    # Authorized recovery of the feed only clears the feed latch. The risk manager
    # has no reset call here, proving no accidental risk/kill-switch clearing.
    assert runtime._watchdog is not None
    controller.observation_adapter.heartbeat_monitor.last_arrival_ts = time.time()
    assert runtime._watchdog.reset(authorization_token=TOKEN.token_hash) is True
    controller.unblock_ingestion()
    assert controller.ingestion_blocked_reason is None
    assert operator_stopped_risk.is_halted is True
