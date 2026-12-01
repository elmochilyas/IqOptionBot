"""Deterministic regressions for one-bar PAPER candle-horizon settlement.

These tests use only local, synthetic candles and the existing PAPER engine.
No broker session, order, or account mutation is involved.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from iqoption_research.execution.engine import PaperTradingConfig, PaperTradingEngine
from iqoption_research.models.market import Candle
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.streaming.buffer import BufferStatus


def _candle(to_ts: int, close: float, *, previous_close: float | None = None) -> Candle:
    open_price = previous_close if previous_close is not None else close
    high = max(open_price, close) + 0.00001
    low = min(open_price, close) - 0.00001
    return Candle(
        active_id=1,
        symbol="EURUSD",
        size=60,
        from_ts=to_ts - 60,
        to_ts=to_ts,
        at_ts=to_ts * 1_000_000_000,
        open=open_price,
        high=high,
        low=low,
        close=close,
        volume=0,
        bid=close,
        ask=close,
        is_complete=True,
        provenance="streaming",
    )


def _engine() -> PaperTradingEngine:
    call_emitted = False

    def _signal(_row: object) -> tuple[SignalDirection, float]:
        nonlocal call_emitted
        if call_emitted:
            return SignalDirection.HOLD, 0.5
        call_emitted = True
        return SignalDirection.CALL, 0.62

    engine = PaperTradingEngine(
        PaperTradingConfig(
            default_horizon_bars=1,
            candle_size_seconds=60,
            payout_rate=0.85,
            is_replay=False,
        ),
        signal_generator=_signal,
    )
    engine.feature_buffer.update = lambda _candle, *, now_ts: SimpleNamespace(  # type: ignore[method-assign]  # noqa: ARG005
        success=True,
        status=BufferStatus.READY,
        validation=None,
        feature_row=object(),
        warmup_remaining=0,
        message="deterministic test fixture",
    )
    return engine


@pytest.mark.parametrize(
    ("signal_close", "target_close", "later_close", "intended_pnl"),
    [
        (1.09083, 1.090885, 1.09076, 85.0),
        (1.090755, 1.0906, 1.090815, -100.0),
        (1.09086, 1.090935, 1.090695, 85.0),
    ],
    ids=["record_3", "record_7", "record_18"],
)
def test_one_bar_settlement_uses_exact_target_candle_boundary(
    signal_close: float,
    target_close: float,
    later_close: float,
    intended_pnl: float,
) -> None:
    """A wall-clock offset must not push settlement to the following candle."""
    engine = _engine()
    signal_ts = 1_796_039_460
    processing_now = signal_ts + 0.1366305

    opened = engine.process_candle(_candle(signal_ts, signal_close), now_ts=processing_now)
    assert opened.new_order is not None
    assert opened.new_order.entry_price == signal_close

    target = engine.process_candle(
        _candle(signal_ts + 60, target_close, previous_close=signal_close),
        now_ts=signal_ts + 60.2,
    )

    # Correct behavior: the intended target candle settles the contract.
    assert len(target.settled_orders) == 1
    settled = target.settled_orders[0]
    assert settled.exit_price == target_close
    assert settled.simulated_pnl == intended_pnl

    # The following candle must not be used as a substitute.
    later = engine.process_candle(
        _candle(signal_ts + 120, later_close, previous_close=target_close),
        now_ts=signal_ts + 120.2,
    )
    assert later.settled_orders == ()


def test_contract_timestamps_are_candle_boundaries_not_processing_wall_clock() -> None:
    engine = _engine()
    signal_ts = 1_796_039_460

    step = engine.process_candle(_candle(signal_ts, 1.09083), now_ts=signal_ts + 0.1366305)
    order = step.new_order
    assert order is not None
    assert order.entry_ts == float(signal_ts)
    assert order.expiry_ts == float(signal_ts + 60)
    assert order.metadata["contract_timing_kind"] == "candle_boundary"
    assert order.metadata["entry_price_source"] == "research_simulated_completed_candle_close"


def test_relative_duration_without_expiry_quote_is_not_settled_from_later_candle() -> None:
    engine = _engine()
    signal_ts = 1_796_039_460

    step = engine.process_candle(_candle(signal_ts, 1.09083), now_ts=signal_ts + 0.1366305)
    order = step.new_order
    assert order is not None

    # Simulate a relative-duration contract with no observed price at expiry.
    order.expiry_ts = signal_ts + 60.1366305
    order.metadata["contract_timing_kind"] = "relative_duration"

    target = engine.process_candle(
        _candle(signal_ts + 60, 1.090885, previous_close=1.09083),
        now_ts=signal_ts + 60.2,
    )
    assert target.settled_orders == ()
    assert order.metadata["settlement_status"] == "PENDING"

    later = engine.process_candle(
        _candle(signal_ts + 120, 1.090815, previous_close=1.090885),
        now_ts=signal_ts + 120.2,
    )
    assert later.settled_orders == ()
    assert order.metadata["settlement_status"] == "UNRESOLVED_NO_EXPIRY_QUOTE"
    assert order.metadata["settlement_price"] is None
