"""Regressions for the independently verified PAPER audit gaps.

Covers:
- explicit, backward-compatible ``expiry_ts`` journal evidence;
- gross-realized loss disclosure telemetry (not a hard exposure cap);
- immutable latch reason/timestamp after subsequent settlements;
- truthful sub-100 ms cooldown rejection messages;
- reserved stake and available cash accounting around settlement;
- frozen thresholds staying bound to a registered manifest identity.

All fixtures are local and synthetic. No broker session, order, or account
mutation is involved, and no historical session file is read.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from iqoption_research.bot.journal import JournalRecord, PredictionJournal
from iqoption_research.bot.monitor import BotStatusMonitor, BotStatusSnapshot
from iqoption_research.execution.engine import PaperTradingConfig, PaperTradingEngine
from iqoption_research.execution.models import OrderSide, PaperOrder, PaperPortfolio
from iqoption_research.execution.risk import (
    CircuitBreakerState,
    OperationalRiskManager,
    OrderProposal,
    RiskConfig,
    RiskRejectionReason,
)
from iqoption_research.inference.frozen_policy import resolve_frozen_policy
from iqoption_research.ml.tracking.artifacts import load_model_bundle
from iqoption_research.models.market import Candle
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.streaming.buffer import BufferStatus

PHASE30_REGISTERED_MANIFEST = "077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450"
UNREGISTERED_RF_BUNDLE = Path("data/phase13/candidate_models/candidate_h1_rf")


def _recorded_journal(tmp_path: Path) -> tuple[PredictionJournal, Path]:
    path = tmp_path / "journal.jsonl"
    journal = PredictionJournal("session_gap_test", journal_path=path)
    journal.record_inference(
        symbol="EURUSD",
        candle_size_seconds=60,
        candle_from_ts=1796039400,
        candle_to_ts=1796039460,
        candle_close=1.09083,
        model_name="logistic_regression",
        model_version="1.0.0",
        model_provenance="authentic_trained",
        calibrated_probability=0.5620357588674425,
        raw_probability=0.4950898513827896,
        direction="UP",
        confidence=0.0620357588674425,
        uncertainty=0.875928482265115,
        abstention_reason=None,
        trade_status="eligible_opened",
        trade_block_reason=None,
        paper_order_id="ord_364db28faf5a",
        risk_state="active",
    )
    journal.update_order_execution(
        "ord_364db28faf5a",
        order_state="simulated_settled",
        entry_price=1.09083,
        exit_price=1.090885,
        settlement_pnl=85.0,
        expiry_ts=1796039520.0,
        target_candle_to_ts=1796039520,
        simulated_entry_ts=1796039460.0,
        settlement_candle_to_ts=1796039520,
        settlement_observation_ts=1796039520.0,
        settlement_status="SETTLED",
        settlement_outcome="WIN",
        settlement_price_source="research_simulated_completed_candle_close",
        payout_assumption="payout_rate=0.8500; local research simulation",
    )
    return journal, path


def test_journal_persists_explicit_expiry_timestamp(tmp_path: Path) -> None:
    journal, path = _recorded_journal(tmp_path)

    record = journal.records[0]
    assert record.expiry_ts == 1796039520.0
    assert record.target_candle_to_ts == 1796039520
    assert record.entry_price == 1.09083
    assert record.exit_price == 1.090885
    assert record.settlement_pnl == 85.0

    reloaded = PredictionJournal.load_from_jsonl(path)
    assert len(reloaded) == 1
    assert reloaded[0].expiry_ts == 1796039520.0
    assert reloaded[0].exit_price == 1.090885


def test_legacy_journal_without_expiry_field_loads_as_none(tmp_path: Path) -> None:
    journal, _ = _recorded_journal(tmp_path)
    legacy_payload = journal.records[0].to_dict()
    legacy_payload.pop("expiry_ts")

    restored = JournalRecord.from_dict(legacy_payload)

    assert restored.expiry_ts is None
    assert restored.target_candle_to_ts == 1796039520
    assert restored.settlement_pnl == 85.0


def _order(pnl: float) -> PaperOrder:
    return PaperOrder(
        order_id="ord_gap_test",
        signal_id="sig_gap_test",
        symbol="EURUSD",
        side=OrderSide.CALL,
        stake=100.0,
        entry_price=1.09,
        entry_ts=100.0,
        expiry_ts=160.0,
        simulated_pnl=pnl,
    )


def test_gross_realized_disclosure_is_not_a_hard_exposure_cap() -> None:
    risk = OperationalRiskManager(
        replace(
            RiskConfig(),
            max_daily_loss=500.0,
            max_simultaneous_exposure=500.0,
            daily_loss_basis="gross_realized",
            max_consecutive_losses=999,
            loss_cooldown_seconds=0.0,
        )
    )
    portfolio = PaperPortfolio()
    for index in range(3):
        portfolio.record_settled_order(-100.0)
        risk.record_order_settled(_order(-100.0), portfolio, settled_ts=1_000.0 + index)

    assert risk.gross_realized_loss == 300.0
    assert risk.remaining_daily_loss_budget == 200.0
    # Outstanding worst-case losses are disclosed separately and are not
    # subtracted from the realized-loss budget.
    assert risk.remaining_daily_loss_budget == pytest.approx(200.0)

    snapshot = BotStatusMonitor(started_at_ts=0.0).build_snapshot(
        state="running",
        mode="observe_only",
        symbol="EURUSD",
        connection_status="connected",
        model_name="logistic_regression",
        circuit_breaker_state=risk.circuit_state.value,
        gross_realized_loss=risk.gross_realized_loss,
        remaining_daily_loss_budget=risk.remaining_daily_loss_budget,
        potential_total_gross_loss=risk.gross_realized_loss + 400.0,
        reserved_open_stake=400.0,
    )
    payload = snapshot.to_dict()
    assert payload["gross_realized_loss"] == 300.0
    assert payload["remaining_daily_loss_budget"] == 200.0
    assert payload["potential_total_gross_loss"] == 700.0
    assert payload["reserved_open_stake"] == 400.0

    restored = BotStatusSnapshot.from_dict(payload)
    assert restored.gross_realized_loss == 300.0
    assert restored.potential_total_gross_loss == 700.0


def test_latched_halt_reason_and_timestamp_survive_later_settlements() -> None:
    risk = OperationalRiskManager(
        replace(
            RiskConfig(),
            max_daily_loss=100.0,
            daily_loss_basis="gross_realized",
            max_consecutive_losses=999,
            loss_cooldown_seconds=0.0,
        )
    )
    portfolio = PaperPortfolio()
    portfolio.record_settled_order(-100.0)
    risk.record_order_settled(_order(-100.0), portfolio, settled_ts=1_000.0)

    first_reason = risk.halt_reason
    first_ts = risk.halt_ts
    assert risk.circuit_state == CircuitBreakerState.HALTED_DAILY_LOSS
    assert "$100.00" in first_reason
    assert first_ts == 1_000.0

    portfolio.record_settled_order(-100.0)
    risk.record_order_settled(_order(-100.0), portfolio, settled_ts=1_600.0)

    assert risk.halt_reason == first_reason
    assert risk.halt_ts == first_ts
    assert risk.gross_realized_loss == 200.0


def test_cooldown_rejection_never_reports_zero_seconds_remaining() -> None:
    risk = OperationalRiskManager(
        replace(
            RiskConfig(),
            max_daily_loss=100_000.0,
            max_consecutive_losses=999,
            loss_cooldown_seconds=60.0,
        )
    )
    portfolio = PaperPortfolio()
    portfolio.record_settled_order(-100.0)
    risk.record_order_settled(_order(-100.0), portfolio, settled_ts=1_000.0)

    proposal = OrderProposal(
        symbol="EURUSD",
        side=OrderSide.CALL,
        proposed_stake=100.0,
        confidence_probability=0.62,
        payout_rate=0.85,
    )
    # Cooldown expires at settled_ts + 60. Evaluate 40 ms before it does, the
    # historical shape that previously printed "0.0s remaining".
    decision = risk.evaluate_proposal(proposal, portfolio, current_ts=1_059.96)

    assert decision.permitted is False
    assert decision.reason == RiskRejectionReason.COOLDOWN_ACTIVE
    assert "0.0s remaining" not in decision.message
    assert "0.04s remaining" in decision.message


def _candle(to_ts: int, close: float, *, previous_close: float | None = None) -> Candle:
    open_price = previous_close if previous_close is not None else close
    return Candle(
        active_id=1,
        symbol="EURUSD",
        size=60,
        from_ts=to_ts - 60,
        to_ts=to_ts,
        at_ts=to_ts * 1_000_000_000,
        open=open_price,
        high=max(open_price, close) + 0.00001,
        low=min(open_price, close) - 0.00001,
        close=close,
        volume=0,
        bid=close,
        ask=close,
        is_complete=True,
        provenance="streaming",
    )


def test_settlement_releases_reserved_stake_and_restores_available_cash() -> None:
    emitted = False

    def _signal(_row: object) -> tuple[SignalDirection, float]:
        nonlocal emitted
        if emitted:
            return SignalDirection.HOLD, 0.5
        emitted = True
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

    def _fake_update(candle: object, *, now_ts: float) -> SimpleNamespace:
        del candle, now_ts
        return SimpleNamespace(
            success=True,
            status=BufferStatus.READY,
            validation=None,
            feature_row=object(),
            warmup_remaining=0,
            message="deterministic test fixture",
        )

    engine.feature_buffer.update = _fake_update  # type: ignore[method-assign]
    signal_ts = 1_796_039_460

    opened = engine.process_candle(_candle(signal_ts, 1.09083), now_ts=signal_ts + 0.1)
    assert opened.new_order is not None
    assert engine.portfolio.reserved_open_stake == 100.0
    assert engine.portfolio.available_cash == 9_900.0

    settled = engine.process_candle(
        _candle(signal_ts + 60, 1.090885, previous_close=1.09083),
        now_ts=signal_ts + 60.2,
    )
    assert len(settled.settled_orders) == 1
    assert engine.portfolio.reserved_open_stake == 0.0
    assert engine.portfolio.current_balance == 10_085.0
    assert engine.portfolio.available_cash == 10_085.0


def test_unregistered_bundle_does_not_inherit_phase30_thresholds() -> None:
    bundle = load_model_bundle(UNREGISTERED_RF_BUNDLE, verify=True)
    assert bundle.manifest_sha256 != PHASE30_REGISTERED_MANIFEST
    assert resolve_frozen_policy(bundle) is None

    conflicting = SimpleNamespace(
        manifest_sha256=PHASE30_REGISTERED_MANIFEST,
        metadata={"metadata": {"contract_hash": "00" * 32}},
    )
    with pytest.raises(ValueError, match="FROZEN_THRESHOLD_CONFLICT"):
        resolve_frozen_policy(conflicting)
