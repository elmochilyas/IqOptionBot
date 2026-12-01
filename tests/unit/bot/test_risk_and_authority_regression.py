"""Risk timestamp, exposure, and local-authority wording regressions."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from iqoption_research.execution.engine import PaperTradingConfig, PaperTradingEngine
from iqoption_research.execution.models import OrderSide, PaperOrder, PaperPortfolio
from iqoption_research.execution.risk import OperationalRiskManager, RiskConfig
from iqoption_research.execution.safety import (
    AccountEvidenceSource,
    PracticeAccountSafetyValidator,
)
from iqoption_research.models.account import AccountType, Balance, Profile
from iqoption_research.models.market import Candle
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.streaming.buffer import BufferStatus


def _order(pnl: float) -> PaperOrder:
    return PaperOrder(
        order_id="ord_test",
        signal_id="sig_test",
        symbol="EURUSD",
        side=OrderSide.CALL,
        stake=100.0,
        entry_price=1.09,
        entry_ts=100.0,
        expiry_ts=160.0,
        simulated_pnl=pnl,
    )


def test_daily_loss_halt_records_deterministic_timestamp() -> None:
    risk = OperationalRiskManager(
        replace(
            RiskConfig(),
            max_daily_loss=100.0,
            daily_loss_basis="gross_realized",
            max_consecutive_losses=999,
        )
    )
    portfolio = PaperPortfolio()
    portfolio.record_settled_order(-100.0)

    risk.record_order_settled(_order(-100.0), portfolio, settled_ts=1_796_040_480.125)

    assert risk.halt_ts == 1_796_040_480.125
    assert "gross_realized" in str(risk.halt_reason)


def test_legacy_paper_engine_reserves_open_stake() -> None:
    engine = PaperTradingEngine(
        PaperTradingConfig(is_replay=False),
        signal_generator=lambda _row: (SignalDirection.CALL, 0.62),
    )
    engine.feature_buffer.update = lambda _candle, *, now_ts: SimpleNamespace(  # type: ignore[method-assign]  # noqa: ARG005
        success=True,
        status=BufferStatus.READY,
        validation=None,
        feature_row=object(),
        warmup_remaining=0,
        message="deterministic test fixture",
    )
    candle = Candle(
        active_id=1,
        symbol="EURUSD",
        size=60,
        from_ts=1796039400,
        to_ts=1796039460,
        at_ts=1796039460 * 1_000_000_000,
        open=1.09083,
        high=1.09084,
        low=1.09082,
        close=1.09083,
        volume=0,
        bid=1.09083,
        ask=1.09083,
    )

    step = engine.process_candle(candle, now_ts=1796039460.1)

    assert step.new_order is not None
    assert engine.portfolio.reserved_open_stake == 100.0
    assert engine.portfolio.available_cash == 9900.0


def test_local_simulation_preflight_does_not_claim_verified_broker_practice() -> None:
    profile = Profile.from_raw({
        "user_id": 12345,
        "email": "operator@example.invalid",
        "balance_id": 100,
    })
    balances = [
        Balance(id="100", type=AccountType.PRACTICE, amount=10000.0, currency="USD"),
    ]

    check = PracticeAccountSafetyValidator().evaluate_pre_flight(
        profile,
        balances,
        active_balance_id="100",
        last_verification_ts=1000.0,
        current_ts=1000.0,
        account_evidence_source=AccountEvidenceSource.LOCAL_SIMULATION,
    )

    assert check.is_safe_to_execute is True
    assert "LOCAL PAPER" in check.message
    assert "no broker account verified" in check.message.lower()
