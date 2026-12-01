"""Automated AI paper-trading engine and event-driven orchestration (Phase 5).

Connects the streaming feature buffer, calibrated AI decision engine, operational risk manager,
and execution state machine into an autonomous, event-driven paper execution engine.

Strict guarantees:
1. 100% offline-ready: operates flawlessly on simulated/replay feeds with zero broker connection.
2. Uses Phase 3 BinaryPayoffModel for economic realism without divergent formulas.
3. Strict Practice safety: pre-flight checks enforce verified PRACTICE status on every cycle.
4. Fail-closed risk management: latches halts on drawdown, daily loss, consecutive loss streaks,
   or feed gaps.
5. All live broker protocol commands remain disabled.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from iqoption_research.execution.models import (
    OrderSide,
    PaperOrder,
    PaperPortfolio,
    ProductType,
)
from iqoption_research.execution.risk import (
    CircuitBreakerState,
    OperationalRiskManager,
    OrderProposal,
    RiskConfig,
    RiskDecision,
)
from iqoption_research.execution.safety import (
    AccountEvidenceSource,
    PracticeAccountSafetyValidator,
    PracticeSafetyCheck,
    PracticeSafetyVerdict,
)
from iqoption_research.execution.state_machine import ExecutionJournal, ExecutionStateMachine
from iqoption_research.inference.frozen_policy import resolve_frozen_policy
from iqoption_research.ml.decision.engine import AIDecisionEngine, DecisionEngineConfig, StakeMode
from iqoption_research.ml.tracking.artifacts import ModelBundle
from iqoption_research.models.account import AccountType, Balance, Profile
from iqoption_research.models.market import Candle
from iqoption_research.research.backtest.models import Signal, SignalDirection
from iqoption_research.research.backtest.payoffs import BinaryPayoffModel
from iqoption_research.research.features.pipeline import FeatureRow
from iqoption_research.streaming.buffer import (
    BufferStatus,
    BufferUpdateResult,
    RollingFeatureBuffer,
)

logger = logging.getLogger(__name__)

# Simulated contract semantics are explicit. Candle-horizon contracts settle at
# the exact target candle boundary; relative-duration contracts require quote
# evidence observed at the fractional expiry and never borrow a later close.
CONTRACT_TIMING_CANDLE_BOUNDARY = "candle_boundary"
CONTRACT_TIMING_RELATIVE_DURATION = "relative_duration"
ENTRY_PRICE_SOURCE_RESEARCH_CANDLE_CLOSE = "research_simulated_completed_candle_close"
SETTLEMENT_PRICE_SOURCE_RESEARCH_CANDLE_CLOSE = "research_simulated_completed_candle_close"
SETTLEMENT_PRICE_SOURCE_EXPIRY_QUOTE = "observed_quote_at_expiry"
SETTLEMENT_STATUS_SETTLED = "SETTLED"
SETTLEMENT_STATUS_UNRESOLVED_TARGET = "UNRESOLVED_NO_TARGET_CANDLE"
SETTLEMENT_STATUS_UNRESOLVED_QUOTE = "UNRESOLVED_NO_EXPIRY_QUOTE"


@dataclass(frozen=True, slots=True)
class PaperTradingConfig:
    """Configuration for the automated paper-trading engine."""

    symbol: str = "EURUSD"
    payout_rate: float = 0.85
    default_horizon_bars: int = 1
    candle_size_seconds: int = 60
    initial_balance: float = 10000.0
    buffer_capacity: int = 128
    is_replay: bool = False
    contract_timing_kind: str = CONTRACT_TIMING_CANDLE_BOUNDARY
    # Historical recovery evidence is usable for settlement only when the
    # caller explicitly permits it under verified provenance policy. It never
    # creates retrospective predictions or orders.
    allow_historical_settlement_evidence: bool = False
    # The built-in paper account fixture is local simulation. Refreshing only
    # that fixture's verification time prevents artificial 30s staleness halts;
    # AUTHORITATIVE_BROKER evidence is never refreshed by this path.
    refresh_local_simulation_verification: bool = True
    risk_config: RiskConfig = field(default_factory=RiskConfig)
    decision_config: DecisionEngineConfig = field(
        default_factory=lambda: DecisionEngineConfig(
            mode=StakeMode.FIXED_AMOUNT,
            fixed_amount=100.0,
            payout_rate=0.85,
        )
    )

    def __post_init__(self) -> None:
        if self.contract_timing_kind not in {
            CONTRACT_TIMING_CANDLE_BOUNDARY,
            CONTRACT_TIMING_RELATIVE_DURATION,
        }:
            raise ValueError(f"Unsupported contract timing kind: {self.contract_timing_kind!r}")
        if self.default_horizon_bars <= 0 or self.candle_size_seconds <= 0:
            raise ValueError("default_horizon_bars and candle_size_seconds must be positive")


@dataclass(frozen=True, slots=True)
class EngineStepResult:
    """Detailed telemetry record emitted on each processed candle event."""

    step_index: int
    candle_from_ts: int
    candle_to_ts: int
    candle_close: float
    buffer_status: BufferStatus
    feature_row_produced: bool
    signal: Signal | None
    risk_decision: RiskDecision | None
    new_order: PaperOrder | None
    settled_orders: tuple[PaperOrder, ...]
    portfolio_balance: float
    portfolio_equity: float
    consecutive_losses: int
    circuit_state: CircuitBreakerState
    risk_denials_total: int = 0
    candle_provenance: str = "unknown"
    account_evidence_source: AccountEvidenceSource = AccountEvidenceSource.AUTHORITATIVE_BROKER
    safety_verdict: PracticeSafetyVerdict | None = None
    safety_permitted: bool | None = None
    safety_message: str | None = None
    safety_verification_age_seconds: float | None = None
    risk_halt_reason: str | None = None
    risk_halt_ts: float | None = None
    outstanding_open_exposure: float = 0.0
    reserved_open_stake: float = 0.0


class PaperTradingEngine:
    """Automated event-driven AI Paper Trading Engine."""

    def __init__(
        self,
        config: PaperTradingConfig | None = None,
        *,
        model_bundle: ModelBundle | None = None,
        decision_engine: AIDecisionEngine | None = None,
        risk_manager: OperationalRiskManager | None = None,
        journal: ExecutionJournal | None = None,
        signal_generator: Callable[[FeatureRow], tuple[SignalDirection, float]] | None = None,
    ) -> None:
        self.config = config or PaperTradingConfig()
        self.model_bundle = model_bundle
        self.signal_generator = signal_generator

        # Initialize core subsystems
        self.feature_buffer = RollingFeatureBuffer(
            capacity=self.config.buffer_capacity,
            include_volume=True,
            is_replay=self.config.is_replay,
        )
        self.risk_manager = risk_manager or OperationalRiskManager(self.config.risk_config)
        self.decision_engine = decision_engine or AIDecisionEngine(
            stake_config=self.config.decision_config
        )
        self.safety_validator = PracticeAccountSafetyValidator()
        self.state_machine = ExecutionStateMachine(journal or ExecutionJournal())
        self.portfolio = PaperPortfolio(
            initial_balance=self.config.initial_balance,
            current_balance=self.config.initial_balance,
            peak_balance=self.config.initial_balance,
        )
        self.payoff_model = BinaryPayoffModel(payout_rate=self.config.payout_rate)

        # Simulation / account state
        self._step_counter = 0
        self._history: deque[EngineStepResult] = deque(maxlen=10_000)
        self._open_positions: list[PaperOrder] = []
        self.last_risk_denial: RiskDecision | None = None
        self.risk_denials_count = 0
        self.halt_events: list[dict[str, object]] = []
        self._last_recorded_halt_state: CircuitBreakerState | None = None

        # Verified practice account state simulation
        self._active_balance_id: str = "balance_practice_99"
        self._mock_profile: Profile = Profile(
            user_id=101,
            email="research@example.com",
            first_name="Research",
            last_name="User",
            created_at=datetime.now(UTC),
            is_verified=True,
            country="US",
            currency="USD",
            raw={"balance_id": "balance_practice_99"},
        )
        self._mock_balances: list[Balance] = [
            Balance(
                id="balance_practice_99",
                type=AccountType.PRACTICE,
                amount=self.config.initial_balance,
                currency="USD",
                is_active=True,
            )
        ]
        self._last_verification_ts: float = datetime.now(UTC).timestamp()
        self._account_evidence_source = AccountEvidenceSource.LOCAL_SIMULATION
        self._using_local_simulation_account_state = True
        self._last_safety_verdict: PracticeSafetyVerdict | None = None
        self._last_safety_permitted: bool | None = None
        self._last_safety_message: str | None = None
        self._last_safety_verification_age_seconds: float | None = None

    @property
    def account_evidence_source(self) -> AccountEvidenceSource:
        """Provenance of the account evidence currently used by pre-flight checks."""
        return self._account_evidence_source

    @property
    def last_safety_verdict(self) -> PracticeSafetyVerdict | None:
        return self._last_safety_verdict

    @property
    def last_safety_permitted(self) -> bool | None:
        return self._last_safety_permitted

    @property
    def last_safety_message(self) -> str | None:
        return self._last_safety_message

    @property
    def last_safety_verification_age_seconds(self) -> float | None:
        return self._last_safety_verification_age_seconds

    @property
    def portfolio_balance(self) -> float:
        return self.portfolio.current_balance

    @property
    def open_orders(self) -> list[PaperOrder]:
        return [o for o in self._open_positions if o.is_open]

    @property
    def history(self) -> list[EngineStepResult]:
        return list(self._history)

    def set_account_state(
        self,
        profile: Profile | None,
        balances: list[Balance] | None,
        verification_ts: float | None = None,
    ) -> None:
        """Install authoritative broker account evidence for safety checking.

        This method never refreshes or invents verification freshness. Callers
        must supply the server-observed timestamp; omitting it leaves the prior
        timestamp untouched so the validator fails closed on age.
        """
        self._mock_profile = profile if profile is not None else self._mock_profile
        self._mock_balances = balances if balances is not None else self._mock_balances
        if verification_ts is not None:
            self._last_verification_ts = float(verification_ts)
        self._account_evidence_source = AccountEvidenceSource.AUTHORITATIVE_BROKER
        self._using_local_simulation_account_state = False

    def warm_up(self, candles: list[Candle]) -> int:
        """Pre-warm rolling feature buffer with authentic candles without executing trades."""
        return self.feature_buffer.warm_up(candles)

    def _settlement_evidence_is_permitted(self, candle: Candle) -> bool:
        """Whether a completed candle may be used as settlement price evidence."""
        if not candle.is_complete:
            return False
        if candle.provenance == "streaming":
            return True
        if candle.provenance == "historical":
            if self.config.is_replay:
                return True
            verified_backfill = bool(candle.raw.get("verified_historical_backfill", False))
            return (
                self.config.allow_historical_settlement_evidence
                and verified_backfill
                and candle.identity_provenance
                in {"explicit_broker_metadata", "verified_correlated_request"}
            )
        if candle.provenance == "synthetic":
            # Explicit local replay fixtures are permitted research evidence.
            # Synthetic candles never authorize settlement in live PAPER or any
            # path that claims broker-observed prices.
            return self.config.is_replay
        return False

    @staticmethod
    def _expiry_quote(order: PaperOrder, candle: Candle) -> tuple[float, float] | None:
        """Return verified quote evidence observed exactly at a relative expiry."""
        expiry_ts = order.expiry_ts
        if expiry_ts is None or candle.to_ts < expiry_ts:
            return None
        raw_quote = candle.raw.get("expiry_quote")
        if not isinstance(raw_quote, dict):
            return None
        price = raw_quote.get("price")
        observed_at_ts = raw_quote.get("observed_at_ts")
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            return None
        if isinstance(observed_at_ts, bool) or not isinstance(observed_at_ts, (int, float)):
            return None
        if abs(float(observed_at_ts) - float(expiry_ts)) > 1e-9:
            return None
        if not math.isfinite(float(price)) or float(price) <= 0.0:
            return None
        return float(price), float(observed_at_ts)

    @staticmethod
    def _mark_unresolved_settlement(
        order: PaperOrder,
        *,
        status: str,
        observed_ts: float,
        candle: Candle,
        detail: str,
    ) -> None:
        """Record an explicit unresolved settlement without inventing a price or P&L."""
        metadata = order.metadata
        metadata["settlement_status"] = status
        metadata["settlement_candle_to_ts"] = int(candle.to_ts)
        metadata["settlement_observation_ts"] = float(observed_ts)
        metadata["settlement_price"] = None
        metadata["settlement_price_source"] = "none"
        metadata["settlement_outcome"] = "UNRESOLVED"
        metadata["timing_deviation_seconds"] = float(observed_ts) - float(
            order.expiry_ts or observed_ts
        )
        metadata["unresolved_settlement_detail"] = detail
        logger.warning(
            "PAPER order %s has unresolved settlement (%s): %s",
            order.order_id,
            status,
            detail,
        )

    def _settle_order(
        self,
        order: PaperOrder,
        *,
        exit_price: float,
        observation_ts: float,
        price_source: str,
    ) -> None:
        """Settle one simulated order and persist its evidence in order metadata."""
        entry_price = order.entry_price
        if entry_price is None:
            raise RuntimeError(f"PAPER order {order.order_id} has no entry price evidence")
        is_call = order.side == OrderSide.CALL
        is_win = (exit_price > entry_price) if is_call else (exit_price < entry_price)
        is_tie = exit_price == entry_price
        pnl = order.stake * order.payout_rate if is_win else (0.0 if is_tie else -order.stake)
        outcome = "WIN" if is_win else ("TIE" if is_tie else "LOSS")

        metadata = order.metadata
        metadata.update({
            "settlement_status": SETTLEMENT_STATUS_SETTLED,
            "settlement_candle_to_ts": int(observation_ts),
            "settlement_observation_ts": float(observation_ts),
            "settlement_price": float(exit_price),
            "settlement_price_source": price_source,
            "payout_assumption": (
                f"payout_rate={order.payout_rate:.4f}; local research simulation; "
                "not a broker-verified quote or payout"
            ),
            "settlement_outcome": outcome,
            "timing_deviation_seconds": float(
                observation_ts - float(order.expiry_ts or observation_ts)
            ),
        })

        reason = f"Settled: {outcome}"
        self.state_machine.settle_simulated(
            order,
            exit_price=exit_price,
            settled_ts=observation_ts,
            simulated_pnl=pnl,
            reason=reason,
        )
        self.portfolio.record_settled_order(pnl)
        self.risk_manager.record_order_settled(order, self.portfolio, settled_ts=observation_ts)
        self.portfolio.reserved_open_stake = max(
            0.0, self.portfolio.reserved_open_stake - order.stake
        )

    def process_candle(
        self,
        candle: Candle,
        *,
        now_ts: float | None = None,
        allow_decisions: bool = True,
    ) -> EngineStepResult:
        """Ingest streaming candle, advance buffer, and optionally evaluate decisions.

        ``allow_decisions=False`` keeps causal buffer warming, settlement, and
        telemetry alive while suppressing inference, PAPER proposals, and new
        journal predictions. It is used by recovery gates; it never fabricates
        a candle or enables genuine broker execution.
        """
        self._step_counter += 1
        current_now = now_ts if now_ts is not None else float(candle.to_ts)

        # 1. First, evaluate settlement for existing open positions that reached expiry.
        # Decision wall-clock time never defines a candle-horizon contract boundary.
        settled_now: list[PaperOrder] = []
        remaining_positions: list[PaperOrder] = []

        for order in self._open_positions:
            if not order.is_open or order.expiry_ts is None:
                remaining_positions.append(order)
                continue

            metadata = order.metadata
            timing_kind = str(
                metadata.get("contract_timing_kind", self.config.contract_timing_kind)
            )
            target_ts = metadata.get("target_candle_to_ts")
            target_ts = int(target_ts) if target_ts is not None else None

            if timing_kind == CONTRACT_TIMING_CANDLE_BOUNDARY:
                effective_target = target_ts if target_ts is not None else int(order.expiry_ts)
                if candle.to_ts < effective_target:
                    remaining_positions.append(order)
                    continue
                if candle.to_ts > effective_target:
                    self._mark_unresolved_settlement(
                        order,
                        status=SETTLEMENT_STATUS_UNRESOLVED_TARGET,
                        observed_ts=float(candle.to_ts),
                        candle=candle,
                        detail=(
                            f"Required exact target candle boundary {effective_target}; "
                            f"observed candle boundary {candle.to_ts}. Later candles are "
                            "never substituted."
                        ),
                    )
                    self.state_machine.expire_order(
                        order,
                        timestamp=float(candle.to_ts),
                        reason=f"{SETTLEMENT_STATUS_UNRESOLVED_TARGET}: no exact target candle",
                    )
                    self.portfolio.reserved_open_stake = max(
                        0.0, self.portfolio.reserved_open_stake - order.stake
                    )
                    continue
                if not self._settlement_evidence_is_permitted(candle):
                    self._mark_unresolved_settlement(
                        order,
                        status=SETTLEMENT_STATUS_UNRESOLVED_TARGET,
                        observed_ts=float(candle.to_ts),
                        candle=candle,
                        detail=(
                            "Target candle lacks permitted provenance for settlement "
                            f"(provenance={candle.provenance!r})."
                        ),
                    )
                    self.state_machine.expire_order(
                        order,
                        timestamp=float(candle.to_ts),
                        reason=f"{SETTLEMENT_STATUS_UNRESOLVED_TARGET}: unverified evidence",
                    )
                    self.portfolio.reserved_open_stake = max(
                        0.0, self.portfolio.reserved_open_stake - order.stake
                    )
                    continue
                self._settle_order(
                    order,
                    exit_price=float(candle.close),
                    observation_ts=float(candle.to_ts),
                    price_source=SETTLEMENT_PRICE_SOURCE_RESEARCH_CANDLE_CLOSE,
                )
                settled_now.append(order)
                continue

            if timing_kind == CONTRACT_TIMING_RELATIVE_DURATION:
                if candle.to_ts < order.expiry_ts:
                    remaining_positions.append(order)
                    continue
                quote = self._expiry_quote(order, candle)
                if quote is None:
                    self._mark_unresolved_settlement(
                        order,
                        status=SETTLEMENT_STATUS_UNRESOLVED_QUOTE,
                        observed_ts=float(candle.to_ts),
                        candle=candle,
                        detail=(
                            f"Relative-duration expiry {order.expiry_ts} has no observed quote "
                            "at expiry; a later candle close is not acceptable evidence."
                        ),
                    )
                    self.state_machine.expire_order(
                        order,
                        timestamp=float(candle.to_ts),
                        reason=f"{SETTLEMENT_STATUS_UNRESOLVED_QUOTE}: no quote at expiry",
                    )
                    self.portfolio.reserved_open_stake = max(
                        0.0, self.portfolio.reserved_open_stake - order.stake
                    )
                    continue
                exit_price, observed_ts = quote
                self._settle_order(
                    order,
                    exit_price=exit_price,
                    observation_ts=observed_ts,
                    price_source=SETTLEMENT_PRICE_SOURCE_EXPIRY_QUOTE,
                )
                settled_now.append(order)
                continue

            # Unknown contract semantics fail closed instead of guessing an expiry.
            self._mark_unresolved_settlement(
                order,
                status=SETTLEMENT_STATUS_UNRESOLVED_TARGET,
                observed_ts=float(candle.to_ts),
                candle=candle,
                detail=f"Unsupported contract timing kind: {timing_kind!r}",
            )
            self.state_machine.expire_order(
                order,
                timestamp=float(candle.to_ts),
                reason="UNSUPPORTED_CONTRACT_TIMING",
            )
            self.portfolio.reserved_open_stake = max(
                0.0, self.portfolio.reserved_open_stake - order.stake
            )

        self._open_positions = remaining_positions

        # 2. Update feature buffer with incoming completed candle
        buffer_res: BufferUpdateResult = self.feature_buffer.update(candle, now_ts=current_now)

        signal: Signal | None = None
        risk_decision: RiskDecision | None = None
        new_order: PaperOrder | None = None
        safety_check: PracticeSafetyCheck | None = None

        # 3. If feature row was produced and buffer is READY, generate AI prediction & decision.
        # A recovery gate may keep the causal buffer warming without permitting
        # any new prediction, PAPER proposal, or order.
        if allow_decisions and buffer_res.feature_row and buffer_res.status == BufferStatus.READY:
            feature_row = buffer_res.feature_row

            # Determine signal direction and win probability
            direction, prob = self._infer_direction_and_probability(feature_row)

            if direction != SignalDirection.HOLD:
                # Build Signal
                signal_id = f"sig_{candle.symbol}_{candle.to_ts}_{direction.value}"
                proposed_stake = self.decision_engine.stake_config.fixed_amount
                signal = Signal(
                    direction=direction,
                    stake=proposed_stake,
                    horizon_bars=self.config.default_horizon_bars,
                    metadata={
                        "signal_id": signal_id,
                        "timestamp": candle.to_ts,
                        "symbol": candle.symbol,
                        "predicted_probability": prob,
                        "step": self._step_counter,
                        "close": candle.close,
                    },
                )

                # Formulate OrderProposal
                side = OrderSide.CALL if direction == SignalDirection.CALL else OrderSide.PUT
                proposal = OrderProposal(
                    symbol=candle.symbol,
                    side=side,
                    proposed_stake=proposed_stake,
                    confidence_probability=prob,
                    payout_rate=self.config.payout_rate,
                    product_type=ProductType.BINARY,
                    candle_to_ts=float(candle.to_ts),
                    signal_id=signal_id,
                )

                # Only the explicit LOCAL_SIMULATION PAPER path may refresh its
                # in-process verification timestamp. AUTHORITATIVE_BROKER evidence
                # is never refreshed, replaced, guessed, or fabricated here.
                if (
                    self.config.refresh_local_simulation_verification
                    and self._using_local_simulation_account_state
                    and self._account_evidence_source is AccountEvidenceSource.LOCAL_SIMULATION
                ):
                    self._last_verification_ts = current_now

                # Pre-flight PRACTICE account safety check
                safety_check = self.safety_validator.evaluate_pre_flight(
                    self._mock_profile,
                    self._mock_balances,
                    active_balance_id=self._active_balance_id,
                    # Replay virtual time never fabricates authoritative
                    # freshness. Only the explicit LOCAL_SIMULATION refresh above
                    # may advance the verification timestamp used here.
                    last_verification_ts=self._last_verification_ts,
                    current_ts=current_now,
                    account_evidence_source=self._account_evidence_source,
                )
                self._last_safety_verdict = safety_check.verdict
                self._last_safety_permitted = safety_check.is_safe_to_execute
                self._last_safety_message = safety_check.message
                self._last_safety_verification_age_seconds = safety_check.verification_age_seconds

                if safety_check.is_safe_to_execute:
                    # Risk Controller evaluation
                    risk_decision = self.risk_manager.evaluate_proposal(
                        proposal,
                        self.portfolio,
                        current_ts=current_now,
                        current_open_exposure=max(
                            self.state_machine.total_open_exposure,
                            self.portfolio.reserved_open_stake,
                        ),
                        current_open_positions=len(self._open_positions),
                        is_replay=self.config.is_replay,
                    )

                    if risk_decision.permitted:
                        # Risk approval is required before any order record is created, so a
                        # latched breaker cannot generate endless phantom journal entries.
                        decision_ts = float(current_now)
                        simulated_entry_ts = float(candle.to_ts)
                        target_candle_to_ts = simulated_entry_ts + (
                            self.config.default_horizon_bars * self.config.candle_size_seconds
                        )
                        if self.config.contract_timing_kind == CONTRACT_TIMING_CANDLE_BOUNDARY:
                            expiry_ts = float(target_candle_to_ts)
                        else:
                            expiry_ts = decision_ts + (
                                self.config.default_horizon_bars * self.config.candle_size_seconds
                            )
                        order_metadata: dict[str, Any] = {
                            "decision_ts": decision_ts,
                            "simulated_entry_ts": simulated_entry_ts,
                            "entry_price_source": ENTRY_PRICE_SOURCE_RESEARCH_CANDLE_CLOSE,
                            "contract_timing_kind": self.config.contract_timing_kind,
                            "target_candle_to_ts": int(target_candle_to_ts),
                            "expiry_ts": float(expiry_ts),
                            "payout_assumption": (
                                f"payout_rate={self.config.payout_rate:.4f}; local research "
                                "simulation; not a broker-verified quote or payout"
                            ),
                            "entry_price_label": "research_simulated_completed_candle_close",
                            "broker_quote_claimed": False,
                            "settlement_status": "PENDING",
                        }
                        order = self.state_machine.create_order(
                            signal_id=signal_id,
                            symbol=candle.symbol,
                            side=side,
                            stake=risk_decision.approved_stake,
                            payout_rate=self.config.payout_rate,
                            expiry_horizon_bars=self.config.default_horizon_bars,
                            created_ts=decision_ts,
                            metadata=order_metadata,
                        )
                        self.state_machine.validate_order(
                            order, risk_decision, validated_ts=decision_ts
                        )
                        self.state_machine.submit_pending(order, timestamp=decision_ts)
                        self.state_machine.open_simulated(
                            order,
                            entry_price=float(candle.close),
                            entry_ts=simulated_entry_ts,
                            expiry_ts=expiry_ts,
                        )
                        self.risk_manager.record_order_opened(order, opened_ts=decision_ts)
                        self.portfolio.reserved_open_stake = (
                            self.portfolio.reserved_open_stake + order.stake
                        )
                        self._open_positions.append(order)
                        new_order = order
                    else:
                        self._record_risk_denial(risk_decision, current_now)
                else:
                    # Halt on unsafe account mode (e.g. REAL account detected)
                    self.risk_manager.trip_circuit_breaker(
                        state=CircuitBreakerState.HALTED_KILL_SWITCH,
                        reason=(
                            f"Account safety block: {safety_check.verdict.value} - "
                            f"{safety_check.message}"
                        ),
                        now_ts=current_now,
                    )

        # Telemetry record
        step_rec = EngineStepResult(
            step_index=self._step_counter,
            candle_from_ts=candle.from_ts,
            candle_to_ts=candle.to_ts,
            candle_close=candle.close,
            buffer_status=buffer_res.status,
            feature_row_produced=buffer_res.feature_row is not None,
            signal=signal,
            risk_decision=risk_decision,
            new_order=new_order,
            settled_orders=tuple(settled_now),
            portfolio_balance=self.portfolio.current_balance,
            portfolio_equity=self.portfolio.current_balance,
            consecutive_losses=self.portfolio.consecutive_losses,
            circuit_state=self.risk_manager.circuit_state,
            risk_denials_total=self.risk_denials_count,
            candle_provenance=candle.provenance,
            account_evidence_source=self._account_evidence_source,
            safety_verdict=safety_check.verdict if safety_check is not None else None,
            safety_permitted=(
                safety_check.is_safe_to_execute if safety_check is not None else None
            ),
            safety_message=safety_check.message if safety_check is not None else None,
            safety_verification_age_seconds=(
                safety_check.verification_age_seconds if safety_check is not None else None
            ),
            risk_halt_reason=self.risk_manager.halt_reason,
            risk_halt_ts=self.risk_manager.halt_ts,
            outstanding_open_exposure=max(
                self.state_machine.total_open_exposure,
                self.portfolio.reserved_open_stake,
            ),
            reserved_open_stake=self.portfolio.reserved_open_stake,
        )
        self._history.append(step_rec)
        return step_rec

    def _record_risk_denial(self, decision: RiskDecision, now_ts: float) -> None:
        """Track a rejected proposal without creating a simulated order record."""
        self.risk_denials_count += 1
        self.last_risk_denial = decision
        if decision.circuit_state != self._last_recorded_halt_state and self.risk_manager.is_halted:
            self._last_recorded_halt_state = decision.circuit_state
            self.halt_events.append({
                "ts": now_ts,
                "state": decision.circuit_state.value,
                "reason": decision.reason.value if decision.reason else "unspecified",
                "message": decision.message,
            })
            if len(self.halt_events) > 100:
                self.halt_events.pop(0)
            logger.warning("Paper trading halted: %s", decision.message)

    def _infer_direction_and_probability(
        self, feature_row: FeatureRow
    ) -> tuple[SignalDirection, float]:
        """Infer signal direction and calibrated probability from model bundle or generator."""
        if self.signal_generator is not None:
            return self.signal_generator(feature_row)

        if self.model_bundle is not None:
            # Predict using model bundle
            feats_array = np.array([list(feature_row.features.values())], dtype=np.float64)
            if self.model_bundle.scaler is not None:
                transformed = self.model_bundle.scaler.transform(feats_array)
                feats_array = np.asarray(transformed, dtype=np.float64)

            model = self.model_bundle.model
            raw_prob = float(model.predict_proba(feats_array)[0, 1])

            # Apply probability calibrator if present
            if self.model_bundle.calibrator is not None:
                cal_dist = self.model_bundle.calibrator.calibrate(np.array([raw_prob]))
                cal_prob = float(cal_dist[0, 1])
            else:
                cal_prob = raw_prob

            if (
                self.model_bundle.calibrator is not None
                and self.model_bundle.calibrator.degeneracy_reason is not None
            ):
                return SignalDirection.HOLD, cal_prob

            policy = resolve_frozen_policy(self.model_bundle)
            call_threshold = policy.call_threshold if policy else 0.55
            put_threshold = policy.put_threshold if policy else 0.45
            if cal_prob >= call_threshold:
                return SignalDirection.CALL, cal_prob
            if cal_prob <= put_threshold:
                return SignalDirection.PUT, 1.0 - cal_prob
            return SignalDirection.HOLD, cal_prob

        # Fallback heuristic momentum direction if no bundle is attached
        ret1 = feature_row.features.get("return_1", 0.0)
        sma_ratio = feature_row.features.get("sma_ratio_5", 0.0)
        if ret1 > 0.0005 and sma_ratio > 0.0002:
            return SignalDirection.CALL, 0.62
        if ret1 < -0.0005 and sma_ratio < -0.0002:
            return SignalDirection.PUT, 0.62
        return SignalDirection.HOLD, 0.50
