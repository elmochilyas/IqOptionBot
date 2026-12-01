"""Bot controller managing automated execution, lifecycle state transitions, and safety controls.

Orchestrates the market observation adapter, ML inference pipeline, operational risk controller,
and paper-trading engine into a unified event-driven trading system.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from iqoption_research.bot.monitor import BotStatusMonitor, BotStatusSnapshot
from iqoption_research.bot.persistence import (
    LATEST_SESSION_FILENAME,
    LATEST_SNAPSHOT_FILENAME,
    atomic_write_json,
    write_latest_pair,
    write_latest_snapshot,
)
from iqoption_research.bot.session import DEFAULT_PREDICTION_BUFFER_SIZE, TradingSession
from iqoption_research.execution.engine import (
    EngineStepResult,
    PaperTradingConfig,
    PaperTradingEngine,
)
from iqoption_research.execution.risk import (
    OperationalRiskManager,
    RiskConfig,
)
from iqoption_research.inference.pipeline import InferenceResult, ModelInferencePipeline
from iqoption_research.inference.provenance import (
    ModelProvenance,
    classify_bundle_provenance,
)
from iqoption_research.ml.decision.engine import DecisionEngineConfig, StakeMode
from iqoption_research.ml.tracking.artifacts import ModelBundle
from iqoption_research.models.market import Candle
from iqoption_research.observation.adapter import (
    MarketObservationAdapter,
    ObservationAuthorizationToken,
    ObservationMode,
    ObservationSecurityError,
)
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.research.features.pipeline import FeatureRow

logger = logging.getLogger(__name__)

DEFAULT_BOT_SNAPSHOT_PATH: Final[Path] = Path("data/bot_sessions/latest_snapshot.json")


class BotState(StrEnum):
    """Lifecycle states of the AI trading bot."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class BotMode(StrEnum):
    """Operational mode of the trading bot."""

    OFFLINE_REPLAY = "offline_replay"
    OBSERVE_ONLY = "observe_only"


class InvalidBotStateTransitionError(RuntimeError):
    """Raised when an illegal lifecycle transition is attempted."""


@dataclass(frozen=True, slots=True)
class BotConfig:
    """Consolidated configuration for the autonomous trading bot."""

    symbol: str = "EURUSD"
    mode: BotMode = BotMode.OFFLINE_REPLAY
    candle_size_seconds: int = 60
    initial_balance: float = 10000.0
    payout_rate: float = 0.85
    fixed_stake: float = 100.0
    risk_config: RiskConfig = field(default_factory=RiskConfig)
    observation_token: ObservationAuthorizationToken | None = None
    refresh_local_simulation_verification: bool = True
    impute_missing_quotes: bool = False
    sessions_dir: Path | str = Path("data/bot_sessions")

    def __post_init__(self) -> None:
        if not math.isfinite(self.fixed_stake) or self.fixed_stake <= 0.0:
            raise ValueError("fixed_stake must be a finite positive amount")
        if self.candle_size_seconds <= 0:
            raise ValueError("candle_size_seconds must be > 0")
        if self.initial_balance <= 0.0:
            raise ValueError("initial_balance must be > 0")


class BotController:
    """Autonomous trading bot controller coordinating observation, inference, and execution."""

    def __init__(
        self,
        config: BotConfig | None = None,
        *,
        model_bundle: ModelBundle | None = None,
        inference_pipeline: ModelInferencePipeline | None = None,
        paper_engine: PaperTradingEngine | None = None,
        paper_engine_observer: Callable[[PaperTradingEngine], PaperTradingEngine] | None = None,
        observation_adapter: MarketObservationAdapter | None = None,
        allow_actionable_signals: bool | None = None,
        session: TradingSession | None = None,
        session_id: str | None = None,
        prediction_buffer_size: int = DEFAULT_PREDICTION_BUFFER_SIZE,
    ) -> None:
        self.config = config or BotConfig()
        self._state = BotState.IDLE
        self._started_at: float | None = None
        self._ingestion_blocked_reason: str | None = None
        self._paper_decision_block_reason: str | None = None
        self._termination_reason: str | None = None
        self.last_candle_provenance: str = "unknown"

        # Setup monitoring & session
        sessions_path = Path(self.config.sessions_dir)
        sessions_path.mkdir(parents=True, exist_ok=True)
        self.session = session or TradingSession(
            session_id=session_id,
            initial_balance=self.config.initial_balance,
            prediction_buffer_size=prediction_buffer_size,
            sessions_dir=sessions_path,
        )
        self.monitor = BotStatusMonitor()

        # Setup observation adapter
        obs_mode = (
            ObservationMode.OBSERVE_ONLY
            if self.config.mode == BotMode.OBSERVE_ONLY
            else ObservationMode.OFFLINE_REPLAY
        )
        self.observation_adapter = observation_adapter or MarketObservationAdapter(
            mode=obs_mode,
            symbol=self.config.symbol,
            candle_size_seconds=self.config.candle_size_seconds,
            authorization_token=self.config.observation_token,
        )

        # Model provenance determines whether predictions may drive paper orders
        self.model_provenance = (
            classify_bundle_provenance(model_bundle)
            if model_bundle is not None
            else ModelProvenance.UNKNOWN
        )
        if allow_actionable_signals is None:
            allow_actionable_signals = (
                self.config.mode == BotMode.OFFLINE_REPLAY
                or self.model_provenance.permits_actionable_signals
            )
        self.allow_actionable_signals = allow_actionable_signals
        self._signal_authority_reason: str | None = None
        if not allow_actionable_signals:
            self._signal_authority_reason = (
                f"MODEL_PROVENANCE_NOT_AUTHENTIC: '{self.model_provenance.value}' model may "
                "observe and collect data but cannot emit actionable paper-trade signals."
            )

        # Model metadata
        self.model_bundle = model_bundle
        if model_bundle is not None:
            self.model_version = str(
                model_bundle.metadata.get(
                    "version",
                    getattr(model_bundle.model, "version", "1.0.0"),
                )
            )
            self.model_name = getattr(
                model_bundle.model, "name", model_bundle.model.__class__.__name__
            )
        elif inference_pipeline is not None:
            self.model_name = inference_pipeline.model_name
            self.model_version = "1.0.0"
        else:
            self.model_name = "BuiltinDecisionEngine"
            self.model_version = "1.0.0"

        # Setup inference pipeline
        self.inference_pipeline = inference_pipeline
        if self.inference_pipeline is None and model_bundle is not None:
            self.inference_pipeline = ModelInferencePipeline(
                model_bundle, impute_missing_quotes=self.config.impute_missing_quotes
            )

        # Signal generator bridge connecting inference pipeline to PaperTradingEngine
        def _signal_bridge(
            feature_row: FeatureRow,
        ) -> tuple[SignalDirection, float]:
            if self.inference_pipeline is not None:
                res = self.inference_pipeline.infer(feature_row)
                if not self.allow_actionable_signals:
                    res = InferenceResult(
                        direction=SignalDirection.HOLD,
                        calibrated_probability=0.5,
                        raw_probability=res.raw_probability,
                        confidence=0.0,
                        abstention_reason=self._signal_authority_reason,
                        latency_ms=res.latency_ms,
                        candle_timestamp=res.candle_timestamp,
                        model_name=res.model_name,
                        feature_count=res.feature_count,
                        calibrated_prob_up=0.5,
                        side_probability=0.5,
                    )
                self.session.record_prediction(res)
                return res.direction, res.side_probability
            res = InferenceResult(
                direction=SignalDirection.HOLD,
                calibrated_probability=0.5,
                raw_probability=0.5,
                confidence=0.0,
                abstention_reason="NO_MODEL_PIPELINE: Builtin decision engine fallback",
                latency_ms=0.0,
                candle_timestamp=feature_row.available_at_ts,
                model_name=self.model_name,
                feature_count=len(feature_row.features),
                calibrated_prob_up=0.5,
                side_probability=0.5,
            )
            self.session.record_prediction(res)
            return SignalDirection.HOLD, 0.5

        # Setup paper trading engine with the configured stake propagated end to end
        decision_config = DecisionEngineConfig(
            mode=StakeMode.FIXED_AMOUNT,
            fixed_amount=self.config.fixed_stake,
            payout_rate=self.config.payout_rate,
            default_capital=self.config.initial_balance,
        )
        engine_cfg = PaperTradingConfig(
            symbol=self.config.symbol,
            payout_rate=self.config.payout_rate,
            candle_size_seconds=self.config.candle_size_seconds,
            initial_balance=self.config.initial_balance,
            is_replay=(self.config.mode == BotMode.OFFLINE_REPLAY),
            refresh_local_simulation_verification=(
                self.config.refresh_local_simulation_verification
            ),
            risk_config=self.config.risk_config,
            decision_config=decision_config,
        )
        self.risk_manager = OperationalRiskManager(self.config.risk_config)
        self.engine = paper_engine or PaperTradingEngine(
            config=engine_cfg,
            model_bundle=model_bundle,
            risk_manager=self.risk_manager,
            signal_generator=_signal_bridge,
        )
        if paper_engine_observer is not None:
            self.engine = paper_engine_observer(self.engine)

    @property
    def state(self) -> BotState:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._state == BotState.RUNNING

    @property
    def is_paused(self) -> bool:
        return self._state == BotState.PAUSED

    @property
    def uptime_seconds(self) -> float:
        if self._started_at is None:
            return 0.0
        return max(0.0, time.time() - self._started_at)

    @property
    def portfolio_balance(self) -> float:
        return self.engine.portfolio.current_balance

    @property
    def latest_session_path(self) -> Path:
        """Latest-session pointer inside this controller's configured directory."""
        return Path(self.config.sessions_dir) / LATEST_SESSION_FILENAME

    @property
    def latest_snapshot_path(self) -> Path:
        """Latest-snapshot pointer inside this controller's configured directory."""
        return Path(self.config.sessions_dir) / LATEST_SNAPSHOT_FILENAME

    def _persist_terminal_pair(
        self,
        reason: str,
        *,
        last_error: str | None = None,
        snapshot_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Publish a complete terminal record without letting older sessions regress it."""
        overrides = dict(snapshot_overrides or {})
        overrides.setdefault("termination_reason", reason)
        overrides.setdefault("last_error", last_error)
        snapshot = self.get_status_snapshot(**overrides)
        snapshot_data = snapshot.to_dict()
        session_data = self.session.to_dict()
        session_data.update({
            "state": snapshot.state,
            "mode": snapshot.mode,
            "termination_reason": reason,
            "last_error": last_error,
        })
        write_latest_pair(
            self.config.sessions_dir,
            session_payload=session_data,
            snapshot_payload=snapshot_data,
            session_id=self.session.session_id,
            started_at_ts=self.session.started_at_ts,
        )
        try:
            self.session.journal.save_jsonl()
        except OSError as exc:
            logger.warning("Failed to sync journal during terminal save: %s", exc)

    def start(self) -> None:
        """Start the bot and transition from IDLE/STOPPED -> RUNNING."""
        if self._state not in {BotState.IDLE, BotState.STOPPED}:
            raise InvalidBotStateTransitionError(
                f"Cannot start bot from current state '{self._state.value}'."
            )

        self._state = BotState.STARTING

        # Gated check for OBSERVE_ONLY mode
        if self.config.mode == BotMode.OBSERVE_ONLY:
            try:
                self.observation_adapter.assert_mode_permission()
            except ObservationSecurityError as exc:
                self._state = BotState.ERROR
                self.monitor.record_error(str(exc))
                raise

        self._state = BotState.RUNNING
        self._started_at = time.time()
        self.monitor.clear_error()

    def pause(self) -> None:
        """Pause trading and feature ingestion."""
        if self._state != BotState.RUNNING:
            raise InvalidBotStateTransitionError(
                f"Cannot pause bot from current state '{self._state.value}'."
            )
        self._state = BotState.PAUSED

    def resume(self) -> None:
        """Resume trading from PAUSED state."""
        if self._state != BotState.PAUSED:
            raise InvalidBotStateTransitionError(
                f"Cannot resume bot from current state '{self._state.value}'."
            )
        self._state = BotState.RUNNING

    def stop(
        self,
        reason: str | None = None,
        *,
        snapshot_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Gracefully stop the bot and persist a complete terminal snapshot."""
        self._state = BotState.STOPPING
        self._state = BotState.STOPPED
        final_reason = (
            reason or self._termination_reason or "CLEAN_SHUTDOWN: Normal session completion"
        )
        self._termination_reason = final_reason
        self._persist_terminal_pair(final_reason, snapshot_overrides=snapshot_overrides)

    def emergency_stop(
        self,
        reason: str = "Emergency kill switch activated by operator",
        *,
        snapshot_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Immediately trigger emergency kill switch, latch circuit breaker, and halt."""
        self.risk_manager.trigger_kill_switch(reason=reason)
        self._state = BotState.STOPPED
        self.monitor.record_error(f"EMERGENCY_STOP: {reason}")
        final_reason = f"EMERGENCY_STOP: {reason}"
        self._termination_reason = final_reason
        self._persist_terminal_pair(
            final_reason, last_error=reason, snapshot_overrides=snapshot_overrides
        )

    def fail(
        self,
        reason: str,
        *,
        termination_reason: str | None = None,
        snapshot_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Record a terminal runtime failure and persist its full diagnostics."""
        self.monitor.record_error(reason)
        self._state = BotState.ERROR
        final_reason = termination_reason or self._termination_reason or f"ERROR: {reason}"
        self._termination_reason = final_reason
        self._persist_terminal_pair(
            final_reason, last_error=reason, snapshot_overrides=snapshot_overrides
        )

    def block_ingestion(self, reason: str) -> None:
        """Block all new candle ingestion when feed health is no longer trustworthy."""
        self._ingestion_blocked_reason = reason
        self.monitor.record_error(reason)

    def unblock_ingestion(self) -> None:
        """Clear an ingestion block after explicit, authorized recovery."""
        self._ingestion_blocked_reason = None

    @property
    def ingestion_blocked_reason(self) -> str | None:
        return self._ingestion_blocked_reason

    def block_paper_decisions(self, reason: str) -> None:
        """Gate PAPER decisions independently of observation and transport state.

        Observation continues so a real completed candle can prove recovery. This
        gate never touches the operator risk kill switch and cannot be cleared by
        a successful transport reconnect alone.
        """
        self._paper_decision_block_reason = str(reason)

    def unblock_paper_decisions(self) -> None:
        """Allow PAPER decisions only after data readiness and operator authority."""
        self._paper_decision_block_reason = None

    @property
    def paper_decision_block_reason(self) -> str | None:
        return self._paper_decision_block_reason

    @property
    def paper_decision_permission(self) -> str:
        return "BLOCKED" if self._paper_decision_block_reason else "ALLOWED"

    def warm_up(self, candles: list[Candle]) -> int:
        """Pre-warm feature buffer with authentic candles without emitting trades."""
        return self.engine.warm_up(candles)

    def process_candle(
        self,
        candle: Candle,
        *,
        now_ts: float | None = None,
        persist_snapshot: bool = True,
    ) -> EngineStepResult | None:
        """Ingest candle through observation validation, ML inference, and execution."""
        if self._state != BotState.RUNNING:
            return None

        # A latched watchdog or a completed-candle recovery gate blocks PAPER
        # decisions, not observation itself. The feed must still be allowed to
        # prove recovery with a genuine completed candle; otherwise recovery
        # could never complete. Forming frames remain forming-only in the
        # observation adapter and cannot satisfy this path.
        execution_blocked = (
            self._ingestion_blocked_reason is not None
            or self._paper_decision_block_reason is not None
        )

        # Live observation must be judged against the wall clock, never the candle's own
        # timestamp (which would make every candle look perfectly fresh). Replay stays
        # deterministic by using virtual candle time.
        if self.config.mode == BotMode.OBSERVE_ONLY:
            current_now = now_ts if now_ts is not None else time.time()
        else:
            current_now = now_ts if now_ts is not None else float(candle.to_ts)
        self.session.record_candle()
        self.last_candle_provenance = candle.provenance

        # 1. Observation layer validation
        obs_event = self.observation_adapter.process_incoming_candle(
            candle, current_now_ts=current_now
        )
        if not obs_event.is_valid:
            return None

        # Resolve prior pending prediction outcomes against incoming completed candle
        self.session.journal.resolve_outcomes(candle)

        if execution_blocked:
            # The completed candle still advances the causal feature buffer and
            # settles existing PAPER positions, but produces no new signal,
            # PAPER order, or journal prediction. This keeps recovery possible
            # while the watchdog or completed-candle recovery gate is active.
            blocked_step = self.engine.process_candle(
                candle, now_ts=current_now, allow_decisions=False
            )
            for settled in blocked_step.settled_orders:
                self.session.record_settled_order(settled)
                self.session.journal.update_order_execution(
                    settled.order_id,
                    order_state=settled.state.value,
                    exit_price=settled.exit_price,
                    settlement_pnl=settled.simulated_pnl,
                    expiry_ts=settled.expiry_ts,
                    settlement_status=settled.metadata.get("settlement_status"),
                    settlement_candle_to_ts=settled.metadata.get("settlement_candle_to_ts"),
                    settlement_observation_ts=settled.metadata.get("settlement_observation_ts"),
                    settlement_price_source=settled.metadata.get("settlement_price_source"),
                    settlement_outcome=settled.metadata.get("settlement_outcome"),
                    timing_deviation_seconds=settled.metadata.get("timing_deviation_seconds"),
                    unresolved_settlement_detail=settled.metadata.get(
                        "unresolved_settlement_detail"
                    ),
                    payout_assumption=settled.metadata.get("payout_assumption"),
                    execution_evidence=dict(settled.metadata),
                )
            if persist_snapshot:
                self.persist_snapshot()
            return None

        # 2. Feed completed candle into paper-trading engine
        step_result = self.engine.process_candle(candle, now_ts=current_now)

        # 3. Track orders in session
        if step_result.new_order is not None:
            self.session.record_new_order(step_result.new_order)
        for settled in step_result.settled_orders:
            self.session.record_settled_order(settled)

        # 4. Record completed candle inference into persistent prediction journal
        if step_result.feature_row_produced and self.session.latest_prediction is not None:
            pred = self.session.latest_prediction
            if pred.candle_timestamp == candle.to_ts:
                # Preserve the engine's original rejection text in a dedicated
                # audit field; ``trade_block_reason`` stays the compact operator
                # classification used by older dashboards and journals.
                original_rejection_reason: str | None = None
                if step_result.safety_permitted is False:
                    original_rejection_reason = step_result.safety_message
                elif (
                    step_result.risk_decision is not None
                    and not step_result.risk_decision.permitted
                ):
                    original_rejection_reason = step_result.risk_decision.message
                elif step_result.risk_halt_reason:
                    original_rejection_reason = step_result.risk_halt_reason

                # Classify paper trade generation status and reasons
                if step_result.new_order is not None:
                    trade_status = "eligible_opened"
                    block_reason = None
                    order_id = step_result.new_order.order_id
                elif pred.direction == SignalDirection.HOLD:
                    order_id = None
                    if not self.allow_actionable_signals:
                        trade_status = "blocked_authority"
                        block_reason = self._signal_authority_reason
                    else:
                        trade_status = "none_hold"
                        block_reason = pred.abstention_reason
                else:
                    # Directional signal (CALL or PUT) produced, but no simulated order opened
                    order_id = None
                    if (
                        step_result.risk_decision is not None
                        and not step_result.risk_decision.permitted
                    ):
                        trade_status = "blocked_risk"
                        block_reason = step_result.risk_decision.message
                    elif self.risk_manager.is_halted:
                        trade_status = "blocked_risk"
                        block_reason = (
                            original_rejection_reason
                            or f"Operational risk circuit breaker latched: "
                            f"{step_result.circuit_state.value}"
                        )
                    else:
                        trade_status = "blocked_safety"
                        block_reason = "Practice safety check rejected proposal"

                dir_str = (
                    "UP"
                    if pred.direction == SignalDirection.CALL
                    else ("DOWN" if pred.direction == SignalDirection.PUT else "HOLD")
                )

                self.session.journal.record_inference(
                    symbol=candle.symbol,
                    candle_size_seconds=self.config.candle_size_seconds,
                    candle_from_ts=candle.from_ts,
                    candle_to_ts=candle.to_ts,
                    candle_close=candle.close,
                    model_name=self.model_name,
                    model_version=self.model_version,
                    model_provenance=self.model_provenance.value,
                    calibrated_probability=pred.calibrated_probability,
                    raw_probability=pred.raw_probability,
                    direction=dir_str,
                    confidence=pred.confidence,
                    uncertainty=max(0.0, min(1.0, 1.0 - (pred.confidence * 2.0))),
                    abstention_reason=pred.abstention_reason,
                    trade_status=trade_status,
                    trade_block_reason=block_reason,
                    paper_order_id=order_id,
                    risk_state=step_result.circuit_state.value,
                    original_rejection_reason=original_rejection_reason,
                    safety_verdict=(
                        step_result.safety_verdict.value
                        if step_result.safety_verdict is not None
                        else None
                    ),
                    safety_block_reason=(
                        step_result.safety_message
                        if step_result.safety_permitted is False
                        else None
                    ),
                    verification_source=step_result.account_evidence_source.value,
                    verification_age_seconds=step_result.safety_verification_age_seconds,
                    risk_halt_reason=step_result.risk_halt_reason,
                    risk_halt_ts=step_result.risk_halt_ts,
                    horizon_bars=1,
                    calibrated_prob_up=pred.calibrated_prob_up,
                    side_probability=pred.side_probability,
                    model_bundle_path=(
                        self.model_bundle.bundle_path or None
                        if self.model_bundle is not None
                        else None
                    ),
                    model_manifest_sha256=(
                        self.model_bundle.manifest_sha256 or None
                        if self.model_bundle is not None
                        else None
                    ),
                    effective_call_threshold=pred.effective_call_threshold,
                    effective_put_threshold=pred.effective_put_threshold,
                    threshold_source=pred.threshold_source,
                    calibration_version=pred.calibration_version,
                    calibration_abstention_reason=(
                        pred.abstention_reason
                        if pred.abstention_reason
                        and pred.abstention_reason.startswith("DEGENERATE_CALIBRATION")
                        else None
                    ),
                )

            # Bind every newly created simulated order to its originating
            # journal record with full local lifecycle evidence.
            if step_result.new_order is not None:
                order = step_result.new_order
                self.session.journal.update_order_execution(
                    order.order_id,
                    order_state=order.state.value,
                    entry_price=order.entry_price,
                    expiry_ts=order.expiry_ts,
                    decision_ts=order.metadata.get("decision_ts"),
                    simulated_entry_ts=order.metadata.get("simulated_entry_ts"),
                    target_candle_to_ts=order.metadata.get("target_candle_to_ts"),
                    contract_timing_kind=order.metadata.get("contract_timing_kind"),
                    entry_price_source=order.metadata.get("entry_price_source"),
                    settlement_status=order.metadata.get("settlement_status"),
                    payout_assumption=order.metadata.get("payout_assumption"),
                    broker_quote_claimed=order.metadata.get("broker_quote_claimed"),
                    execution_evidence=dict(order.metadata),
                )

            for settled in step_result.settled_orders:
                self.session.journal.update_order_execution(
                    settled.order_id,
                    order_state=settled.state.value,
                    exit_price=settled.exit_price,
                    settlement_pnl=settled.simulated_pnl,
                    expiry_ts=settled.expiry_ts,
                    settlement_status=settled.metadata.get("settlement_status"),
                    settlement_candle_to_ts=settled.metadata.get("settlement_candle_to_ts"),
                    settlement_observation_ts=settled.metadata.get("settlement_observation_ts"),
                    settlement_price_source=settled.metadata.get("settlement_price_source"),
                    settlement_outcome=settled.metadata.get("settlement_outcome"),
                    timing_deviation_seconds=settled.metadata.get("timing_deviation_seconds"),
                    unresolved_settlement_detail=settled.metadata.get(
                        "unresolved_settlement_detail"
                    ),
                    payout_assumption=settled.metadata.get("payout_assumption"),
                    execution_evidence=dict(settled.metadata),
                )

        # Direct replay callers keep candle-driven persistence. The continuous
        # runtime owns its own heartbeat snapshots so stale controller defaults
        # cannot overwrite live broker liveness during a forming-only stream.
        if persist_snapshot:
            self.persist_snapshot()
        return step_result

    def get_status_snapshot(
        self,
        *,
        termination_reason: str | None = None,
        time_remaining_seconds: float | None = None,
        connection_status: str | None = None,
        reconnection_attempts: int = 0,
        reconnect_attempts_total: int = 0,
        reconnect_requests_total: int = 0,
        reconnect_noops_total: int = 0,
        reconnect_exhaustions_total: int = 0,
        last_reconnect_result: str = "none",
        last_reconnect_reason: str | None = None,
        account_evidence_source: str | None = None,
        safety_verdict: str | None = None,
        safety_block_reason: str | None = None,
        original_rejection_reason: str | None = None,
        safety_verification_age_seconds: float | None = None,
        risk_halt_reason: str | None = None,
        risk_halt_ts: float | None = None,
        last_message_time: str | None = None,
        last_error: str | None = None,
        authentication_status: str = "UNKNOWN",
        read_only_market_permission: str = "NOT_GRANTED",
        practice_wallet_authority: str = "UNKNOWN",
        local_paper_execution: str = "LOCAL_PAPER_ONLY",
        genuine_broker_execution: str = "DISABLED",
        candle_recovery_stage: str = "idle",
        candle_recovery_attempts: int = 0,
        candle_recovery_max_attempts: int = 0,
        candle_recovery_time_remaining_seconds: float | None = None,
        candle_recovery_backfill_result: str = "none",
        candle_recovery_last_gap: dict[str, Any] | None = None,
        candle_recovery_duplicates_removed: int = 0,
        candle_recovery_out_of_order_reordered: bool = False,
        candle_rejection_diagnostics: tuple[dict[str, Any], ...] = (),
        paper_decision_permission: str | None = None,
        paper_decision_block_reason: str | None = None,
    ) -> BotStatusSnapshot:
        """Compile a comprehensive operational snapshot of the bot."""
        latest_pred = self.session.latest_prediction
        model_name = (
            self.inference_pipeline.model_name
            if self.inference_pipeline is not None
            else "BuiltinDecisionEngine"
        )
        conf = latest_pred.confidence if latest_pred is not None else 0.0

        risk_limits: dict[str, float] = {
            "max_stake_per_trade": self.config.risk_config.max_stake_per_trade,
            "max_daily_loss": self.config.risk_config.max_daily_loss,
            "max_daily_drawdown_pct": self.config.risk_config.max_daily_drawdown_pct * 100.0,
            "max_consecutive_losses": float(self.config.risk_config.max_consecutive_losses),
        }

        latest_c = self.observation_adapter.latest_candle
        last_candle_iso = (
            datetime.fromtimestamp(float(latest_c.to_ts), tz=UTC).isoformat()
            if latest_c is not None
            else None
        )
        conn_stat = (
            connection_status
            if connection_status is not None
            else ("connected" if self._state == BotState.RUNNING else "idle")
        )

        journal_summary = self.session.journal.build_summary()
        direction_counts = journal_summary.direction_counts
        paper_metrics = journal_summary.paper_trade_metrics
        feature_buffer = getattr(self.engine, "feature_buffer", None)

        return self.monitor.build_snapshot(
            state=self._state.value,
            mode=self.config.mode.value,
            symbol=self.config.symbol,
            connection_status=conn_stat,
            model_name=model_name,
            model_provenance=self.model_provenance.value,
            data_provenance=self.last_candle_provenance,
            signal_authority=("enabled" if self.allow_actionable_signals else "observation_only"),
            last_prediction_direction=(
                latest_pred.direction.value if latest_pred is not None else "N/A"
            ),
            last_prediction_prob=(
                latest_pred.calibrated_probability if latest_pred is not None else 0.5
            ),
            confidence=conf,
            abstention_reason=latest_pred.abstention_reason if latest_pred is not None else None,
            virtual_balance=self.engine.portfolio.current_balance,
            open_positions_count=len(self.engine.open_orders),
            trade_count=self.engine.portfolio.total_trades,
            win_rate_pct=self.engine.portfolio.win_rate * 100.0,
            session_pnl=self.engine.portfolio.total_pnl,
            max_drawdown_pct=self.engine.portfolio.max_drawdown_pct * 100.0,
            circuit_breaker_state=self.risk_manager.circuit_state.value,
            feed_health=self.observation_adapter.evaluate_feed_health().status.value,
            feed_gaps_count=self.observation_adapter.gaps_count,
            rejected_candles_count=self.observation_adapter.invalid_count,
            data_source=(
                "offline_replay"
                if self.config.mode == BotMode.OFFLINE_REPLAY
                else "live_observation"
            ),
            provenance=self.model_provenance.value,
            uncertainty=max(0.0, min(1.0, 1.0 - (conf * 2.0))),
            settled_trades_count=len(self.session.settled_orders),
            risk_limits=risk_limits,
            last_message_time=last_message_time,
            last_valid_candle_time=last_candle_iso,
            last_completed_candle_time=last_candle_iso,
            accepted_candles_count=self.observation_adapter.accepted_count,
            forming_candles_count=self.observation_adapter.forming_count,
            duplicate_candles_count=self.observation_adapter.duplicate_count,
            invalid_candles_count=self.observation_adapter.invalid_count,
            reconnection_attempts=reconnection_attempts,
            reconnect_attempts_total=reconnect_attempts_total,
            reconnect_requests_total=reconnect_requests_total,
            reconnect_noops_total=reconnect_noops_total,
            reconnect_exhaustions_total=reconnect_exhaustions_total,
            last_reconnect_result=last_reconnect_result,
            last_reconnect_reason=last_reconnect_reason,
            account_evidence_source=(
                account_evidence_source
                if account_evidence_source is not None
                else self.engine.account_evidence_source.value
            ),
            safety_verdict=(
                safety_verdict
                if safety_verdict is not None
                else getattr(self.engine.last_safety_verdict, "value", None)
            ),
            safety_block_reason=(
                safety_block_reason
                if safety_block_reason is not None
                else self.engine.last_safety_message
            ),
            original_rejection_reason=(
                original_rejection_reason
                if original_rejection_reason is not None
                else self.engine.last_safety_message
                if self.engine.last_safety_permitted is False
                else None
            ),
            safety_verification_age_seconds=(
                safety_verification_age_seconds
                if safety_verification_age_seconds is not None
                else self.engine.last_safety_verification_age_seconds
            ),
            risk_halt_reason=(
                risk_halt_reason if risk_halt_reason is not None else self.risk_manager.halt_reason
            ),
            risk_halt_ts=(risk_halt_ts if risk_halt_ts is not None else self.risk_manager.halt_ts),
            prediction_count=self.session.prediction_count,
            buffered_prediction_count=self.session.buffered_prediction_count,
            paper_trades_count=self.engine.portfolio.total_trades,
            time_remaining_seconds=time_remaining_seconds,
            termination_reason=termination_reason,
            subscription_state="active" if self._state == BotState.RUNNING else "inactive",
            last_error=last_error,
            journal_records_count=self.session.journal.total_records,
            unresolved_predictions_count=self.session.journal.pending_count,
            directional_accuracy_pct=(
                journal_summary.accuracy_metrics["accuracy_pct"]
                if journal_summary.total_predictions > 0
                else None
            ),
            session_id=self.session.session_id,
            feature_buffer_status=(
                getattr(getattr(feature_buffer, "status", None), "value", "unknown")
            ),
            feature_buffer_size=int(getattr(feature_buffer, "current_size", 0)),
            call_signals_count=int(direction_counts.get("UP", 0)),
            put_signals_count=int(direction_counts.get("DOWN", 0)),
            skip_signals_count=int(direction_counts.get("HOLD", 0)),
            risk_rejections_count=int(paper_metrics.get("blocked_by_risk", 0)),
            authentication_status=authentication_status,
            read_only_market_permission=read_only_market_permission,
            practice_wallet_authority=practice_wallet_authority,
            local_paper_execution=local_paper_execution,
            genuine_broker_execution=genuine_broker_execution,
            candle_recovery_stage=candle_recovery_stage,
            candle_recovery_attempts=candle_recovery_attempts,
            candle_recovery_max_attempts=candle_recovery_max_attempts,
            candle_recovery_time_remaining_seconds=candle_recovery_time_remaining_seconds,
            candle_recovery_backfill_result=candle_recovery_backfill_result,
            candle_recovery_last_gap=candle_recovery_last_gap,
            candle_recovery_duplicates_removed=candle_recovery_duplicates_removed,
            candle_recovery_out_of_order_reordered=candle_recovery_out_of_order_reordered,
            candle_rejection_diagnostics=candle_rejection_diagnostics,
            paper_decision_permission=(
                paper_decision_permission
                if paper_decision_permission is not None
                else ("BLOCKED" if self._paper_decision_block_reason else "ALLOWED")
            ),
            paper_decision_block_reason=(
                paper_decision_block_reason
                if paper_decision_block_reason is not None
                else self._paper_decision_block_reason
            ),
            outstanding_open_exposure=max(
                self.engine.state_machine.total_open_exposure,
                self.engine.portfolio.reserved_open_stake,
            ),
            reserved_open_stake=self.engine.portfolio.reserved_open_stake,
            gross_realized_loss=self.risk_manager.gross_realized_loss,
            remaining_daily_loss_budget=self.risk_manager.remaining_daily_loss_budget,
            potential_total_gross_loss=(
                self.risk_manager.gross_realized_loss
                + max(
                    self.engine.state_machine.total_open_exposure,
                    self.engine.portfolio.reserved_open_stake,
                )
            ),
        )

    def persist_snapshot(
        self,
        path: Path | str | None = None,
        **snapshot_overrides: Any,
    ) -> Path:
        """Write the current operational snapshot, atomically and session-owned."""
        explicit_path = path is not None
        target = Path(path) if path is not None else self.latest_snapshot_path
        snapshot = self.get_status_snapshot(**snapshot_overrides)
        payload = snapshot.to_dict()
        if explicit_path:
            atomic_write_json(target, payload)
        else:
            write_latest_snapshot(
                self.config.sessions_dir,
                payload,
                session_id=self.session.session_id,
                started_at_ts=self.session.started_at_ts,
            )
        return target

    @classmethod
    def load_latest_snapshot(cls, path: Path | str | None = None) -> BotStatusSnapshot | None:
        """Load the most recent persisted snapshot from disk."""
        target = Path(path) if path is not None else DEFAULT_BOT_SNAPSHOT_PATH
        if not target.is_file():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            return BotStatusSnapshot.from_dict(data)
        except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Failed to load snapshot from %s: %s", target, exc)
            return None
