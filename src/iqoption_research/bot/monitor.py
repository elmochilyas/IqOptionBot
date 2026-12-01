"""Real-time monitoring, state aggregation, and operational status snapshots.

Compiles execution metrics, feed health, risk controller state, and model inference
telemetry into immutable status snapshots without leaking credentials or secrets.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True, slots=True)
class BotStatusSnapshot:
    """Comprehensive, human-readable operational snapshot of the trading bot."""

    state: str
    mode: str
    uptime_seconds: float
    symbol: str
    connection_status: str
    model_name: str
    model_provenance: str
    data_provenance: str
    signal_authority: str
    last_prediction_direction: str
    last_prediction_prob: float
    confidence: float
    abstention_reason: str | None
    virtual_balance: float
    open_positions_count: int
    trade_count: int
    win_rate_pct: float
    session_pnl: float
    max_drawdown_pct: float
    circuit_breaker_state: str
    last_error: str | None
    feed_health: str
    feed_gaps_count: int
    rejected_candles_count: int
    data_source: str = "synthetic_replay"
    provenance: str = "engineering_only"
    uncertainty: float = 0.5
    settled_trades_count: int = 0
    risk_limits: dict[str, float] = field(default_factory=dict)
    error_history: tuple[str, ...] = ()
    last_message_time: str | None = None
    last_valid_candle_time: str | None = None
    last_completed_candle_time: str | None = None
    accepted_candles_count: int = 0
    reconnection_attempts: int = 0
    reconnect_attempts_total: int = 0
    reconnect_requests_total: int = 0
    reconnect_noops_total: int = 0
    reconnect_exhaustions_total: int = 0
    last_reconnect_result: str = "none"
    last_reconnect_reason: str | None = None
    account_evidence_source: str = "authoritative_broker"
    safety_verdict: str | None = None
    safety_block_reason: str | None = None
    original_rejection_reason: str | None = None
    safety_verification_age_seconds: float | None = None
    risk_halt_reason: str | None = None
    risk_halt_ts: float | None = None
    prediction_count: int = 0
    buffered_prediction_count: int = 0
    paper_trades_count: int = 0
    forming_candles_count: int = 0
    duplicate_candles_count: int = 0
    invalid_candles_count: int = 0
    time_remaining_seconds: float | None = None
    termination_reason: str | None = None
    subscription_state: str = "none"
    journal_records_count: int = 0
    unresolved_predictions_count: int = 0
    directional_accuracy_pct: float | None = None
    session_id: str | None = None
    feature_buffer_status: str = "unknown"
    feature_buffer_size: int = 0
    call_signals_count: int = 0
    put_signals_count: int = 0
    skip_signals_count: int = 0
    risk_rejections_count: int = 0
    authentication_status: str = "UNKNOWN"
    read_only_market_permission: str = "NOT_GRANTED"
    practice_wallet_authority: str = "UNKNOWN"
    local_paper_execution: str = "LOCAL_PAPER_ONLY"
    genuine_broker_execution: str = "DISABLED"
    candle_recovery_stage: str = "idle"
    candle_recovery_attempts: int = 0
    candle_recovery_max_attempts: int = 0
    candle_recovery_time_remaining_seconds: float | None = None
    candle_recovery_backfill_result: str = "none"
    candle_recovery_last_gap: dict[str, Any] | None = None
    candle_recovery_duplicates_removed: int = 0
    candle_recovery_out_of_order_reordered: bool = False
    candle_rejection_diagnostics: tuple[dict[str, Any], ...] = ()
    paper_decision_permission: str = "ALLOWED"
    paper_decision_block_reason: str | None = None
    outstanding_open_exposure: float = 0.0
    reserved_open_stake: float = 0.0
    # Daily-loss disclosure. The configured rule is a realized-loss trigger, not
    # a hard worst-case exposure cap; these fields make the difference visible.
    gross_realized_loss: float = 0.0
    remaining_daily_loss_budget: float = 0.0
    potential_total_gross_loss: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "mode": self.mode,
            "uptime_seconds": self.uptime_seconds,
            "symbol": self.symbol,
            "connection_status": self.connection_status,
            "model_name": self.model_name,
            "model_provenance": self.model_provenance,
            "data_provenance": self.data_provenance,
            "signal_authority": self.signal_authority,
            "last_prediction_direction": self.last_prediction_direction,
            "last_prediction_prob": self.last_prediction_prob,
            "confidence": self.confidence,
            "abstention_reason": self.abstention_reason,
            "virtual_balance": self.virtual_balance,
            "open_positions_count": self.open_positions_count,
            "trade_count": self.trade_count,
            "win_rate_pct": self.win_rate_pct,
            "session_pnl": self.session_pnl,
            "max_drawdown_pct": self.max_drawdown_pct,
            "circuit_breaker_state": self.circuit_breaker_state,
            "last_error": self.last_error,
            "feed_health": self.feed_health,
            "feed_gaps_count": self.feed_gaps_count,
            "rejected_candles_count": self.rejected_candles_count,
            "data_source": self.data_source,
            "provenance": self.provenance,
            "uncertainty": self.uncertainty,
            "settled_trades_count": self.settled_trades_count,
            "risk_limits": dict(self.risk_limits),
            "error_history": list(self.error_history),
            "last_message_time": self.last_message_time,
            "last_valid_candle_time": self.last_valid_candle_time,
            "last_completed_candle_time": self.last_completed_candle_time,
            "accepted_candles_count": self.accepted_candles_count,
            "reconnection_attempts": self.reconnection_attempts,
            "reconnect_attempts_total": self.reconnect_attempts_total,
            "reconnect_requests_total": self.reconnect_requests_total,
            "reconnect_noops_total": self.reconnect_noops_total,
            "reconnect_exhaustions_total": self.reconnect_exhaustions_total,
            "last_reconnect_result": self.last_reconnect_result,
            "last_reconnect_reason": self.last_reconnect_reason,
            "account_evidence_source": self.account_evidence_source,
            "safety_verdict": self.safety_verdict,
            "safety_block_reason": self.safety_block_reason,
            "original_rejection_reason": self.original_rejection_reason,
            "safety_verification_age_seconds": self.safety_verification_age_seconds,
            "risk_halt_reason": self.risk_halt_reason,
            "risk_halt_ts": self.risk_halt_ts,
            "prediction_count": self.prediction_count,
            "buffered_prediction_count": self.buffered_prediction_count,
            "paper_trades_count": self.paper_trades_count,
            "forming_candles_count": self.forming_candles_count,
            "duplicate_candles_count": self.duplicate_candles_count,
            "invalid_candles_count": self.invalid_candles_count,
            "time_remaining_seconds": self.time_remaining_seconds,
            "termination_reason": self.termination_reason,
            "subscription_state": self.subscription_state,
            "journal_records_count": self.journal_records_count,
            "unresolved_predictions_count": self.unresolved_predictions_count,
            "directional_accuracy_pct": self.directional_accuracy_pct,
            "session_id": self.session_id,
            "feature_buffer_status": self.feature_buffer_status,
            "feature_buffer_size": self.feature_buffer_size,
            "call_signals_count": self.call_signals_count,
            "put_signals_count": self.put_signals_count,
            "skip_signals_count": self.skip_signals_count,
            "risk_rejections_count": self.risk_rejections_count,
            "authentication_status": self.authentication_status,
            "read_only_market_permission": self.read_only_market_permission,
            "practice_wallet_authority": self.practice_wallet_authority,
            "local_paper_execution": self.local_paper_execution,
            "genuine_broker_execution": self.genuine_broker_execution,
            "candle_recovery_stage": self.candle_recovery_stage,
            "candle_recovery_attempts": self.candle_recovery_attempts,
            "candle_recovery_max_attempts": self.candle_recovery_max_attempts,
            "candle_recovery_time_remaining_seconds": (self.candle_recovery_time_remaining_seconds),
            "candle_recovery_backfill_result": self.candle_recovery_backfill_result,
            "candle_recovery_last_gap": (
                dict(self.candle_recovery_last_gap)
                if self.candle_recovery_last_gap is not None
                else None
            ),
            "candle_recovery_duplicates_removed": self.candle_recovery_duplicates_removed,
            "candle_recovery_out_of_order_reordered": (self.candle_recovery_out_of_order_reordered),
            "candle_rejection_diagnostics": tuple(self.candle_rejection_diagnostics),
            "paper_decision_permission": self.paper_decision_permission,
            "paper_decision_block_reason": self.paper_decision_block_reason,
            "outstanding_open_exposure": self.outstanding_open_exposure,
            "reserved_open_stake": self.reserved_open_stake,
            "gross_realized_loss": self.gross_realized_loss,
            "remaining_daily_loss_budget": self.remaining_daily_loss_budget,
            "potential_total_gross_loss": self.potential_total_gross_loss,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BotStatusSnapshot:
        return cls(
            state=str(data.get("state", "idle")),
            mode=str(data.get("mode", "offline_replay")),
            uptime_seconds=float(data.get("uptime_seconds", 0.0)),
            symbol=str(data.get("symbol", "EURUSD")),
            connection_status=str(data.get("connection_status", "disconnected")),
            model_name=str(data.get("model_name", "None")),
            model_provenance=str(data.get("model_provenance", "unknown")),
            data_provenance=str(data.get("data_provenance", "unknown")),
            signal_authority=str(data.get("signal_authority", "enabled")),
            last_prediction_direction=str(data.get("last_prediction_direction", "N/A")),
            last_prediction_prob=float(data.get("last_prediction_prob", 0.5)),
            confidence=float(data.get("confidence", 0.0)),
            abstention_reason=data.get("abstention_reason"),
            virtual_balance=float(data.get("virtual_balance", 10000.0)),
            open_positions_count=int(data.get("open_positions_count", 0)),
            trade_count=int(data.get("trade_count", 0)),
            win_rate_pct=float(data.get("win_rate_pct", 0.0)),
            session_pnl=float(data.get("session_pnl", 0.0)),
            max_drawdown_pct=float(data.get("max_drawdown_pct", 0.0)),
            circuit_breaker_state=str(data.get("circuit_breaker_state", "active")),
            last_error=data.get("last_error"),
            feed_health=str(data.get("feed_health", "healthy")),
            feed_gaps_count=int(data.get("feed_gaps_count", 0)),
            rejected_candles_count=int(data.get("rejected_candles_count", 0)),
            data_source=str(data.get("data_source", "synthetic_replay")),
            provenance=str(data.get("provenance", "engineering_only")),
            uncertainty=float(data.get("uncertainty", 0.5)),
            settled_trades_count=int(data.get("settled_trades_count", 0)),
            risk_limits=dict(data.get("risk_limits", {})),
            error_history=tuple(str(e) for e in data.get("error_history", ())),
            last_message_time=data.get("last_message_time"),
            last_valid_candle_time=data.get("last_valid_candle_time"),
            last_completed_candle_time=data.get("last_completed_candle_time"),
            accepted_candles_count=int(data.get("accepted_candles_count", 0)),
            reconnection_attempts=int(data.get("reconnection_attempts", 0)),
            reconnect_attempts_total=int(data.get("reconnect_attempts_total", 0)),
            reconnect_requests_total=int(data.get("reconnect_requests_total", 0)),
            reconnect_noops_total=int(data.get("reconnect_noops_total", 0)),
            reconnect_exhaustions_total=int(data.get("reconnect_exhaustions_total", 0)),
            last_reconnect_result=str(data.get("last_reconnect_result", "none")),
            last_reconnect_reason=data.get("last_reconnect_reason"),
            account_evidence_source=str(
                data.get("account_evidence_source", "authoritative_broker")
            ),
            safety_verdict=data.get("safety_verdict"),
            safety_block_reason=data.get("safety_block_reason"),
            original_rejection_reason=data.get("original_rejection_reason"),
            safety_verification_age_seconds=(
                float(data["safety_verification_age_seconds"])
                if data.get("safety_verification_age_seconds") is not None
                else None
            ),
            risk_halt_reason=data.get("risk_halt_reason"),
            risk_halt_ts=(
                float(data["risk_halt_ts"]) if data.get("risk_halt_ts") is not None else None
            ),
            prediction_count=int(data.get("prediction_count", 0)),
            buffered_prediction_count=int(
                data.get("buffered_prediction_count", data.get("prediction_count", 0))
            ),
            paper_trades_count=int(data.get("paper_trades_count", 0)),
            forming_candles_count=int(data.get("forming_candles_count", 0)),
            duplicate_candles_count=int(data.get("duplicate_candles_count", 0)),
            invalid_candles_count=int(data.get("invalid_candles_count", 0)),
            time_remaining_seconds=(
                float(data["time_remaining_seconds"])
                if data.get("time_remaining_seconds") is not None
                else None
            ),
            termination_reason=data.get("termination_reason"),
            subscription_state=str(data.get("subscription_state", "none")),
            journal_records_count=int(data.get("journal_records_count", 0)),
            unresolved_predictions_count=int(data.get("unresolved_predictions_count", 0)),
            directional_accuracy_pct=(
                float(data["directional_accuracy_pct"])
                if data.get("directional_accuracy_pct") is not None
                else None
            ),
            session_id=data.get("session_id"),
            feature_buffer_status=str(data.get("feature_buffer_status", "unknown")),
            feature_buffer_size=int(data.get("feature_buffer_size", 0)),
            call_signals_count=int(data.get("call_signals_count", 0)),
            put_signals_count=int(data.get("put_signals_count", 0)),
            skip_signals_count=int(data.get("skip_signals_count", 0)),
            risk_rejections_count=int(data.get("risk_rejections_count", 0)),
            authentication_status=str(data.get("authentication_status", "UNKNOWN")),
            read_only_market_permission=str(data.get("read_only_market_permission", "NOT_GRANTED")),
            practice_wallet_authority=str(data.get("practice_wallet_authority", "UNKNOWN")),
            local_paper_execution=str(data.get("local_paper_execution", "LOCAL_PAPER_ONLY")),
            genuine_broker_execution=str(data.get("genuine_broker_execution", "DISABLED")),
            candle_recovery_stage=str(data.get("candle_recovery_stage", "idle")),
            candle_recovery_attempts=int(data.get("candle_recovery_attempts", 0)),
            candle_recovery_max_attempts=int(data.get("candle_recovery_max_attempts", 0)),
            candle_recovery_time_remaining_seconds=(
                float(data["candle_recovery_time_remaining_seconds"])
                if data.get("candle_recovery_time_remaining_seconds") is not None
                else None
            ),
            candle_recovery_backfill_result=str(
                data.get("candle_recovery_backfill_result", "none")
            ),
            candle_recovery_last_gap=data.get("candle_recovery_last_gap"),
            candle_recovery_duplicates_removed=int(
                data.get("candle_recovery_duplicates_removed", 0)
            ),
            candle_recovery_out_of_order_reordered=bool(
                data.get("candle_recovery_out_of_order_reordered")
            ),
            candle_rejection_diagnostics=tuple(
                dict(item) if isinstance(item, dict) else {}
                for item in data.get("candle_rejection_diagnostics", ())
            ),
            paper_decision_permission=str(data.get("paper_decision_permission", "ALLOWED")),
            paper_decision_block_reason=data.get("paper_decision_block_reason"),
            outstanding_open_exposure=float(data.get("outstanding_open_exposure", 0.0)),
            reserved_open_stake=float(data.get("reserved_open_stake", 0.0)),
            gross_realized_loss=float(data.get("gross_realized_loss", 0.0)),
            remaining_daily_loss_budget=float(data.get("remaining_daily_loss_budget", 0.0)),
            potential_total_gross_loss=float(data.get("potential_total_gross_loss", 0.0)),
        )


class BotStatusMonitor:
    """Aggregates multi-subsystem telemetry into unified, sanitized status snapshots."""

    def __init__(self, started_at_ts: float | None = None) -> None:
        self.started_at_ts = started_at_ts if started_at_ts is not None else time.time()
        self._last_error: str | None = None
        self._error_history: list[str] = []

    def record_error(self, error_message: str) -> None:
        """Record the most recent operational error."""
        self._last_error = error_message
        self._error_history.append(f"{datetime.now(UTC).isoformat()} - {error_message}")
        if len(self._error_history) > 50:
            self._error_history.pop(0)

    def clear_error(self) -> None:
        """Clear recorded error."""
        self._last_error = None

    def build_snapshot(
        self,
        *,
        state: str,
        mode: str,
        symbol: str,
        connection_status: str,
        model_name: str,
        model_provenance: str = "unknown",
        data_provenance: str = "unknown",
        signal_authority: str = "enabled",
        last_prediction_direction: str = "N/A",
        last_prediction_prob: float = 0.5,
        confidence: float = 0.0,
        abstention_reason: str | None = None,
        virtual_balance: float = 10000.0,
        open_positions_count: int = 0,
        trade_count: int = 0,
        win_rate_pct: float = 0.0,
        session_pnl: float = 0.0,
        max_drawdown_pct: float = 0.0,
        circuit_breaker_state: str = "active",
        feed_health: str = "healthy",
        feed_gaps_count: int = 0,
        rejected_candles_count: int = 0,
        data_source: str = "synthetic_replay",
        provenance: str = "engineering_only",
        uncertainty: float = 0.5,
        settled_trades_count: int = 0,
        risk_limits: dict[str, float] | None = None,
        current_ts: float | None = None,
        last_message_time: str | None = None,
        last_valid_candle_time: str | None = None,
        last_completed_candle_time: str | None = None,
        accepted_candles_count: int = 0,
        reconnection_attempts: int = 0,
        reconnect_attempts_total: int = 0,
        reconnect_requests_total: int = 0,
        reconnect_noops_total: int = 0,
        reconnect_exhaustions_total: int = 0,
        last_reconnect_result: str = "none",
        last_reconnect_reason: str | None = None,
        account_evidence_source: str = "authoritative_broker",
        safety_verdict: str | None = None,
        safety_block_reason: str | None = None,
        original_rejection_reason: str | None = None,
        safety_verification_age_seconds: float | None = None,
        risk_halt_reason: str | None = None,
        risk_halt_ts: float | None = None,
        prediction_count: int = 0,
        buffered_prediction_count: int = 0,
        paper_trades_count: int = 0,
        forming_candles_count: int = 0,
        duplicate_candles_count: int = 0,
        invalid_candles_count: int = 0,
        time_remaining_seconds: float | None = None,
        termination_reason: str | None = None,
        subscription_state: str = "none",
        last_error: str | None = None,
        journal_records_count: int = 0,
        unresolved_predictions_count: int = 0,
        directional_accuracy_pct: float | None = None,
        session_id: str | None = None,
        feature_buffer_status: str = "unknown",
        feature_buffer_size: int = 0,
        call_signals_count: int = 0,
        put_signals_count: int = 0,
        skip_signals_count: int = 0,
        risk_rejections_count: int = 0,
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
        paper_decision_permission: str = "ALLOWED",
        paper_decision_block_reason: str | None = None,
        outstanding_open_exposure: float = 0.0,
        reserved_open_stake: float = 0.0,
        gross_realized_loss: float = 0.0,
        remaining_daily_loss_budget: float = 0.0,
        potential_total_gross_loss: float = 0.0,
    ) -> BotStatusSnapshot:
        """Create an immutable status snapshot for CLI dashboards or monitoring."""
        now = current_ts if current_ts is not None else time.time()
        uptime = max(0.0, now - self.started_at_ts)

        return BotStatusSnapshot(
            state=state,
            mode=mode,
            uptime_seconds=uptime,
            symbol=symbol,
            connection_status=connection_status,
            model_name=model_name,
            model_provenance=model_provenance,
            data_provenance=data_provenance,
            signal_authority=signal_authority,
            last_prediction_direction=last_prediction_direction,
            last_prediction_prob=last_prediction_prob,
            confidence=confidence,
            abstention_reason=abstention_reason,
            virtual_balance=virtual_balance,
            open_positions_count=open_positions_count,
            trade_count=trade_count,
            win_rate_pct=win_rate_pct,
            session_pnl=session_pnl,
            max_drawdown_pct=max_drawdown_pct,
            circuit_breaker_state=circuit_breaker_state,
            last_error=last_error if last_error is not None else self._last_error,
            feed_health=feed_health,
            feed_gaps_count=feed_gaps_count,
            rejected_candles_count=rejected_candles_count,
            data_source=data_source,
            provenance=provenance,
            uncertainty=uncertainty,
            settled_trades_count=settled_trades_count,
            risk_limits=dict(risk_limits or {}),
            error_history=tuple(self._error_history),
            last_message_time=last_message_time,
            last_valid_candle_time=last_valid_candle_time,
            last_completed_candle_time=last_completed_candle_time,
            accepted_candles_count=accepted_candles_count,
            reconnection_attempts=reconnection_attempts,
            reconnect_attempts_total=reconnect_attempts_total,
            reconnect_requests_total=reconnect_requests_total,
            reconnect_noops_total=reconnect_noops_total,
            reconnect_exhaustions_total=reconnect_exhaustions_total,
            last_reconnect_result=last_reconnect_result,
            last_reconnect_reason=last_reconnect_reason,
            account_evidence_source=account_evidence_source,
            safety_verdict=safety_verdict,
            safety_block_reason=safety_block_reason,
            original_rejection_reason=original_rejection_reason,
            safety_verification_age_seconds=safety_verification_age_seconds,
            risk_halt_reason=risk_halt_reason,
            risk_halt_ts=risk_halt_ts,
            prediction_count=prediction_count,
            buffered_prediction_count=buffered_prediction_count,
            paper_trades_count=paper_trades_count,
            forming_candles_count=forming_candles_count,
            duplicate_candles_count=duplicate_candles_count,
            invalid_candles_count=invalid_candles_count,
            time_remaining_seconds=time_remaining_seconds,
            termination_reason=termination_reason,
            subscription_state=subscription_state,
            journal_records_count=journal_records_count,
            unresolved_predictions_count=unresolved_predictions_count,
            directional_accuracy_pct=directional_accuracy_pct,
            session_id=session_id,
            feature_buffer_status=feature_buffer_status,
            feature_buffer_size=feature_buffer_size,
            call_signals_count=call_signals_count,
            put_signals_count=put_signals_count,
            skip_signals_count=skip_signals_count,
            risk_rejections_count=risk_rejections_count,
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
            paper_decision_permission=paper_decision_permission,
            paper_decision_block_reason=paper_decision_block_reason,
            outstanding_open_exposure=outstanding_open_exposure,
            reserved_open_stake=reserved_open_stake,
            gross_realized_loss=gross_realized_loss,
            remaining_daily_loss_budget=remaining_daily_loss_budget,
            potential_total_gross_loss=potential_total_gross_loss,
        )
