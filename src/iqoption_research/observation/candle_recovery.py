"""Bounded completed-candle gap recovery state and sanitized diagnostics.

This module is deliberately separate from transport reconnection. A successful
WebSocket reconnect or restored subscription proves only that the socket is
usable; it does not prove that a completed candle was recovered or that the
feature buffer is causally ready for new PAPER decisions.

No network calls, orders, predictions, or candle fabrication happen here. The
runtime owns the read-only backfill call and applies only verified broker data.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Final

from iqoption_research.models.market import Candle
from iqoption_research.security.credentials import redact_secrets
from iqoption_research.streaming.events import StreamValidationResult

MAX_REJECTION_DIAGNOSTICS: Final[int] = 25


class CandleRecoveryStage(StrEnum):
    """Lifecycle of one completed-candle gap recovery cycle."""

    IDLE = "idle"
    GAP_DETECTED = "gap_detected"
    BACKFILL_REQUESTED = "backfill_requested"
    BACKFILL_VALIDATED = "backfill_validated"
    FRESH_WARMUP_STARTED = "fresh_warmup_started"
    CONTINUITY_RESTORED = "continuity_restored"
    RESUMED = "resumed"
    EXHAUSTED = "exhausted"


@dataclass(slots=True)
class CandleRejectionDiagnostic:
    """Structured, secret-free evidence for one rejected completed candle."""

    detected_at_utc: str
    symbol: str
    timeframe_seconds: int
    candle_from_ts: int
    candle_to_ts: int
    expected_from_ts: int | None
    verdict: str
    reason: str
    missing_interval: dict[str, int] | None
    recovery_stage: str
    backfill_result: str
    recovery_attempts: int

    def update_outcome(self, *, recovery_stage: str, backfill_result: str) -> None:
        """Attach the eventual recovery outcome to the original rejection record."""
        self.recovery_stage = recovery_stage
        self.backfill_result = redact_secrets(backfill_result)[:500]

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected_at_utc": self.detected_at_utc,
            "symbol": self.symbol,
            "timeframe_seconds": self.timeframe_seconds,
            "candle_from_ts": self.candle_from_ts,
            "candle_to_ts": self.candle_to_ts,
            "expected_from_ts": self.expected_from_ts,
            "verdict": self.verdict,
            "reason": self.reason,
            "missing_interval": (
                dict(self.missing_interval) if self.missing_interval is not None else None
            ),
            "recovery_stage": self.recovery_stage,
            "backfill_result": self.backfill_result,
            "recovery_attempts": self.recovery_attempts,
        }


@dataclass(slots=True)
class CandleRecoveryState:
    """Owns the independent, bounded budget for completed-candle recovery."""

    max_attempts: int = 3
    timeout_seconds: float = 120.0
    stage: CandleRecoveryStage = CandleRecoveryStage.IDLE
    attempts: int = 0
    backfill_result: str = "none"
    last_gap: dict[str, int] | None = None
    deadline_monotonic: float | None = None
    diagnostics: deque[CandleRejectionDiagnostic] = field(
        default_factory=lambda: deque(maxlen=MAX_REJECTION_DIAGNOSTICS)
    )
    duplicates_removed: int = 0
    out_of_order_reordered: bool = False

    @property
    def is_active(self) -> bool:
        return self.stage in {
            CandleRecoveryStage.GAP_DETECTED,
            CandleRecoveryStage.BACKFILL_REQUESTED,
            CandleRecoveryStage.BACKFILL_VALIDATED,
            CandleRecoveryStage.FRESH_WARMUP_STARTED,
            CandleRecoveryStage.CONTINUITY_RESTORED,
        }

    @property
    def time_remaining_seconds(self) -> float | None:
        if self.deadline_monotonic is None:
            return None
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def begin_gap(
        self,
        *,
        anchor_to_ts: int,
        candidate_from_ts: int,
        candidate_to_ts: int,
        timeframe_seconds: int,
        now_monotonic: float | None = None,
    ) -> bool:
        """Start a new gap cycle, or return False if this is the same active gap.

        A new gap always receives a fresh bounded budget; forming frames never
        call this method and therefore can never replenish it.
        """
        gap = {
            "anchor_to_ts": int(anchor_to_ts),
            "missing_from_ts": int(anchor_to_ts),
            "missing_to_ts_exclusive": int(candidate_from_ts),
            "candidate_from_ts": int(candidate_from_ts),
            "candidate_to_ts": int(candidate_to_ts),
            "timeframe_seconds": int(timeframe_seconds),
        }
        if self.is_active and self.last_gap == gap:
            return False
        self.stage = CandleRecoveryStage.GAP_DETECTED
        self.attempts = 0
        self.backfill_result = "none"
        self.last_gap = gap
        self.deadline_monotonic = (
            time.monotonic() if now_monotonic is None else now_monotonic
        ) + float(self.timeout_seconds)
        self.duplicates_removed = 0
        self.out_of_order_reordered = False
        return True

    def record_rejection(
        self,
        candle: Candle,
        validation: StreamValidationResult,
        *,
        expected_from_ts: int | None,
        backfill_result: str | None = None,
    ) -> CandleRejectionDiagnostic:
        """Append a sanitized rejection record without touching raw payloads."""
        diagnostic = CandleRejectionDiagnostic(
            detected_at_utc=datetime.now(UTC).isoformat(),
            symbol=str(candle.symbol),
            timeframe_seconds=int(candle.size.value),
            candle_from_ts=int(candle.from_ts),
            candle_to_ts=int(candle.to_ts),
            expected_from_ts=(None if expected_from_ts is None else int(expected_from_ts)),
            verdict=validation.verdict.value,
            reason=redact_secrets(validation.message)[:500],
            missing_interval=dict(self.last_gap) if self.last_gap is not None else None,
            recovery_stage=self.stage.value,
            backfill_result=backfill_result or self.backfill_result,
            recovery_attempts=self.attempts,
        )
        self.diagnostics.append(diagnostic)
        return diagnostic

    def begin_attempt(self) -> bool:
        """Consume one recovery attempt for a real backfill cycle."""
        if self.attempts >= self.max_attempts:
            return False
        self.attempts += 1
        self.stage = CandleRecoveryStage.BACKFILL_REQUESTED
        self.backfill_result = "attempted"
        return True

    def set_stage(self, stage: CandleRecoveryStage, *, backfill_result: str) -> None:
        self.stage = stage
        self.backfill_result = backfill_result

    def is_exhausted(self, *, now_monotonic: float | None = None) -> bool:
        if self.stage in {CandleRecoveryStage.RESUMED, CandleRecoveryStage.EXHAUSTED}:
            return False
        if not self.is_active:
            return False
        if self.attempts >= self.max_attempts:
            return True
        if self.deadline_monotonic is None:
            return False
        now = time.monotonic() if now_monotonic is None else now_monotonic
        return now >= self.deadline_monotonic

    def mark_exhausted(self, reason: str) -> None:
        self.stage = CandleRecoveryStage.EXHAUSTED
        self.backfill_result = redact_secrets(reason)[:500]

    def as_dict(self) -> dict[str, Any]:
        return {
            "candle_recovery_stage": self.stage.value,
            "candle_recovery_attempts": self.attempts,
            "candle_recovery_max_attempts": self.max_attempts,
            "candle_recovery_time_remaining_seconds": self.time_remaining_seconds,
            "candle_recovery_backfill_result": self.backfill_result,
            "candle_recovery_last_gap": (
                dict(self.last_gap) if self.last_gap is not None else None
            ),
            "candle_recovery_duplicates_removed": self.duplicates_removed,
            "candle_recovery_out_of_order_reordered": self.out_of_order_reordered,
            "candle_rejection_diagnostics": tuple(
                diagnostic.to_dict() for diagnostic in self.diagnostics
            ),
        }
