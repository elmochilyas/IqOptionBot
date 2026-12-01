"""Non-invasive PAPER decision capture for the desktop shadow sidecar."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from iqoption_research.desktop_observation.contracts import (
    UI_STATE_DISCLAIMER,
    DesktopObservationSnapshot,
    InstrumentClass,
    OtcStatus,
    PaperDecisionSnapshot,
    ShadowComparison,
    direction_from_signal_value,
    instrument_class_from_product_type,
    new_id,
    normalize_asset_symbol,
    normalize_text,
)
from iqoption_research.desktop_observation.journal import SidecarJournal
from iqoption_research.desktop_observation.shadow import ShadowEvaluator
from iqoption_research.execution.engine import EngineStepResult, PaperTradingEngine
from iqoption_research.models.market import Candle

logger = logging.getLogger(__name__)

_STOP = object()


@dataclass(frozen=True, slots=True)
class _QueuedDecision:
    decision: PaperDecisionSnapshot
    observation: DesktopObservationSnapshot


class PaperDecisionRecorder:
    """Asynchronously journals PAPER decisions and compares them off-thread."""

    def __init__(
        self,
        observation_provider: Callable[[], DesktopObservationSnapshot],
        journal: SidecarJournal,
        *,
        evaluator: ShadowEvaluator | None = None,
        max_queue_size: int = 512,
    ) -> None:
        self._observation_provider = observation_provider
        self._journal = journal
        self._evaluator = evaluator or ShadowEvaluator()
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max_queue_size)
        self._dropped = 0
        self._drop_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._work,
            name="desktop-shadow-decision-recorder",
            daemon=True,
        )
        self._closed = threading.Event()

    @property
    def dropped_count(self) -> int:
        with self._drop_lock:
            return self._dropped

    def record(
        self,
        *,
        step: EngineStepResult,
        candle: Candle,
        decision_ts: float,
    ) -> None:
        """Enqueue a decision without blocking or raising into the PAPER engine."""
        if self._closed.is_set():
            return
        if self._thread.ident is None:
            self._thread.start()
        decision = build_decision_snapshot(
            step=step,
            candle=candle,
            decision_ts=decision_ts,
        )
        observation = self._observation_provider()
        try:
            self._queue.put_nowait(_QueuedDecision(decision=decision, observation=observation))
        except queue.Full:
            with self._drop_lock:
                self._dropped += 1

    def flush(self, *, timeout_seconds: float = 5.0) -> None:
        """Wait up to ``timeout_seconds`` for queued work; used by tests."""
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.005)

    def close(self) -> None:
        """Stop the worker after all queued work completes."""
        self._closed.set()
        if not self._thread.is_alive():
            return
        self.flush(timeout_seconds=5.0)
        try:
            self._queue.put_nowait(_STOP)
        except queue.Full:
            return
        self._thread.join(timeout=5.0)

    def _work(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._closed.is_set():
                    return
                continue
            try:
                if item is _STOP:
                    return
                queued = cast(_QueuedDecision, item)
                comparison = self._evaluator.compare(queued.decision, queued.observation)
                self._append(self._journal.append_decision, queued.decision)
                self._append(self._journal.append_comparison, comparison)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Desktop shadow recorder task failed: %s", exc)
            finally:
                self._queue.task_done()

    @staticmethod
    def _append(writer: Callable[[Any], None], record: Any) -> None:
        try:
            writer(record)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Desktop shadow journal write failed: %s", exc)


class ObservedPaperEngine:
    """Transparent PAPER engine wrapper that only observes returned decisions."""

    def __init__(
        self,
        engine: PaperTradingEngine,
        recorder: PaperDecisionRecorder,
        *,
        candle_size_seconds: int,
    ) -> None:
        self._engine = engine
        self._recorder = recorder
        self._candle_size_seconds = int(candle_size_seconds)

    @property
    def wrapped_engine(self) -> PaperTradingEngine:
        return self._engine

    @property
    def shadow_recorder(self) -> PaperDecisionRecorder:
        return self._recorder

    def process_candle(
        self,
        candle: Candle,
        *,
        now_ts: float | None = None,
        allow_decisions: bool = True,
    ) -> EngineStepResult:
        """Call the engine exactly once, then enqueue passive shadow evidence."""
        result = self._engine.process_candle(
            candle,
            now_ts=now_ts,
            allow_decisions=allow_decisions,
        )
        try:
            self._recorder.record(
                step=result,
                candle=candle,
                decision_ts=float(now_ts if now_ts is not None else candle.to_ts),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("PAPER shadow capture failed; engine result preserved: %s", exc)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


def wrap_paper_engine(
    engine: PaperTradingEngine,
    recorder: PaperDecisionRecorder,
    *,
    candle_size_seconds: int,
) -> PaperTradingEngine:
    """Return an engine-compatible observer wrapper for BotController injection."""
    return cast(
        PaperTradingEngine,
        ObservedPaperEngine(
            engine,
            recorder,
            candle_size_seconds=candle_size_seconds,
        ),
    )


def build_decision_snapshot(
    *,
    step: EngineStepResult,
    candle: Candle,
    decision_ts: float,
) -> PaperDecisionSnapshot:
    """Normalize one returned EngineStepResult into sidecar evidence."""
    order = step.new_order
    signal = step.signal
    symbol = order.symbol if order is not None else candle.symbol
    direction = direction_from_signal_value(
        order.side.value if order is not None else (signal.direction.value if signal else None)
    )
    base_symbol = normalize_asset_symbol(symbol)
    otc_status = (
        OtcStatus.OTC
        if normalize_text(symbol).endswith("OTC") and base_symbol is not None
        else OtcStatus.NON_OTC
        if base_symbol is not None
        else OtcStatus.UNKNOWN
    )
    instrument_class = (
        instrument_class_from_product_type(order.product_type.value)
        if order is not None
        else InstrumentClass.UNKNOWN
    )
    expiry_ts = order.expiry_ts if order is not None else None
    relative_expiration = max(0.0, expiry_ts - decision_ts) if expiry_ts is not None else None
    risk_status = (
        "PERMITTED"
        if order is not None
        else "DENIED"
        if step.risk_decision is not None and not step.risk_decision.permitted
        else "NO_ACTIONABLE_DECISION"
    )
    return PaperDecisionSnapshot(
        decision_id=new_id("paper_decision"),
        decision_ts_epoch=float(decision_ts),
        decision_ts_utc=datetime.fromtimestamp(float(decision_ts), tz=UTC).isoformat(),
        symbol=symbol,
        intended_direction=direction,
        stake=order.stake if order is not None else (signal.stake if signal is not None else None),
        payout_rate=order.payout_rate if order is not None else None,
        horizon_bars=(
            order.expiry_horizon_bars
            if order is not None
            else (signal.horizon_bars if signal is not None else None)
        ),
        relative_expiration_seconds=relative_expiration,
        absolute_expiration_ts=expiry_ts,
        instrument_class=instrument_class,
        otc_status=otc_status,
        risk_status=risk_status,
        order_id=order.order_id if order is not None else None,
        source="paper_engine_process_candle",
        disclaimer=UI_STATE_DISCLAIMER,
    )


__all__ = [
    "ObservedPaperEngine",
    "PaperDecisionRecorder",
    "ShadowComparison",
    "build_decision_snapshot",
    "wrap_paper_engine",
]
