"""PAPER sidecar isolation, journaling, and off-engine worker tests."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import pytest

from iqoption_research.desktop_observation.journal import (
    COMPARISONS_FILE,
    DECISIONS_FILE,
    SNAPSHOTS_FILE,
    SidecarJournal,
)
from iqoption_research.desktop_observation.paper import (
    ObservedPaperEngine,
    PaperDecisionRecorder,
    build_decision_snapshot,
)
from iqoption_research.desktop_observation.service import (
    DesktopObservationService,
    unavailable_snapshot,
)
from iqoption_research.execution.engine import EngineStepResult, PaperTradingEngine
from iqoption_research.execution.models import OrderSide, PaperOrder
from iqoption_research.streaming.buffer import BufferStatus

pytestmark = pytest.mark.unit


class _FakeAdapter:
    def __init__(self) -> None:
        self.calls = 0

    def observe(self) -> Any:
        self.calls += 1
        return unavailable_snapshot("offline test")


class _FakeRecorder:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def record(self, **_: object) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("sidecar failure")


class _FakeEngine:
    def __init__(self) -> None:
        self.result = object()
        self.calls = 0
        self.allow_decisions_calls: list[bool] = []

    def process_candle(
        self,
        candle: Any,
        *,
        now_ts: float | None = None,
        allow_decisions: bool = True,
    ) -> object:
        self.calls += 1
        self.allow_decisions_calls.append(allow_decisions)
        return self.result

    def warm_up(self, candles: list[Any]) -> int:
        return len(candles)


def _order() -> PaperOrder:
    return PaperOrder(
        order_id="order_123",
        signal_id="sig_123",
        symbol="EURUSD",
        side=OrderSide.CALL,
        stake=100.0,
        created_ts=1_800_000_000.0,
        expiry_ts=1_800_000_060.0,
    )


def _step(order: PaperOrder | None = None) -> EngineStepResult:
    return EngineStepResult(
        step_index=1,
        candle_from_ts=1_799_999_940,
        candle_to_ts=1_800_000_000,
        candle_close=1.1,
        buffer_status=BufferStatus.READY,
        feature_row_produced=True,
        signal=None,
        risk_decision=None,
        new_order=order,
        settled_orders=(),
        portfolio_balance=10000.0,
        portfolio_equity=10000.0,
        consecutive_losses=0,
        circuit_state="active",  # type: ignore[arg-type]
    )


class _Candle:
    symbol = "EURUSD"
    to_ts = 1_800_000_000


def test_decision_snapshot_preserves_order_identity_and_expiration_kind() -> None:
    decision = build_decision_snapshot(
        step=_step(_order()),
        candle=_Candle(),  # type: ignore[arg-type]
        decision_ts=1_800_000_000.0,
    )
    assert decision.order_id == "order_123"
    assert decision.stake == 100.0
    assert decision.payout_rate == 0.85
    assert decision.relative_expiration_seconds == 60.0
    assert decision.absolute_expiration_ts == 1_800_000_060.0
    assert decision.otc_status.value == "NON_OTC"


def test_wrapper_returns_original_result_and_preserves_engine_exceptions() -> None:
    engine = _FakeEngine()
    recorder = _FakeRecorder()
    wrapper = ObservedPaperEngine(
        engine,  # type: ignore[arg-type]
        recorder,  # type: ignore[arg-type]
        candle_size_seconds=60,
    )
    result = wrapper.process_candle(_Candle(), now_ts=1_800_000_000.0)  # type: ignore[arg-type]
    assert result is engine.result
    assert engine.calls == 1
    assert recorder.calls == 1
    assert wrapper.warm_up([1, 2]) == 2

    failing = ObservedPaperEngine(
        _FakeEngine(),
        _FakeRecorder(fail=True),  # type: ignore[arg-type]
        candle_size_seconds=60,
    )
    assert (
        failing.process_candle(_Candle(), now_ts=1_800_000_000.0)  # type: ignore[arg-type]
        is failing.wrapped_engine.result
    )


def test_wrapper_signature_matches_paper_engine_process_candle() -> None:
    engine_parameters = inspect.signature(PaperTradingEngine.process_candle).parameters
    wrapper_parameters = inspect.signature(ObservedPaperEngine.process_candle).parameters
    assert tuple(engine_parameters) == ("self", "candle", "now_ts", "allow_decisions")
    assert tuple(wrapper_parameters) == tuple(engine_parameters)
    assert wrapper_parameters["allow_decisions"].default is True


def test_wrapper_forwards_allow_decisions_for_runtime_recovery_gate() -> None:
    engine = _FakeEngine()
    recorder = _FakeRecorder()
    wrapper = ObservedPaperEngine(
        engine,  # type: ignore[arg-type]
        recorder,  # type: ignore[arg-type]
        candle_size_seconds=60,
    )

    permitted = wrapper.process_candle(
        _Candle(),  # type: ignore[arg-type]
        now_ts=1_800_000_000.0,
        allow_decisions=True,
    )
    blocked = wrapper.process_candle(
        _Candle(),  # type: ignore[arg-type]
        now_ts=1_800_000_060.0,
        allow_decisions=False,
    )

    assert permitted is engine.result
    assert blocked is engine.result
    assert engine.allow_decisions_calls == [True, False]
    # Shadow capture remains passive for both paths; it never decides for the engine.
    assert recorder.calls == 2


def test_sidecar_worker_writes_independent_journals(tmp_path: Path) -> None:
    journal = SidecarJournal(tmp_path / "sidecar")
    service = DesktopObservationService(_FakeAdapter(), journal=journal, interval_seconds=0.05)
    service.start()
    try:
        deadline = time.monotonic() + 2.0
        while service.latest().evidence_class == "UNAVAILABLE" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert service.latest().evidence_class == "UNAVAILABLE"
        recorder = PaperDecisionRecorder(service.latest, journal)
        engine = _FakeEngine()
        engine.result = _step(_order())
        wrapper = ObservedPaperEngine(engine, recorder, candle_size_seconds=60)
        wrapper.process_candle(_Candle(), now_ts=1_800_000_000.0)  # type: ignore[arg-type]
        recorder.flush(timeout_seconds=2.0)
        recorder.close()
        assert (journal.directory / SNAPSHOTS_FILE).exists()
        assert (journal.directory / DECISIONS_FILE).exists()
        assert (journal.directory / COMPARISONS_FILE).exists()
        snapshot = json.loads(
            (journal.directory / SNAPSHOTS_FILE).read_text(encoding="utf-8").splitlines()[-1]
        )
        assert "pid" not in snapshot["record"]
        assert "executable_name" not in snapshot["record"]
        decision = json.loads(
            (journal.directory / DECISIONS_FILE).read_text(encoding="utf-8").splitlines()[-1]
        )
        assert decision["record"]["source"] == "paper_engine_process_candle"
        assert "screenshot" not in str(decision).lower()
        assert "password" not in str(decision).lower()
    finally:
        service.stop()


def test_service_latest_never_triggers_capture() -> None:
    adapter = _FakeAdapter()
    service = DesktopObservationService(adapter, interval_seconds=0.05)
    service.start()
    try:
        deadline = time.monotonic() + 2.0
        while adapter.calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert adapter.calls >= 1
        before = adapter.calls
        for _ in range(10):
            service.latest()
        assert adapter.calls == before
    finally:
        service.stop()


def test_cached_snapshot_expires_and_stop_is_immediate(tmp_path):
    from dataclasses import replace

    from iqoption_research.desktop_observation.windows_adapter import WindowsDesktopAdapter

    adapter = WindowsDesktopAdapter(stop_file=tmp_path / "STOP")
    service = DesktopObservationService(adapter)
    service._latest = replace(unavailable_snapshot("test"), captured_at_epoch=time.time() - 11)
    assert service.latest().recognition_status.value == "STALE"
    service._latest = unavailable_snapshot("test")
    adapter.stop_file.touch()
    assert service.latest().stop_file_present
    assert service.latest().safety_status.value == "REJECTED"


def test_timed_out_worker_cannot_be_restarted(tmp_path):
    import threading

    entered, release = threading.Event(), threading.Event()

    class SlowAdapter:
        def observe(self):
            entered.set()
            release.wait(2)
            return unavailable_snapshot("late result")

    service = DesktopObservationService(SlowAdapter(), journal=SidecarJournal(tmp_path))
    service.start()
    assert entered.wait(1)
    worker = service._thread
    service.stop(timeout_seconds=0.001)
    service.start()
    assert service._thread is worker
    release.set()
    service.stop()
    assert not service.is_running
    assert not (tmp_path / SNAPSHOTS_FILE).exists()
