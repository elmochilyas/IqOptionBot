"""Offline reliability tests for resilient passive live observation recording."""

from __future__ import annotations

import asyncio
import contextlib
import json
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.connectors.iqoption.exceptions import (
    LoginError,
    ReconnectExhaustedError,
)
from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel
from iqoption_research.market_data.high_res_diagnostics import (
    observe_live_candle_updates,
    verify_live_observation_session,
)


class _StubWs:
    def __init__(self, items: list[Any], *, authenticated: bool = True) -> None:
        self.is_authenticated = authenticated
        self.connection_state = "AUTHENTICATED" if authenticated else "DISCONNECTED"
        self.server_time_ns: int | None = None
        self.sent_frames: list[tuple[str, dict[str, Any]]] = []
        self.unsubscribed = False
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        for it in items:
            self._queue.put_nowait(it)

    def subscribe_candles(self, active_id: int, size: int) -> asyncio.Queue[Any]:
        return self._queue

    def unsubscribe_candles(self, active_id: int, size: int) -> None:
        self.unsubscribed = True

    async def send(self, name: str, msg: dict[str, Any], **kwargs: Any) -> None:
        self.sent_frames.append((name, msg))


class _StubClient:
    def __init__(self, ws: _StubWs) -> None:
        self._ws = ws

    def assert_read_only(self) -> None:
        return None

    def stream_candle_telemetry(self) -> dict[str, Any]:
        return {"total_dropped_frames": 0, "invalid_routing_frames": 0}


def _frame(idx: int, *, active_id: int = 1, size: int = 60, at_offset: int = 0) -> dict[str, Any]:
    return {
        "active_id": active_id,
        "size": size,
        "from": 1796201100 + (idx // 20) * 60,
        "to": 1796201100 + (idx // 20) * 60 + size,
        "at": (1796201100 + idx + at_offset) * 1_000_000_000,
        "open": 1.0864,
        "max": 1.0866,
        "min": 1.0862,
        "close": 1.0864 + idx * 0.00001,
        "bid": 1.08639 + idx * 0.00001,
        "ask": 1.08641 + idx * 0.00001,
        "volume": 10 + idx,
    }


def test_recoverable_interruption_restores_subscription_dedups_and_verifies_identity(
    tmp_path: Path,
) -> None:
    # Initial stream emits 2 valid frames, 1 wrong active_id, 1 wrong size, then ReconnectExhaustedError
    ws1 = _StubWs([
        _frame(0),
        _frame(1),
        _frame(2, active_id=1861),  # wrong active_id -> rejected
        _frame(3, size=5),  # wrong size -> rejected
        ReconnectExhaustedError("Reconnection exhausted after 3 attempts"),
    ])
    # Reconnected stream emits duplicate of frame 1, then 2 new frames
    ws2 = _StubWs([
        _frame(1),  # duplicate -> suppressed
        _frame(4),
        _frame(5),
    ])
    cleaned: list[str] = []

    async def _reconnect() -> tuple[Any, Any]:
        async def _cleanup() -> None:
            cleaned.append("ws2")

        return _StubClient(ws2), _cleanup

    done = False

    def _cancel() -> bool:
        return ws2._queue.empty() and len(ws2.sent_frames) >= 1 and done

    seen_updates = 0

    def _status(st: dict[str, Any]) -> None:
        nonlocal done, seen_updates
        seen_updates = st["total_updates"]
        if seen_updates >= 4 and ws2._queue.empty():
            done = True

    res = asyncio.run(
        observe_live_candle_updates(
            _StubClient(ws1),
            active_id=1,
            size=60,
            duration_seconds=30,
            root=tmp_path,
            session_id="sess_recover",
            chunk_size=500,
            flush_interval_seconds=60.0,
            reconnect_factory=_reconnect,
            reconnect_base_delay=0.01,
            reconnect_max_delay=0.02,
            status_cb=_status,
            cancel_check=_cancel,
        )
    )
    assert res["status"] == "CANCELLED"
    assert res["total_updates"] == 4
    assert res["persisted_updates"] == 4
    assert res["stream_identity_mismatches"] == 2
    assert res["duplicate_updates_suppressed"] == 1
    assert res["session_reconnect_attempts"] == 1
    assert res["session_reconnect_successes"] == 1
    assert len(res["outage_events"]) == 1
    assert res["outage_events"][0]["recovered"] is True
    assert ws2.sent_frames[0][0] == "subscribeMessage"
    assert cleaned == ["ws2"]

    ver = verify_live_observation_session(tmp_path / "data" / "live_observations" / "sess_recover")
    assert ver["integrity_ok"] is True
    assert ver["persisted_rows"] == 4
    assert ver["sequence_gaps"] == 0


def test_multiple_failed_reconnects_then_recovery_and_exhausted_budget(tmp_path: Path) -> None:
    ws1 = _StubWs([_frame(0), ConnectionError("socket reset")])
    ws_ok = _StubWs([_frame(1)])
    attempts = 0

    async def _flaky_reconnect() -> tuple[Any, None]:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError(f"dial timeout #{attempts}")
        return _StubClient(ws_ok), None

    def _cancel_after_ok() -> bool:
        return attempts >= 3 and ws_ok._queue.empty() and ws_ok.sent_frames != []

    res = asyncio.run(
        observe_live_candle_updates(
            _StubClient(ws1),
            active_id=1,
            size=60,
            duration_seconds=30,
            root=tmp_path,
            session_id="sess_flaky",
            reconnect_factory=_flaky_reconnect,
            max_session_reconnects=4,
            reconnect_base_delay=0.01,
            reconnect_max_delay=0.02,
            cancel_check=_cancel_after_ok,
        )
    )
    assert res["session_reconnect_attempts"] == 3
    assert res["session_reconnect_successes"] == 1
    assert res["total_updates"] == 2
    assert len(res["reconnect_attempt_records"]) == 3
    assert res["reconnect_attempt_records"][0]["outcome"] == "FAILED"
    assert "dial timeout #1" in res["reconnect_attempt_records"][0]["error"]
    assert res["reconnect_attempt_records"][2]["outcome"] == "RECOVERED"

    # Exhausted retry budget
    ws_fail = _StubWs([_frame(0), ConnectionError("broken pipe")])

    async def _always_fail() -> tuple[Any, None]:
        raise ConnectionError("still offline")

    exhausted = asyncio.run(
        observe_live_candle_updates(
            _StubClient(ws_fail),
            active_id=1,
            size=60,
            duration_seconds=30,
            root=tmp_path,
            session_id="sess_exhausted",
            reconnect_factory=_always_fail,
            max_session_reconnects=2,
            reconnect_base_delay=0.01,
            reconnect_max_delay=0.01,
        )
    )
    assert exhausted["status"] == "OBSERVATION_FAILED"
    assert "exhausted after 2 attempts" in str(exhausted["error"])
    assert exhausted["persisted_updates"] == 1
    assert len(exhausted["reconnect_attempt_records"]) == 2
    ver = verify_live_observation_session(
        tmp_path / "data" / "live_observations" / "sess_exhausted"
    )
    assert ver["integrity_ok"] is True


def test_auth_rejection_stops_immediately_and_cancel_during_backoff(tmp_path: Path) -> None:
    ws_auth = _StubWs([_frame(0), LoginError("SSID rejected")])
    reconnect_called = 0

    async def _should_not_run() -> tuple[Any, None]:
        nonlocal reconnect_called
        reconnect_called += 1
        return _StubClient(_StubWs([])), None

    res_auth = asyncio.run(
        observe_live_candle_updates(
            _StubClient(ws_auth),
            active_id=1,
            size=60,
            duration_seconds=30,
            root=tmp_path,
            session_id="sess_auth_reject",
            reconnect_factory=_should_not_run,
        )
    )
    assert res_auth["status"] == "OBSERVATION_FAILED"
    assert "LoginError" in str(res_auth["error"])
    assert reconnect_called == 0

    # Cancellation during backoff exits promptly without waiting 60s
    ws_cancel = _StubWs([ConnectionError("drop")])
    cancel_flag = False

    def _status_trigger(st: dict[str, Any]) -> None:
        nonlocal cancel_flag
        if st["status"] == "RECONNECTING" and st["reconnect_attempts"] >= 1:
            cancel_flag = True

    res_cancel = asyncio.run(
        observe_live_candle_updates(
            _StubClient(ws_cancel),
            active_id=1,
            size=60,
            duration_seconds=30,
            root=tmp_path,
            session_id="sess_cancel_backoff",
            reconnect_factory=_should_not_run,
            reconnect_base_delay=30.0,
            reconnect_max_delay=60.0,
            status_cb=_status_trigger,
            cancel_check=lambda: cancel_flag,
        )
    )
    assert res_cancel["status"] == "CANCELLED"
    assert reconnect_called == 0


def test_simulated_four_hour_bounded_chunking_and_desktop_terminal_status(
    tmp_path: Path,
) -> None:
    # 1,200 updates in a 14,400s session with chunk_size=500 -> exactly 3 chunks (500+500+200)
    ws_4h = _StubWs([_frame(i) for i in range(1200)])
    statuses: list[dict[str, Any]] = []

    def _status(st: dict[str, Any]) -> None:
        statuses.append(st)

    res = asyncio.run(
        observe_live_candle_updates(
            _StubClient(ws_4h),
            active_id=1,
            size=60,
            duration_seconds=14400,
            root=tmp_path,
            session_id="sess_4h_sim",
            chunk_size=500,
            flush_interval_seconds=60.0,
            status_cb=_status,
            cancel_check=lambda: (
                ws_4h._queue.empty() and any(s["total_updates"] == 1200 for s in statuses)
            ),
        )
    )
    assert res["total_updates"] == 1200
    assert res["persisted_updates"] == 1200
    assert len(res["chunk_files"]) == 3
    ver = verify_live_observation_session(tmp_path / "data" / "live_observations" / "sess_4h_sim")
    assert ver["integrity_ok"] is True
    assert ver["persisted_rows"] == 1200
    ckpt = json.loads(
        (tmp_path / "data" / "live_observations" / "sess_4h_sim" / "checkpoint.json").read_text(
            encoding="utf-8"
        )
    )
    assert ckpt["max_unflushed_window_seconds"] == 60.0

    # Desktop UI terminal status + metrics verification
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    nb = ttk.Notebook(root)
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        dash = SimpleNamespace(root=tmp_path, executor=executor, window=root)
        panel = CollectionCenterPanel(dash, nb)
        panel._apply_live_status({
            "status": "OBSERVATION_FAILED",
            "elapsed_seconds": 4588,
            "remaining_seconds": 9812,
            "progress_pct": 31.9,
            "total_updates": 4526,
            "persisted_updates": 4526,
            "connection_state": "FAILED",
            "reconnect_attempts": 3,
            "last_received_utc": "2026-12-02T10:01:58+00:00",
        })
        assert "OBSERVATION_FAILED" in panel.lbl_status_badge.cget("text")
        assert "01:16:28" in panel.lbl_elapsed.cget("text")
        assert "02:43:32" in panel.lbl_elapsed.cget("text")
        assert panel.lbl_candles.cget("text") == "4526 rx / 4526 persisted"
        assert "reconnects=3" in panel.lbl_cursor.cget("text")
    finally:
        executor.shutdown(wait=False)
        with contextlib.suppress(tk.TclError):
            nb.destroy()
