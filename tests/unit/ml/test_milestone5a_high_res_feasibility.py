"""Milestone 5A offline verification suite: High-Resolution Market Data Feasibility."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from iqoption_research.connectors.iqoption.exceptions import TradingNotAllowedError
from iqoption_research.connectors.iqoption.protocol import (
    SPOT_ALLOWED_TIMEFRAMES,
    validate_high_res_diagnostic_frame,
)
from iqoption_research.market_data.high_res_diagnostics import (
    DEFAULT_HIGH_RES_EVIDENCE_DIR,
    analyze_high_res_probe_candles,
    observe_live_candle_updates,
    run_high_res_historical_probes,
    save_high_res_evidence,
)


def test_high_res_protocol_allowlist_and_bounds() -> None:
    assert SPOT_ALLOWED_TIMEFRAMES == (60, 300, 900)

    for aid in (1, 1861):
        for sz in (1, 5, 10, 15, 30, 60):
            validate_high_res_diagnostic_frame(
                {
                    "name": "sendMessage",
                    "msg": {
                        "name": "get-candles",
                        "version": "2.0",
                        "body": {"active_id": aid, "size": sz, "count": 20, "to": 1796000000},
                    },
                },
                authenticated=True,
            )
            validate_high_res_diagnostic_frame(
                {
                    "name": "subscribeMessage",
                    "msg": {
                        "name": "candle-generated",
                        "params": {"routingFilters": {"active_id": aid, "size": sz}},
                    },
                },
                authenticated=True,
            )

    # Reject count > 20, unapproved active_id (76 OTC / 1867), and unapproved timeframe (120)
    for bad_body in (
        {"active_id": 1, "size": 5, "count": 21, "to": 1796000000},
        {"active_id": 76, "size": 5, "count": 10, "to": 1796000000},
        {"active_id": 1867, "size": 5, "count": 10, "to": 1796000000},
        {"active_id": 1, "size": 120, "count": 10, "to": 1796000000},
    ):
        with pytest.raises(TradingNotAllowedError):
            validate_high_res_diagnostic_frame(
                {
                    "name": "sendMessage",
                    "msg": {"name": "get-candles", "version": "2.0", "body": bad_body},
                },
                authenticated=True,
            )


def test_analyze_probe_candles_genuine_vs_fallback_and_boundaries() -> None:
    empty = analyze_high_res_probe_candles(
        [], symbol="EURUSD", active_id=1, requested_size=5, requested_end_ts=1796000000
    )
    assert empty["broker_status"] == "EMPTY_RESPONSE"
    assert empty["returned_count"] == 0

    raw = [
        # Genuine bid/ask (ask > bid)
        {
            "from": 1000,
            "to": 1005,
            "open": 1.1,
            "max": 1.101,
            "min": 1.099,
            "close": 1.1005,
            "bid": 1.1004,
            "ask": 1.1006,
            "volume": 3,
        },
        # Fallback / missing bid/ask (should NOT count as genuine)
        {
            "from": 1005,
            "to": 1010,
            "open": 1.1005,
            "max": 1.101,
            "min": 1.100,
            "close": 1.1008,
            "bid": 1.1008,
            "ask": 1.1008,
            "volume": 2,
        },
        # Missing 1010..1015 gap
        {"from": 1015, "to": 1020, "open": 1.1008, "max": 1.1012, "min": 1.1007, "close": 1.1010},
    ]
    summary = analyze_high_res_probe_candles(
        raw,
        symbol="EURUSD",
        active_id=1,
        requested_size=5,
        requested_end_ts=1020,
        envelope_active_id=None,
    )
    assert summary["broker_status"] == "VERIFIED_AVAILABLE"
    assert summary["duration_matches_requested"] is True
    assert summary["actual_candle_durations"] == [5]
    assert summary["ohlc_valid_count"] == 3
    assert summary["missing_boundaries_count"] == 1
    assert summary["genuine_bid_ask_count"] == 1
    assert summary["fallback_bid_ask_count"] == 2
    assert summary["volume_present_count"] == 2


def test_historical_probes_cancellation_and_evidence_sanitization(tmp_path: Path) -> None:
    ws = SimpleNamespace()
    ws.is_authenticated = True

    async def _send_and_wait(_name: str, msg: dict, **_kw: object) -> dict:
        sz = msg["body"]["size"]
        if sz == 1:
            return {"name": "candles", "msg": {"candles": []}}
        return {
            "name": "candles",
            "msg": {
                "candles": [
                    {
                        "from": 1796000000 - sz,
                        "to": 1796000000,
                        "open": 1.10,
                        "max": 1.11,
                        "min": 1.09,
                        "close": 1.105,
                        "volume": 5,
                    }
                ]
            },
        }

    ws.send_and_wait = AsyncMock(side_effect=_send_and_wait)
    client = SimpleNamespace(
        _ws=ws,
        _config=SimpleNamespace(request_timeout=5.0),
        assert_read_only=lambda: None,
        _extract_candles=lambda resp: resp["msg"]["candles"],
    )

    res = asyncio.run(
        run_high_res_historical_probes(
            client,
            recent_end_ts=1796000000,
            active_ids=(1, 1861),
            timeframes=(1, 5, 60),
            count=20,
        )
    )
    assert res["status"] == "PROBES_COMPLETED"
    assert len(res["results"]) == 6

    # Cancellation
    cancelled = asyncio.run(
        run_high_res_historical_probes(
            client,
            recent_end_ts=1796000000,
            active_ids=(1,),
            timeframes=(1, 5),
            cancel_check=lambda: True,
        )
    )
    assert cancelled["status"] == "CANCELLED"
    assert cancelled["results"] == []

    # Sanitization & path
    saved = save_high_res_evidence(
        tmp_path,
        {
            "ssid": "secret",
            "token": "tok",
            "balances": [{"amount": 500}],
            "results": res["results"],
        },
    )
    assert (
        DEFAULT_HIGH_RES_EVIDENCE_DIR in saved.parents
        or saved.parent == tmp_path / DEFAULT_HIGH_RES_EVIDENCE_DIR
    )
    doc = json.loads(saved.read_text(encoding="utf-8"))
    assert "ssid" not in doc and "token" not in doc and "balances" not in doc


def test_live_candle_observation_partial_vs_completed_and_cancel() -> None:
    q: asyncio.Queue[dict] = asyncio.Queue()
    # Two partial updates (to=1796000060 > server_time 1796000030) and one completed update
    q.put_nowait({
        "from": 1796000000,
        "to": 1796000060,
        "at": 1796000010_000_000_000,
        "close": 1.1001,
        "volume": 4,
    })
    q.put_nowait({
        "from": 1796000000,
        "to": 1796000060,
        "at": 1796000025_000_000_000,
        "close": 1.1004,
        "bid": 1.1003,
        "ask": 1.1005,
        "volume": 9,
    })
    q.put_nowait({
        "from": 1795999940,
        "to": 1796000000,
        "at": 1796000000_000_000_000,
        "close": 1.0999,
        "volume": 12,
    })

    ws = SimpleNamespace(
        is_authenticated=True,
        server_time_ns=1796000030_000_000_000,
        subscribe_candles=lambda _a, _s: q,
        unsubscribe_candles=lambda _a, _s: None,
        send=AsyncMock(),
    )
    client = SimpleNamespace(
        _ws=ws,
        assert_read_only=lambda: None,
        stream_candle_telemetry=lambda: {"total_dropped_frames": 0},
    )

    obs = asyncio.run(observe_live_candle_updates(client, active_id=1, size=60, duration_seconds=2))
    assert obs["status"] == "OBSERVATION_COMPLETE"
    assert obs["total_updates"] == 3
    assert obs["partial_updates_count"] == 2
    assert obs["completed_updates_count"] == 1
    assert obs["price_change_updates_count"] == 1
    assert obs["genuine_bid_ask_updates_count"] == 1
    assert obs["updates_per_minute"]["1796000000"] == 2


def test_desktop_collection_center_high_res_controls_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import tkinter as tk
    from concurrent.futures import ThreadPoolExecutor
    from tkinter import ttk

    from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel, messagebox

    root = tk.Tk()
    root.withdraw()
    nb = ttk.Notebook(root)
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        dash = SimpleNamespace(root=tmp_path, executor=executor, window=root)
        panel = CollectionCenterPanel(dash, nb)
        assert hasattr(panel, "btn_hr_probe")
        assert hasattr(panel, "btn_hr_live")
        assert hasattr(panel, "btn_hr_view")
        assert hasattr(panel, "btn_hr_export")

        info_msgs: list[tuple[str, str]] = []
        monkeypatch.setattr(messagebox, "showinfo", lambda t, m: info_msgs.append((t, m)))
        panel.btn_hr_view.invoke()
        assert len(info_msgs) == 1
        assert "No Diagnostic Evidence" in info_msgs[0][0]
    finally:
        executor.shutdown(wait=False)
        with contextlib.suppress(tk.TclError):
            nb.destroy()
