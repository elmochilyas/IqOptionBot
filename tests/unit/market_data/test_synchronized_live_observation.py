"""Unit tests for synchronized live market microstructure observation and audit."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from iqoption_research.market_data.high_res_diagnostics import (
    observe_live_candle_updates,
    observe_synchronized_live_candles,
)
from iqoption_research.market_data.live_campaign_audit import (
    audit_synchronized_live_campaign,
    synchronize_live_campaign,
)


class _FakeWs:
    def __init__(self) -> None:
        self.is_authenticated = True
        self.connection_state = "AUTHENTICATED"
        self.server_time_ns = 1796227685 * 1_000_000_000
        self.queues: dict[tuple[int, int], asyncio.Queue[Any]] = {}
        self.sent_subscribes: list[tuple[str, dict[str, Any]]] = []
        self.unsubscribed: list[tuple[int, int]] = []

    def subscribe_candles(self, active_id: int, size: int) -> asyncio.Queue[Any]:
        q: asyncio.Queue[Any] = asyncio.Queue(maxsize=100)
        self.queues[active_id, size] = q
        return q

    def unsubscribe_candles(self, active_id: int, size: int) -> None:
        self.unsubscribed.append((active_id, size))

    async def send(self, name: str, msg: dict[str, Any], **kwargs: Any) -> None:
        self.sent_subscribes.append((name, msg))

    def candle_queue_stats(self) -> dict[str, Any]:
        return {"dropped_by_stream": {}, "total_dropped_frames": 0, "invalid_routing_frames": 0}


class _FakeClient:
    def __init__(self, ws: _FakeWs) -> None:
        self._ws = ws

    def assert_read_only(self) -> None:
        return None

    def stream_candle_telemetry(self) -> dict[str, Any]:
        return {"queue_stats": self._ws.candle_queue_stats()}


def _make_frame(aid: int, sec: int, mid: float, spread: float) -> dict[str, Any]:
    return {
        "active_id": aid,
        "size": 60,
        "from": 1796227620,
        "to": 1796227680,
        "at": (1796227620 + sec) * 1_000_000_000,
        "open": 1.08470,
        "max": mid + 0.0001,
        "min": mid - 0.0001,
        "close": mid,
        "bid": mid - spread / 2.0,
        "ask": mid + spread / 2.0,
        "volume": float(sec),
    }


@pytest.mark.asyncio
async def test_synchronized_observation_routing_sync_and_audit(tmp_path: Path) -> None:
    ws = _FakeWs()
    client = _FakeClient(ws)

    async def _feeder() -> None:
        await asyncio.sleep(0.02)
        # Matching seconds 1, 2, 3, 4; sec=5 only on EURUSD (missing on OP), sec=6 only on OP
        for sec, m1, m2 in [
            (1, 1.08470, 1.08472),
            (2, 1.08472, 1.08474),
            (3, 1.08472, 1.08474),  # zero return -> tests explicit zero-return handling
            (4, 1.08470, 1.08471),
        ]:
            await ws.queues[1, 60].put(_make_frame(1, sec, m1, 0.00001))
            await ws.queues[1861, 60].put(_make_frame(1861, sec, m2, 0.00002))
        # Mismatched active_id injected into queue 1 -> must be rejected
        await ws.queues[1, 60].put(_make_frame(1861, 10, 1.085, 0.00002))
        # Unmatched observations
        await ws.queues[1, 60].put(_make_frame(1, 5, 1.08471, 0.00001))
        await ws.queues[1861, 60].put(_make_frame(1861, 6, 1.08473, 0.00002))

    task = asyncio.create_task(_feeder())
    manifest = await observe_synchronized_live_candles(
        client,
        active_ids=(1, 1861),
        size=60,
        duration_seconds=1,
        root=tmp_path,
        campaign_id="sync_test_campaign",
        chunk_size=10,
    )
    await task

    assert manifest["status"] == "OBSERVATION_COMPLETE"
    assert manifest["sessions"]["1"]["total_updates"] == 5
    assert manifest["sessions"]["1"]["stream_identity_mismatches"] == 1
    assert manifest["sessions"]["1861"]["total_updates"] == 5

    cdir = Path(manifest["campaign_dir"])
    assert (cdir / "campaign_manifest.json").is_file()

    sync = synchronize_live_campaign(cdir)
    assert sync["exact_matches_count"] == 4
    assert sync["unmatched_eurusd_count"] == 1
    assert sync["unmatched_eurusd_op_count"] == 1
    assert sync["integrity"]["1"]["sequence_contiguous"] is True
    assert sync["integrity"]["1861"]["sequence_contiguous"] is True

    audit = audit_synchronized_live_campaign(cdir)
    assert audit["per_instrument"]["EURUSD"]["return_transitions"]["zero_return_count"] == 1
    assert audit["synchronized_relationships"]["matched_observations"] == 4
    assert audit["execution_authority"] == "NONE"

    # Tampering check
    p0 = cdir / "eurusd" / "part_0000.parquet"
    p0.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        synchronize_live_campaign(cdir)


@pytest.mark.asyncio
async def test_synchronized_reconnect_cancellation_and_single_compat(tmp_path: Path) -> None:
    ws1 = _FakeWs()
    ws2 = _FakeWs()
    c1 = _FakeClient(ws1)
    c2 = _FakeClient(ws2)
    cancel_flag = False

    async def _reconnect() -> tuple[Any, Any]:
        return c2, None

    async def _driver() -> None:
        await asyncio.sleep(0.02)
        await ws1.queues[1, 60].put(_make_frame(1, 1, 1.08470, 0.00001))
        await ws1.queues[1861, 60].put(_make_frame(1861, 1, 1.08472, 0.00002))
        await ws1.queues[1, 60].put(ConnectionError("drop"))
        await asyncio.sleep(0.2)
        await ws2.queues[1, 60].put(_make_frame(1, 3, 1.08475, 0.00001))
        await ws2.queues[1861, 60].put(_make_frame(1861, 3, 1.08476, 0.00002))

    drv = asyncio.create_task(_driver())
    man = await observe_synchronized_live_candles(
        c1,
        active_ids=(1, 1861),
        size=60,
        duration_seconds=2,
        root=tmp_path,
        reconnect_factory=_reconnect,
        reconnect_base_delay=0.05,
        reconnect_max_delay=0.05,
        cancel_check=lambda: cancel_flag,
    )
    await drv
    assert man["session_reconnect_successes"] == 1
    assert man["sessions"]["1"]["total_updates"] == 2
    assert man["sessions"]["1861"]["total_updates"] == 2

    # Cooperative cancellation
    ws3 = _FakeWs()
    res_cancel = await observe_synchronized_live_candles(
        _FakeClient(ws3),
        active_ids=(1, 1861),
        size=60,
        duration_seconds=5,
        root=tmp_path,
        cancel_check=lambda: True,
    )
    assert res_cancel["status"] == "CANCELLED"

    # Existing single-instrument compatibility
    ws4 = _FakeWs()

    async def _feed4() -> None:
        await asyncio.sleep(0.02)
        await ws4.queues[1, 60].put(_make_frame(1, 1, 1.0847, 0.00001))

    t4 = asyncio.create_task(_feed4())
    single = await observe_live_candle_updates(
        _FakeClient(ws4), active_id=1, size=60, duration_seconds=1, root=tmp_path
    )
    await t4
    assert single["status"] == "OBSERVATION_COMPLETE"
    assert single["total_updates"] == 1
    assert json.loads(Path(single["checkpoint_path"]).read_text(encoding="utf-8"))["active_id"] == 1
