"""Milestone 5B: High-Resolution Data Acquisition unit tests (offline deterministic fixtures)."""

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
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest

from iqoption_research.connectors.iqoption.exceptions import TradingNotAllowedError
from iqoption_research.connectors.iqoption.protocol import (
    HIGH_RES_5S_ACTIVE_IDS,
    HIGH_RES_5S_TIMEFRAMES,
    SPOT_ALLOWED_TIMEFRAMES,
    build_get_candles_frame,
    validate_spot_market_data_frame,
)
from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel
from iqoption_research.market_data.cross_resolution import (
    list_compatible_m1_references,
    select_best_cross_resolution_snapshots,
    verify_5s_snapshot_against_m1_snapshot,
    verify_5s_to_m1_consistency,
)
from iqoption_research.market_data.high_res_diagnostics import (
    ALLOWED_LIVE_DURATIONS_MIN,
    FIVE_SEC_DEPTH_PROBE_TIMESTAMPS,
    FIVE_SEC_PILOT_END_UTC,
    FIVE_SEC_PILOT_START_UTC,
    MAX_LIVE_OBSERVATION_SECONDS,
    observe_live_candle_updates,
    run_5s_depth_probes,
)
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import ResearchDatasetManager


class _FakeWs:
    def __init__(self, payloads: list[Any] | None = None) -> None:
        self.is_authenticated = True
        self.connection_state = "AUTHENTICATED"
        self.server_time_ns: int | None = None
        self.sent_frames: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        for item in payloads or []:
            self._queue.put_nowait(item)

    async def send_and_wait(self, name: str, msg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self.sent_frames.append((name, msg, kwargs))
        body = msg.get("body", {})
        aid = int(body.get("active_id", 1))
        size = int(body.get("size", 5))
        to_ts = int(body.get("to", 1764511200))
        count = int(body.get("count", 20))
        candles = []
        for idx in range(count):
            f_ts = to_ts - (count - idx) * size
            base = 1.1000 if aid == 1 else 1.1005
            candles.append({
                "from": f_ts,
                "to": f_ts + size,
                "open": base,
                "max": base + 0.0002,
                "min": base - 0.0001,
                "close": base + 0.0001,
                "volume": 10 + idx,
            })
        return {"name": "candles", "msg": {"candles": candles}}

    async def send(self, name: str, msg: dict[str, Any], **kwargs: Any) -> None:
        self.sent_frames.append((name, msg, kwargs))

    def subscribe_candles(self, active_id: int, size: int) -> asyncio.Queue[Any]:
        return self._queue

    def unsubscribe_candles(self, active_id: int, size: int) -> None:
        return None


class _FakeClient:
    def __init__(self, payloads: list[Any] | None = None) -> None:
        self._ws = _FakeWs(payloads)

    def assert_read_only(self) -> None:
        return None

    def stream_candle_telemetry(self) -> dict[str, Any]:
        return {"dropped_frames": 0, "parse_errors": 0}


def test_scoped_5s_policy_preserves_m1_and_blocks_other_assets() -> None:
    assert SPOT_ALLOWED_TIMEFRAMES == (60, 300, 900)
    assert HIGH_RES_5S_ACTIVE_IDS == (1, 1861)
    assert HIGH_RES_5S_TIMEFRAMES == (5, 60)

    def _frame(aid: int, size: int) -> dict[str, Any]:
        return {
            "name": "sendMessage",
            "request_id": "req-1",
            "msg": build_get_candles_frame(aid, size, 1764511200, 20),
        }

    # Default Spot policy rejects 5s
    with pytest.raises(TradingNotAllowedError):
        validate_spot_market_data_frame(_frame(1, 5), authenticated=True)

    # Scoped 5s policy permits EURUSD (1) and EURUSD_OP (1861) only
    validate_spot_market_data_frame(
        _frame(1, 5),
        authenticated=True,
        allowed_active_ids=HIGH_RES_5S_ACTIVE_IDS,
        allowed_timeframes=HIGH_RES_5S_TIMEFRAMES,
    )
    validate_spot_market_data_frame(
        _frame(1861, 5),
        authenticated=True,
        allowed_active_ids=HIGH_RES_5S_ACTIVE_IDS,
        allowed_timeframes=HIGH_RES_5S_TIMEFRAMES,
    )
    with pytest.raises(TradingNotAllowedError):
        validate_spot_market_data_frame(
            _frame(1867, 5),
            authenticated=True,
            allowed_active_ids=HIGH_RES_5S_ACTIVE_IDS,
            allowed_timeframes=HIGH_RES_5S_TIMEFRAMES,
        )


def test_5s_depth_probes_cover_oct15_nov16_nov30() -> None:
    client = _FakeClient()
    res = asyncio.run(run_5s_depth_probes(client))
    assert res["probe_type"] == "5s_depth_probe"
    assert res["status"] == "PROBES_COMPLETED"
    assert res["count_limit_per_request"] == 20
    assert len(res["results"]) == len(FIVE_SEC_DEPTH_PROBE_TIMESTAMPS) * 2
    assert {r["window"] for r in res["results"]} == {"oct_15", "nov_16", "nov_30"}
    assert {r["requested_active_id"] for r in res["results"]} == {1, 1861}
    assert all(r["requested_timeframe_seconds"] == 5 for r in res["results"])


def test_5s_to_m1_cross_resolution_consistency_and_mismatch(tmp_path: Path) -> None:
    base_ts = 1764511200  # 2025-11-30T14:00:00Z (divisible by 60)
    s5: list[Candle] = []
    m1: list[Candle] = []
    for m in range(3):
        m_ts = base_ts + m * 60
        for k in range(12):
            ts = m_ts + k * 5
            op = 1.1000 + m * 0.001 + k * 0.0001
            cl = op + 0.00005
            s5.append(
                Candle(
                    active_id=1,
                    symbol="EURUSD",
                    size=CandleSize.SEC_5,
                    from_ts=ts,
                    to_ts=ts + 5,
                    at_ts=ts * 1_000_000_000,
                    open=op,
                    high=cl + 0.0001,
                    low=op - 0.0001,
                    close=cl,
                    volume=2.0,
                    bid=op,
                    ask=op,
                )
            )
        m1.append(
            Candle(
                active_id=1,
                symbol="EURUSD",
                size=CandleSize.MIN_1,
                from_ts=m_ts,
                to_ts=m_ts + 60,
                at_ts=m_ts * 1_000_000_000,
                open=1.1000 + m * 0.001,
                high=1.1000 + m * 0.001 + 11 * 0.0001 + 0.00015,
                low=1.1000 + m * 0.001 - 0.0001,
                close=1.1000 + m * 0.001 + 11 * 0.0001 + 0.00005,
                volume=24.0,
                bid=1.1000 + m * 0.001,
                ask=1.1000 + m * 0.001,
            )
        )

    ok = verify_5s_to_m1_consistency(s5, m1, symbol="EURUSD")
    assert ok["status"] == "CONSISTENT"
    assert ok["matched_minute_buckets"] == 3
    assert ok["exact_ohlc_matches"] == 3
    assert ok["exact_volume_matches"] == 3
    assert ok["max_ohlc_diff"] < 1e-12

    # Drop one 5s candle from the last minute -> incomplete group detected
    incomplete = verify_5s_to_m1_consistency(s5[:-1], m1, symbol="EURUSD")
    assert incomplete["incomplete_s5_groups"] == 1
    assert incomplete["missing_component_candles_count"] == 1
    assert incomplete["matched_minute_buckets"] == 2

    # Snapshot mismatch check refuses to compare EURUSD vs EURUSD_OP
    from iqoption_research.market_data.catalog import DatasetCatalog

    m1_op = [
        Candle(
            active_id=1861,
            symbol="EURUSD_OP",
            size=c.size,
            from_ts=c.from_ts,
            to_ts=c.to_ts,
            at_ts=c.at_ts,
            open=c.open,
            high=c.high,
            low=c.low,
            close=c.close,
            volume=c.volume,
            bid=c.bid,
            ask=c.ask,
        )
        for c in m1
    ]
    cat_dir = tmp_path / "data" / "datasets"
    cat = DatasetCatalog(cat_dir / "catalog.db")
    res1 = write_candles_parquet(s5, cat_dir, catalog=cat, source="iqoption_broker_collection")
    res2 = write_candles_parquet(m1_op, cat_dir, catalog=cat, source="iqoption_broker_collection")
    mgr = ResearchDatasetManager(tmp_path)
    discovered = {s.source_id: s for s in mgr.discover_sources() if s.is_eligible}
    assert res1.dataset_id in discovered
    assert res2.dataset_id in discovered
    s5_snap = mgr.prepare_dataset([discovered[res1.dataset_id]])
    m1_snap = mgr.prepare_dataset([discovered[res2.dataset_id]])
    assert s5_snap.manifest.snapshot_id.startswith("rds_eurusd_s5_")
    assert m1_snap.manifest.snapshot_id.startswith("rds_eurusd_op_m1_")
    with pytest.raises(ValueError, match="identical instrument symbol"):
        verify_5s_snapshot_against_m1_snapshot(
            tmp_path, s5_snap.manifest.snapshot_id, m1_snap.manifest.snapshot_id
        )

    # Disjoint M1 -> matched=0 and discrepancy metrics are None (N/A), never 0.0
    disjoint_m1 = [
        Candle(
            active_id=1,
            symbol="EURUSD",
            size=CandleSize.MIN_1,
            from_ts=c.from_ts - 86400,
            to_ts=c.to_ts - 86400,
            at_ts=c.at_ts,
            open=c.open,
            high=c.high,
            low=c.low,
            close=c.close,
            volume=c.volume,
            bid=c.bid,
            ask=c.ask,
        )
        for c in m1
    ]
    no_ov = verify_5s_to_m1_consistency(s5, disjoint_m1, symbol="EURUSD")
    assert no_ov["status"] == "NO_OVERLAPPING_COMPLETE_MINUTES"
    assert no_ov["matched_minute_buckets"] == 0
    for key in (
        "max_open_diff",
        "max_high_diff",
        "max_low_diff",
        "max_close_diff",
        "max_ohlc_diff",
        "mean_ohlc_diff",
        "max_volume_diff",
    ):
        assert no_ov[key] is None


def test_cross_resolution_overlap_selection_prefers_max_overlap_and_dev_filtered(
    tmp_path: Path,
) -> None:
    from iqoption_research.market_data.catalog import DatasetCatalog

    base_ts = 1764511200
    s5: list[Candle] = []
    m1_full: list[Candle] = []
    m1_partial: list[Candle] = []
    m1_disjoint: list[Candle] = []
    for m in range(3):
        m_ts = base_ts + m * 60
        for k in range(12):
            ts = m_ts + k * 5
            op = 1.1000 + m * 0.001 + k * 0.0001
            cl = op + 0.00005
            s5.append(
                Candle(
                    active_id=1,
                    symbol="EURUSD",
                    size=CandleSize.SEC_5,
                    from_ts=ts,
                    to_ts=ts + 5,
                    at_ts=ts * 1_000_000_000,
                    open=op,
                    high=cl + 0.0001,
                    low=op - 0.0001,
                    close=cl,
                    volume=2.0,
                    bid=op,
                    ask=op,
                )
            )
        bar = Candle(
            active_id=1,
            symbol="EURUSD",
            size=CandleSize.MIN_1,
            from_ts=m_ts,
            to_ts=m_ts + 60,
            at_ts=m_ts * 1_000_000_000,
            open=1.1000 + m * 0.001,
            high=1.1000 + m * 0.001 + 11 * 0.0001 + 0.00015,
            low=1.1000 + m * 0.001 - 0.0001,
            close=1.1000 + m * 0.001 + 11 * 0.0001 + 0.00005,
            volume=24.0,
            bid=1.1000 + m * 0.001,
            ask=1.1000 + m * 0.001,
        )
        m1_full.append(bar)
        if m == 0:
            m1_partial.append(bar)
        m1_disjoint.append(
            Candle(
                active_id=1,
                symbol="EURUSD",
                size=CandleSize.MIN_1,
                from_ts=m_ts - 86400,
                to_ts=m_ts - 86400 + 60,
                at_ts=(m_ts - 86400) * 1_000_000_000,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                bid=bar.bid,
                ask=bar.ask,
            )
        )

    cat_dir = tmp_path / "data" / "datasets"
    cat = DatasetCatalog(cat_dir / "catalog.db")
    r_s5 = write_candles_parquet(s5, cat_dir, catalog=cat, source="iqoption_broker_collection")
    r_disj = write_candles_parquet(
        m1_disjoint, cat_dir, catalog=cat, source="iqoption_broker_collection"
    )
    r_part = write_candles_parquet(
        m1_partial, cat_dir, catalog=cat, source="iqoption_broker_collection"
    )
    r_full = write_candles_parquet(
        m1_full, cat_dir, catalog=cat, source="iqoption_broker_collection"
    )

    mgr = ResearchDatasetManager(tmp_path)
    discovered = {s.source_id: s for s in mgr.discover_sources() if s.is_eligible}
    snap_s5 = mgr.prepare_dataset([discovered[r_s5.dataset_id]])
    snap_disj = mgr.prepare_dataset([discovered[r_disj.dataset_id]])
    snap_part = mgr.prepare_dataset([discovered[r_part.dataset_id]])
    snap_full = mgr.prepare_dataset(
        [discovered[r_full.dataset_id]],
        snapshot_id="rds_eurusd_m1_dev_filtered_test",
    )

    refs = list_compatible_m1_references(tmp_path, symbol="EURUSD")
    ref_ids = [r["m1_snapshot_id"] for r in refs]
    assert snap_disj.manifest.snapshot_id not in ref_ids
    assert ref_ids == [snap_full.manifest.snapshot_id, snap_part.manifest.snapshot_id]
    assert refs[0]["overlap_complete_minutes"] == 3
    assert refs[1]["overlap_complete_minutes"] == 1

    chosen_s5, chosen_m1, _ = select_best_cross_resolution_snapshots(tmp_path, symbol="EURUSD")
    assert chosen_s5 == snap_s5.manifest.snapshot_id
    assert chosen_m1 == snap_full.manifest.snapshot_id

    # Explicit selection of partial M1 snapshot works
    _, exp_m1, _ = select_best_cross_resolution_snapshots(
        tmp_path, symbol="EURUSD", m1_snapshot_id=snap_part.manifest.snapshot_id
    )
    assert exp_m1 == snap_part.manifest.snapshot_id


def test_live_observation_persists_all_records_and_preserves_bid_ask_presence(
    tmp_path: Path,
) -> None:
    assert ALLOWED_LIVE_DURATIONS_MIN == (5, 30, 60, 240)
    assert MAX_LIVE_OBSERVATION_SECONDS == 14400

    # 120 updates (>50 old cap): first 60 have no bid/ask, next 60 have genuine bid/ask
    payloads = []
    for idx in range(120):
        item: dict[str, Any] = {
            "active_id": 1,
            "size": 60,
            "from": 1764511200 + (idx // 20) * 60,
            "to": 1764511200 + (idx // 20) * 60 + 60,
            "at": (1764511200 + idx) * 1_000_000_000,
            "open": 1.1000,
            "max": 1.1005,
            "min": 1.0995,
            "close": 1.1000 + idx * 0.00001,
            "volume": 100 + idx,
        }
        if idx >= 60:
            item["bid"] = 1.0999
            item["ask"] = 1.1001
        payloads.append(item)

    client = _FakeClient(payloads)
    seen = 0

    def _cancel_after_all() -> bool:
        return client._ws._queue.empty() and seen >= 120

    def _prog(_el: int, _tot: int, msg: str) -> None:
        nonlocal seen
        if "120 updates" in msg:
            seen = 120

    res = asyncio.run(
        observe_live_candle_updates(
            client,
            active_id=1,
            size=60,
            duration_seconds=300,
            root=tmp_path,
            session_id="test_live_sess",
            chunk_size=50,
            progress_cb=_prog,
            cancel_check=_cancel_after_all,
        )
    )
    assert res["status"] == "CANCELLED"
    assert res["total_updates"] == 120
    assert res["has_original_bid_count"] == 60
    assert res["has_original_ask_count"] == 60
    assert res["genuine_bid_ask_updates_count"] == 60
    assert len(res["chunk_files"]) == 3  # 50 + 50 + 20

    sess_dir = tmp_path / "data" / "live_observations" / "test_live_sess"
    ckpt = json.loads((sess_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt["total_updates"] == 120
    assert ckpt["status"] == "CANCELLED"

    rows: list[dict[str, Any]] = []
    for fname in ckpt["chunk_files"]:
        rows.extend(pq.read_table(sess_dir / fname).to_pylist())
    assert len(rows) == 120
    assert rows[0]["has_original_bid"] is False
    assert rows[0]["bid"] is None
    assert rows[60]["has_original_bid"] is True
    assert rows[60]["bid"] == pytest.approx(1.0999)
    assert rows[60]["ask"] == pytest.approx(1.1001)


def test_desktop_collection_center_5s_preset_and_duration_controls(tmp_path: Path) -> None:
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
        panel._apply_5s_pilot_preset()

        assert panel.entry_start_utc.get().strip() == FIVE_SEC_PILOT_START_UTC
        assert panel.entry_end_utc.get().strip() == FIVE_SEC_PILOT_END_UTC
        assert panel.combo_timeframe.get().startswith("5 ")
        assert sorted(panel.get_selected_multi_assets()) == ["EURUSD", "EURUSD_OP"]

        for label, expected in (("5m", 300), ("30m", 1800), ("60m", 3600), ("240m", 14400)):
            panel.combo_hr_duration.set(label)
            assert panel._selected_live_duration_seconds() == expected

        # Scoped 5s policy blocks GBPUSD_OP in desktop callback
        panel.multi_asset_vars["GBPUSD_OP"].set(True)
        with patch(
            "iqoption_research.desktop.collection_center_panel.messagebox.showerror"
        ) as err_box:
            panel._start_multi_asset_backfill()
            err_box.assert_called_once()
    finally:
        executor.shutdown(wait=False)
        with contextlib.suppress(tk.TclError):
            nb.destroy()


def test_resolution_specific_coverage_and_already_covered_backfill(tmp_path: Path) -> None:
    from iqoption_research.market_data.catalog import DatasetCatalog
    from iqoption_research.market_data.collection_engine import HistoricalCollectionCoordinator
    from iqoption_research.market_data.multi_asset_backfill import MultiAssetBackfillCoordinator

    base_ts = 1796169600  # 2026-12-02T00:00:00Z
    # 1) Register EURUSD S5 snapshot for 10 minutes (120 S5 candles)
    s5_eur = [
        Candle(
            active_id=1,
            symbol="EURUSD",
            size=CandleSize.SEC_5,
            from_ts=base_ts + k * 5,
            to_ts=base_ts + (k + 1) * 5,
            at_ts=(base_ts + (k + 1) * 5) * 1_000_000_000,
            open=1.085,
            high=1.0852,
            low=1.0848,
            close=1.0851,
            volume=5.0,
            bid=1.0851,
            ask=1.0851,
        )
        for k in range(120)
    ]
    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    res_s5 = write_candles_parquet(
        s5_eur, tmp_path / "data" / "datasets", catalog=cat, source="iqoption_broker_collection"
    )
    disc = {s.source_id: s for s in mgr.discover_sources() if s.is_eligible}
    s5_snap = mgr.prepare_dataset([disc[res_s5.dataset_id]])

    coord = HistoricalCollectionCoordinator(tmp_path)

    # S5 coverage NEVER satisfies M1 request
    m1_missing = coord.inspect_coverage("EURUSD", base_ts, base_ts + 600, timeframe_seconds=60)
    assert len(m1_missing) == 1
    assert m1_missing[0].expected_candles_count == 10

    # EURUSD S5 coverage does NOT satisfy EURUSD_OP S5 request
    op_s5_missing = coord.inspect_coverage("EURUSD_OP", base_ts, base_ts + 600, timeframe_seconds=5)
    assert len(op_s5_missing) == 1
    assert op_s5_missing[0].expected_candles_count == 120

    # Partial S5 coverage (request 15 minutes where first 10 minutes are covered) -> 5m missing
    partial_s5 = coord.inspect_coverage("EURUSD", base_ts, base_ts + 900, timeframe_seconds=5)
    assert len(partial_s5) == 1
    assert partial_s5[0].from_ts == base_ts + 600
    assert partial_s5[0].expected_candles_count == 60

    # Full S5 coverage returns ALREADY_COVERED with verified=True and snapshot_id (no empty job failure)
    ma = MultiAssetBackfillCoordinator(coord)
    fake_client = _FakeClient()
    batch = asyncio.run(
        ma.run_backfill(
            symbols=["EURUSD"],
            start_utc="2026-12-02T00:00:00+00:00",
            end_utc="2026-12-02T00:10:00+00:00",
            client=fake_client,
            timeframe_seconds=5,
            operator_authorized=True,
        )
    )
    assert batch.completed_count == 1
    assert batch.failed_count == 0
    assert batch.asset_reports[0].status == "ALREADY_COVERED"
    assert batch.asset_reports[0].verified is True
    assert batch.asset_reports[0].snapshot_id == s5_snap.manifest.snapshot_id

    # M1 request over the same 10-minute S5 window still plans 10 M1 bars & requires receipts
    job_id, missing_m1, _ = coord.plan_collection(
        symbol="EURUSD",
        start_utc="2026-12-02T00:00:00+00:00",
        end_utc="2026-12-02T00:10:00+00:00",
        timeframe_seconds=60,
    )
    assert len(missing_m1) == 1
    assert missing_m1[0].expected_candles_count == 10
    rep = coord.verify_job_integrity(job_id)
    assert rep["verified"] is False
    assert any("Zero receipts" in e for e in rep["errors"])

    # M1 coverage does NOT satisfy S5 request
    m1_eur = [
        Candle(
            active_id=1,
            symbol="EURUSD",
            size=CandleSize.MIN_1,
            from_ts=base_ts + m * 60,
            to_ts=base_ts + (m + 1) * 60,
            at_ts=(base_ts + (m + 1) * 60) * 1_000_000_000,
            open=1.085,
            high=1.0852,
            low=1.0848,
            close=1.0851,
            volume=10.0,
            bid=1.0851,
            ask=1.0851,
        )
        for m in range(10)
    ]
    res_m1 = write_candles_parquet(
        m1_eur, tmp_path / "data" / "datasets", catalog=cat, source="iqoption_broker_collection"
    )
    disc2 = {s.source_id: s for s in mgr.discover_sources() if s.is_eligible}
    mgr.prepare_dataset([disc2[res_m1.dataset_id]])
    assert coord.inspect_coverage("EURUSD", base_ts, base_ts + 600, timeframe_seconds=60) == []
    op_m1_missing = coord.inspect_coverage(
        "EURUSD_OP", base_ts, base_ts + 600, timeframe_seconds=60
    )
    assert len(op_m1_missing) == 1
    assert op_m1_missing[0].expected_candles_count == 10
