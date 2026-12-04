"""Offline regression tests for the structured Data Library workspace."""

from __future__ import annotations

import contextlib
import hashlib
import tkinter as tk
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.desktop.data_library_panel import DataLibraryPanel
from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.ml.partitions import create_partition_manifest
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import (
    DiscoveredSource,
    ResearchDatasetManager,
)
from iqoption_research.research.reservations import ensure_reservation_file


def _make_candles(start_ts: int, count: int) -> list[Candle]:
    candles: list[Candle] = []
    for i in range(count):
        ts = start_ts + i * 60
        price = 1.1000 + (i % 10) * 0.0001
        candles.append(
            Candle(
                active_id=1,
                symbol="EURUSD",
                size=CandleSize.MIN_1,
                from_ts=ts,
                to_ts=ts + 60,
                at_ts=ts * 1_000_000_000,
                open=price,
                high=price + 0.0001,
                low=price - 0.0001,
                close=price + 0.00005,
                volume=100.0,
                bid=price,
                ask=price + 0.0001,
            )
        )
    return candles


def _register_snapshot(
    root: Path,
    *,
    snapshot_id: str,
    start_ts: int,
    count: int,
    purpose: str = "DEVELOPMENT",
) -> Any:
    candles = _make_candles(start_ts, count)
    base_dir = root / "data" / "datasets"
    cat = DatasetCatalog(base_dir / "catalog.db")
    res = write_candles_parquet(candles, base_dir, source="iqoption", catalog=cat)
    raw_path = Path(res.catalog_entry.file_path)
    parquet_path = raw_path if raw_path.is_absolute() else (base_dir / raw_path)
    sha = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    src = DiscoveredSource(
        source_id=res.catalog_entry.dataset_id,
        source_type="CATALOG_PARQUET",
        path=parquet_path,
        candle_count=len(candles),
        from_ts=candles[0].from_ts,
        to_ts=candles[-1].to_ts,
        from_utc=datetime.fromtimestamp(candles[0].from_ts, UTC).isoformat(),
        to_utc=datetime.fromtimestamp(candles[-1].to_ts, UTC).isoformat(),
        is_eligible=True,
        exclusion_reason=None,
        provenance_class="LEGACY_AUTHENTIC_COLLECTION",
        wallet_classification="UNKNOWN",
        sha256_checksum=sha,
    )
    return ResearchDatasetManager(root).prepare_dataset(
        [src], snapshot_id=snapshot_id, purpose=purpose
    )


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        with contextlib.suppress(tk.TclError):
            root.destroy()


def test_dataset_discovery_search_selection_and_partition_binding(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    ensure_reservation_file(tmp_path)

    # Snapshot A: Nov 1 (1,000 candles) with matching partition
    ts_a = int(datetime(2026, 11, 1, 0, 0, tzinfo=UTC).timestamp())
    snap_a = _register_snapshot(
        tmp_path, snapshot_id="rds_eurusd_m1_20261101_test", start_ts=ts_a, count=1000
    )
    part_a = create_partition_manifest(
        _make_candles(ts_a, 1000),
        snap_a.manifest.snapshot_id,
        snap_a.manifest.sha256_checksum,
        is_synthetic=True,
    )
    part_a.save(tmp_path / "data" / "partitions" / f"{part_a.manifest_id}.json")

    # Snapshot B: Dec 1 (1,020 candles) with NO partition
    ts_b = int(datetime(2026, 12, 1, 18, 0, tzinfo=UTC).timestamp())
    snap_b = _register_snapshot(
        tmp_path, snapshot_id="rds_eurusd_m1_20261201_small_1020", start_ts=ts_b, count=1020
    )

    panel = DataLibraryPanel(tk_root, root=tmp_path)

    # Both snapshots discovered, including small 1,020-candle snapshot
    all_ids = {r["snapshot_id"] for r in panel.datasets_table.rows()}
    assert snap_a.manifest.snapshot_id in all_ids
    assert snap_b.manifest.snapshot_id in all_ids

    # KPI must not sum overlapping snapshots into one bogus total
    assert panel.kpi_snapshots._value.cget("text") == "2"

    # Search by full snapshot_id filters to Snapshot B
    assert panel.datasets_table._search is not None
    panel.datasets_table._search.insert(0, "20261201_small_1020")
    panel.datasets_table._apply_filter()
    assert len(panel.datasets_table._visible) == 1
    assert panel.datasets_table._visible[0]["snapshot_id"] == snap_b.manifest.snapshot_id

    # Clear search restores both
    panel.datasets_table._clear_search()
    assert len(panel.datasets_table._visible) == 2

    # Select Snapshot A -> shows matching partition A
    assert panel.datasets_table.select_row("snapshot_id", snap_a.manifest.snapshot_id)
    assert part_a.manifest_id in panel.ds_partition_label.cget("text")

    # Select Snapshot B -> shows explicit empty partition state (never partition A)
    assert panel.datasets_table.select_row("snapshot_id", snap_b.manifest.snapshot_id)
    assert panel._ds_fields["snapshot_id"].cget("text") == snap_b.manifest.snapshot_id
    assert "1,020 retained" in panel._ds_fields["counts"].cget("text")
    assert "INSUFFICIENT FOR STANDALONE TRAINING" in panel._ds_fields["sufficiency"].cget("text")
    assert panel.ds_partition_label.cget("text") == "No partition registered for this dataset."
    assert part_a.manifest_id not in panel.ds_partition_label.cget("text")


def test_refresh_preserves_selection_and_discovers_new_snapshot(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    ensure_reservation_file(tmp_path)
    ts_1 = int(datetime(2026, 11, 2, 0, 0, tzinfo=UTC).timestamp())
    snap_1 = _register_snapshot(tmp_path, snapshot_id="rds_first", start_ts=ts_1, count=100)

    panel = DataLibraryPanel(tk_root, root=tmp_path)
    assert panel.datasets_table.select_row("snapshot_id", snap_1.manifest.snapshot_id)

    # Register second snapshot while panel is open
    ts_2 = int(datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp())
    snap_2 = _register_snapshot(tmp_path, snapshot_id="rds_second", start_ts=ts_2, count=120)

    # Ordinary refresh preserves selected snapshot_id (does not silently switch)
    panel.refresh()
    assert panel._selected_snapshot_id == snap_1.manifest.snapshot_id
    ids = {r["snapshot_id"] for r in panel.datasets_table.rows()}
    assert snap_2.manifest.snapshot_id in ids

    # Explicit select_snapshot_id selects the newly registered snapshot
    panel.refresh(select_snapshot_id=snap_2.manifest.snapshot_id)
    assert panel._selected_snapshot_id == snap_2.manifest.snapshot_id


def test_reservations_protected_r3_and_navigation_to_ai_research(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    ensure_reservation_file(tmp_path)

    # Create an R3-overlapping snapshot (Dec 16)
    ts_r3 = int(datetime(2026, 12, 16, 0, 0, tzinfo=UTC).timestamp())
    snap_r3 = _register_snapshot(
        tmp_path,
        snapshot_id="rds_r3_confirmatory",
        start_ts=ts_r3,
        count=60,
        purpose="CONFIRMATORY",
    )

    nav_calls: list[str] = []
    lab_calls: list[dict[str, Any]] = []
    train_started = {"flag": False}

    class _FakeSubNotebook:
        def __init__(self) -> None:
            self.selected_tab: int | None = None

        def select(self, idx: int) -> None:
            self.selected_tab = idx

    fake_sub = _FakeSubNotebook()
    fake_lab = SimpleNamespace(
        sub_notebook=fake_sub,
        refresh=lambda **kw: lab_calls.append(kw),
        start_training=lambda *_a, **_kw: train_started.__setitem__("flag", True),
    )
    fake_dash = SimpleNamespace(
        root=tmp_path,
        window=tk_root,
        executor=None,
        navigate=lambda name: nav_calls.append(name),
        laboratory=fake_lab,
    )

    panel = DataLibraryPanel(tk_root, dashboard=fake_dash, root=tmp_path)

    # Reservations tab displays R1, R2, R3, and Nov 30 uncovered interval
    res_ids = {r["id"] for r in panel.reservations_table.rows()}
    assert {"R1", "R2", "R3", "UNCOVERED (Nov 30)"} <= res_ids

    # R3 snapshot is marked blocked for development
    assert panel.datasets_table.select_row("snapshot_id", snap_r3.manifest.snapshot_id)
    assert "BLOCKED FOR DEVELOPMENT" in panel._ds_fields["protection"].cget("text")

    # Open in AI Research navigates and selects snapshot without starting training
    panel._open_selected_in_ai_research()
    assert nav_calls == ["AI Research"]
    assert fake_sub.selected_tab == 0
    assert lab_calls == [{"select_snapshot_id": snap_r3.manifest.snapshot_id}]
    assert train_started["flag"] is False


def test_observation_session_eligibility_and_conflicting_wallet_preserved(
    tmp_path: Path, tk_root: tk.Tk, monkeypatch: pytest.MonkeyPatch
) -> None:
    ensure_reservation_file(tmp_path)
    manifest = {
        "session_id": "collection_obs_test_1",
        "symbol": "EURUSD",
        "timeframe_seconds": 60,
        "requested_minutes": 30,
        "started_at_utc": "2026-12-01T16:00:00+00:00",
        "ended_at_utc": "2026-12-01T16:20:49+00:00",
        "valid_candles": 12,
        "rejected_candles": 0,
        "duplicate_boundaries": 11,
        "missing_boundaries": [],
        "integrity": "OK",
        "receipts": 1,
        "wallet_classification": "CONFLICTING_ACCOUNT_INDICATORS",
        "termination_reason": "FAILED_PermissionError",
    }
    monkeypatch.setattr(
        "iqoption_research.desktop.data_library_panel.load_observation_library",
        lambda _root: [manifest],
    )

    panel = DataLibraryPanel(tk_root, root=tmp_path)
    sess_rows = panel.sessions_table.rows()
    assert len(sess_rows) == 1
    row = sess_rows[0]
    assert row["collection_type"] == "Continuous Observation"
    assert row["integrity"] == "OK"
    # Even with integrity == OK, continuous observation is never auto-marked research-eligible
    assert row["eligible"] == "Not Established (Live)"

    assert panel.sessions_table.select_row("session_key", "obs:collection_obs_test_1")
    assert panel._sess_fields["wallet"].cget("text") == "CONFLICTING_ACCOUNT_INDICATORS"
    assert "NOT ESTABLISHED" in panel._sess_fields["eligible"].cget("text")


def test_local_dec1_and_filtered_reference_discoverable_when_present(tk_root: tk.Tk) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    if not (repo_root / "data" / "research_datasets").is_dir():
        pytest.skip("Local data/research_datasets directory not present")

    panel = DataLibraryPanel(tk_root, root=repo_root)
    rows_by_id = {r["snapshot_id"]: r for r in panel.datasets_table.rows()}

    dec1_id = "rds_eurusd_m1_20261201_180526_ec59e69ac848"
    if dec1_id in rows_by_id:
        assert rows_by_id[dec1_id]["retained"] == "1,020"
        assert panel.datasets_table.select_row("snapshot_id", dec1_id)
        assert panel.ds_partition_label.cget("text") == "No partition registered for this dataset."

    ref_id = "rds_eurusd_m1_dev_filtered_20261201"
    if ref_id in rows_by_id:
        assert rows_by_id[ref_id]["retained"] == "78,386"


def test_historical_job_metrics_gaps_ranges_and_unknown_fallbacks(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    from iqoption_research.market_data.collection_engine import (
        CollectionProgress,
        CollectionStatus,
    )

    ensure_reservation_file(tmp_path)
    panel = DataLibraryPanel(tk_root, root=tmp_path)

    verified_job = CollectionProgress(
        job_id="collect_eurusd_verified_test",
        symbol="EURUSD",
        timeframe_seconds=60,
        status=CollectionStatus.COMPLETED_VERIFIED,
        requested_from_utc="2026-12-01T00:00:00+00:00",
        requested_to_utc="2026-12-01T17:59:00+00:00",
        existing_coverage_candles=0,
        missing_intervals_count=1,
        current_interval_index=1,
        total_intervals_count=1,
        candles_collected_this_session=1020,
        duplicates_detected=0,
        conflicts_quarantined=0,
        quality_failures=0,
        last_collected_utc="2026-12-01T16:59:00+00:00",
        last_receipt_sha256="abc",
        percent_complete=100.0,
        receipt_count=3,
        completed_intervals_count=1,
        unresolved_open_bars=0,
        coverage_classification="COMPLETE",
    )
    planned_unknown_job = CollectionProgress(
        job_id="collect_eurusd_unknown_test",
        symbol="EURUSD",
        timeframe_seconds=60,
        status=CollectionStatus.PENDING,
        requested_from_utc="2026-12-02T00:00:00+00:00",
        requested_to_utc="2026-12-02T06:00:00+00:00",
        existing_coverage_candles=0,
        missing_intervals_count=2,
        current_interval_index=0,
        total_intervals_count=2,
        candles_collected_this_session=0,
        duplicates_detected=0,
        conflicts_quarantined=0,
        quality_failures=0,
        last_collected_utc=None,
        last_receipt_sha256=None,
        percent_complete=0.0,
        receipt_count=0,
        completed_intervals_count=0,
        unresolved_open_bars=0,
        coverage_classification=None,
    )

    t_start = int(datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp())
    t_end = int(datetime(2026, 12, 1, 17, 0, tzinfo=UTC).timestamp())
    panel._apply_library_state({
        "snapshots": [],
        "hist_jobs": [verified_job, planned_unknown_job],
        "hist_meta": {
            "collect_eurusd_verified_test": {
                "has_checkpoint": True,
                "actual_from_ts": t_start,
                "actual_to_ts": t_end,
                "receipt_candles": 1020,
                "receipts_on_disk": 3,
            },
            "collect_eurusd_unknown_test": {
                "has_checkpoint": False,
                "actual_from_ts": None,
                "actual_to_ts": None,
                "receipt_candles": None,
            },
        },
        "obs_sessions": [],
        "reservations": None,
        "reservation_err": None,
        "partitions_by_snapshot": {},
    })

    by_id = {r["session_id"]: r for r in panel.sessions_table.rows()}

    v = by_id["collect_eurusd_verified_test"]
    assert v["retained"] == "1,020"
    assert v["missing"] == "0"
    assert v["integrity"] == "Verified (3 receipts)"
    assert v["eligible"] == "Not Established (Snapshot Req.)"
    assert v["actual_range"] == "2026-12-01 00:00 UTC → 2026-12-01 17:00 UTC"
    assert v["requested"] == "2026-12-01 00:00 UTC → 2026-12-01 17:59 UTC"

    u = by_id["collect_eurusd_unknown_test"]
    assert u["retained"] == "Unknown"
    assert u["missing"] == "Unknown"
    assert u["actual_range"] == "Unknown"
    assert u["integrity"] == "Unknown"


def test_local_dec1_and_nov30_historical_jobs_accurate_when_present(tk_root: tk.Tk) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    if not (repo_root / "data" / "collection_checkpoints").is_dir():
        pytest.skip("Local data/collection_checkpoints directory not present")

    panel = DataLibraryPanel(tk_root, root=repo_root)
    by_id = {r["session_id"]: r for r in panel.sessions_table.rows()}

    dec1_job = "collect_eurusd_20261201_175949_792f1197"
    if dec1_job in by_id:
        assert by_id[dec1_job]["retained"] == "1,020"
        assert by_id[dec1_job]["missing"] == "0"
        assert by_id[dec1_job]["integrity"] == "Verified (3 receipts)"

    nov30_job = "collect_eurusd_20261130_165024_4fedb1f6"
    if nov30_job in by_id:
        assert by_id[nov30_job]["retained"] == "11,930"
        assert by_id[nov30_job]["missing"] == "0"
        assert by_id[nov30_job]["integrity"] == "Partial (27 receipts)"
