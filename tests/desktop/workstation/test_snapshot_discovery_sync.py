"""Regressions for newly registered snapshot discovery and Existing Jobs sync."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Iterator
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel
from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel
from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import DiscoveredSource, ResearchDatasetManager
from iqoption_research.research.reservations import ensure_reservation_file


def _make_dec1_candles(count: int = 12) -> list[Candle]:
    start_ts = int(datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp())
    return [
        Candle(
            symbol="EURUSD",
            active_id=1,
            size=CandleSize(60),
            from_ts=start_ts + i * 60,
            to_ts=start_ts + (i + 1) * 60,
            at_ts=start_ts + (i + 1) * 60,
            open=1.1000,
            high=1.1005,
            low=1.0995,
            close=1.1002,
            bid=1.1001,
            ask=1.1003,
            volume=10,
        )
        for i in range(count)
    ]


class _FakeExecutor:
    def submit(self, _fn: Any, *_args: Any, **_kwargs: Any) -> Future[Any]:
        fut: Future[Any] = Future()
        return fut


@pytest.fixture()
def tk_root() -> Iterator[tk.Tk]:
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


def test_small_registered_snapshot_is_immediately_discoverable_in_laboratory(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    ensure_reservation_file(tmp_path)
    mgr = ResearchDatasetManager(tmp_path)
    candles = _make_dec1_candles(12)
    base_dir = tmp_path / "data" / "datasets"
    cat = DatasetCatalog(base_dir / "catalog.db")
    res = write_candles_parquet(candles, base_dir, source="iqoption", catalog=cat)
    parquet_path = next(base_dir.rglob("*.parquet"))
    import hashlib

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
    snap = mgr.prepare_dataset([src], snapshot_id="rds_small_dec1_test")

    nb = ttk.Notebook(tk_root)
    dash = SimpleNamespace(
        root=tmp_path,
        window=tk_root,
        executor=_FakeExecutor(),
        degraded_panels=set(),
    )
    panel = ModelLaboratoryPanel(dash, nb)
    panel.refresh(select_snapshot_id=snap.manifest.snapshot_id)

    values = list(panel.snapshot_combo["values"])
    assert snap.manifest.snapshot_id in values
    assert panel.snapshot_combo.get() == snap.manifest.snapshot_id
    detail = panel.dataset_detail_text.get("1.0", "end")
    assert "Registered:          YES" in detail
    assert "Integrity Status:    VERIFIED" in detail
    assert "INSUFFICIENT FOR STANDALONE TRAINING" in detail


def test_refresh_jobs_updates_combo_to_newly_selected_job(tmp_path: Path, tk_root: tk.Tk) -> None:
    nb = ttk.Notebook(tk_root)
    dash = SimpleNamespace(
        root=tmp_path,
        window=tk_root,
        executor=_FakeExecutor(),
    )
    panel = CollectionCenterPanel(dash, nb)
    t0 = int(datetime(2026, 11, 30, 10, 0, tzinfo=UTC).timestamp())
    t1 = int(datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp())
    old_id, _, _ = panel.coordinator.plan_collection(
        symbol="EURUSD",
        start_utc=datetime.fromtimestamp(t0, UTC).isoformat(),
        end_utc=datetime.fromtimestamp(t0 + 600, UTC).isoformat(),
        timeframe_seconds=60,
    )
    new_id, _, _ = panel.coordinator.plan_collection(
        symbol="EURUSD",
        start_utc=datetime.fromtimestamp(t1, UTC).isoformat(),
        end_utc=datetime.fromtimestamp(t1 + 600, UTC).isoformat(),
        timeframe_seconds=60,
    )
    panel.current_job_id = old_id
    panel._refresh_jobs(select_job_id=old_id)
    assert old_id in panel.combo_jobs.get()

    panel.current_job_id = new_id
    panel._refresh_jobs(select_job_id=new_id)
    assert new_id in panel.combo_jobs.get()
    panel.shutdown()


def test_local_dec1_snapshot_is_discoverable_when_present() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    target = "rds_eurusd_m1_20261201_180526_ec59e69ac848"
    if not (repo_root / "data" / "research_datasets" / target / "manifest.json").is_file():
        return
    mgr = ResearchDatasetManager(repo_root)
    snaps = {s.manifest.snapshot_id: s for s in mgr.list_snapshots()}
    assert target in snaps
    snap = snaps[target]
    assert snap.manifest.total_candles == 1020
    assert snap.verify_integrity() is True
    assert mgr.snapshot_is_genuine(snap) is True
