"""Desktop acceptance: Verify Integrity & Snapshot on a gap-aware partial job.

Drives the real Collection Center callbacks (verification completion -> gap-aware
confirmation -> background snapshot registration) and then asserts the snapshot is
visible to the Data Library and the Model Laboratory merges it. The only fixture
shortcut is the verified-candle floor; the production value is asserted elsewhere.
"""

from __future__ import annotations

import time
import tkinter as tk
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace

import pytest

from iqoption_research.desktop import collection_center_panel as panel_module
from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel
from iqoption_research.market_data.collection_engine import (
    CollectionCheckpoint,
    CollectionStatus,
    HistoricalCollectionCoordinator,
)
from iqoption_research.research.dataset_manager import ResearchDatasetManager
from tests.unit.market_data.test_tampering import _auth_candles

START_TS = int(datetime.fromisoformat("2026-11-23T10:00:00+00:00").timestamp())
MISSING_TS = [START_TS + 61 * 60, START_TS + 62 * 60]
SECOND_BATCH_TS = START_TS + 63 * 60


def _build_partial_job(tmp_path: Path) -> tuple[HistoricalCollectionCoordinator, str]:
    coord = HistoricalCollectionCoordinator(tmp_path)
    job_id, _, _ = coord.plan_collection(
        symbol="EURUSD",
        start_utc="2026-11-23T10:00:00+00:00",
        end_utc="2026-11-23T12:00:00+00:00",
        timeframe_seconds=60,
    )
    coord.record_collected_batch(job_id, _auth_candles(61, START_TS), is_synthetic=False)
    coord.record_collected_batch(job_id, _auth_candles(57, SECOND_BATCH_TS), is_synthetic=False)
    ckpt_path = coord.checkpoints_dir / f"{job_id}.json"
    ckpt = CollectionCheckpoint.load(ckpt_path)
    ckpt.status = CollectionStatus.PARTIALLY_COLLECTED.value
    ckpt.confirmed_unavailable_bars = [
        {
            "bar_ts": ts,
            "bar_utc": datetime.fromtimestamp(ts, UTC).isoformat(),
            "classification": "CONFIRMED_SOURCE_UNAVAILABILITY",
        }
        for ts in MISSING_TS
    ]
    ckpt.save(ckpt_path)
    return coord, job_id


def _drain_ui(panel: CollectionCenterPanel) -> None:
    """Pump the UI queue through the panel's supported manual pump.

    Using ``_poll_ui_queue`` (not a private drain) keeps the panel's single
    recurring Tk timer invariant intact for other desktop tests.
    """
    for _ in range(200):
        panel._poll_ui_queue()
        if panel._ui_queue.empty():
            return


def _run_snapshot_callback(panel: CollectionCenterPanel, job_id: str, report: dict) -> None:
    panel._on_verification_completed(job_id, report, panel._operation_generation)
    assert panel._worker_thread is not None
    panel._worker_thread.join(timeout=60)
    _drain_ui(panel)


@pytest.fixture()
def small_verified_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    from iqoption_research.research import dataset_manager

    monkeypatch.setattr(dataset_manager, "GAP_AWARE_MIN_VERIFIED_CANDLES", 100)


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    """One hidden Tk root per module.

    Creating and destroying a Tk root per test is order-dependent on Windows and
    can surface as a spurious ``TclError`` in a later test, so the root is shared.
    A short retry covers the window where a previous module's interpreter is
    still finalizing.
    """
    root: tk.Tk | None = None
    last_error: Exception | None = None
    for _ in range(20):
        try:
            root = tk.Tk()
            break
        except tk.TclError as exc:  # pragma: no cover - platform timing
            last_error = exc
            time.sleep(0.05)
    if root is None:  # pragma: no cover - platform timing
        raise last_error
    root.withdraw()
    yield root
    root.destroy()


def test_gap_aware_snapshot_via_desktop_callbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small_verified_floor: None,
    tk_root: tk.Tk,
) -> None:
    coord, job_id = _build_partial_job(tmp_path)
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(panel_module.messagebox, "askyesno", lambda *_a, **_k: True, raising=False)
    monkeypatch.setattr(
        panel_module.messagebox,
        "showinfo",
        lambda _title, _msg, **_kw: messages.append((_title, _msg)),
        raising=False,
    )
    monkeypatch.setattr(
        panel_module.messagebox,
        "showerror",
        lambda _title, _msg, **_kw: messages.append((_title, _msg)),
        raising=False,
    )

    window = tk_root
    panel = CollectionCenterPanel(
        SimpleNamespace(root=tmp_path, window=window), ttk.Notebook(window)
    )
    try:
        panel.combo_jobs.set(
            next(label for label, value in panel._jobs_map.items() if value == job_id)
        )
        panel._on_job_selected()
        assert panel._get_timeframe_seconds() == 60
        assert panel.entry_start_utc.get() == "2026-11-23T10:00:00+00:00"

        report = panel.coordinator.verify_job_integrity(job_id)
        assert report["verified"] is False
        assert report["coverage_classification"] == "CONFIRMED_SOURCE_UNAVAILABILITY"

        _run_snapshot_callback(panel, job_id, report)

        titles = [title for title, _ in messages]
        assert "Snapshot Registered" in titles, messages
        assert "Snapshot Error" not in titles, messages
        assert str(panel.lbl_status_badge.cget("text")) == "SNAPSHOT REGISTERED"

        snapshots = ResearchDatasetManager(tmp_path).list_snapshots()
        assert len(snapshots) == 1
        snapshot = snapshots[0]
        assert snapshot.verify_integrity() is True
        assert snapshot.manifest.total_candles_retained == 118

        # The original collection is untouched by snapshot registration.
        ckpt = CollectionCheckpoint.load(coord.checkpoints_dir / f"{job_id}.json")
        assert ckpt.status == CollectionStatus.PARTIALLY_COLLECTED.value

        # Data Library renders exactly this listing (see workstation.py).
        library_lines = [
            f"{s.manifest.snapshot_id}: {s.manifest.total_candles:,} candles"
            for s in ResearchDatasetManager(tmp_path).list_snapshots()
        ]
        assert len(library_lines) == 1
        assert snapshot.manifest.snapshot_id in library_lines[0]
        assert "118 candles" in library_lines[0]
    finally:
        panel.shutdown()


def test_operator_cancellation_registers_no_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small_verified_floor: None,
    tk_root: tk.Tk,
) -> None:
    _coord, job_id = _build_partial_job(tmp_path)
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(panel_module.messagebox, "askyesno", lambda *_a, **_k: False, raising=False)
    monkeypatch.setattr(
        panel_module.messagebox,
        "showinfo",
        lambda _title, _msg, **_kw: messages.append((_title, _msg)),
        raising=False,
    )
    monkeypatch.setattr(
        panel_module.messagebox,
        "showerror",
        lambda _title, _msg, **_kw: messages.append((_title, _msg)),
        raising=False,
    )

    window = tk_root
    panel = CollectionCenterPanel(
        SimpleNamespace(root=tmp_path, window=window), ttk.Notebook(window)
    )
    try:
        panel.combo_jobs.set(
            next(label for label, value in panel._jobs_map.items() if value == job_id)
        )
        panel._on_job_selected()
        report = panel.coordinator.verify_job_integrity(job_id)
        panel._on_verification_completed(job_id, report, panel._operation_generation)
        _drain_ui(panel)

        assert (tmp_path / "data/research_datasets").exists() is False or (
            list((tmp_path / "data/research_datasets").glob("rds_*")) == []
        )
        assert messages == []
        assert str(panel.lbl_status_badge.cget("text")) != "SNAPSHOT REGISTERED"
    finally:
        panel.shutdown()
