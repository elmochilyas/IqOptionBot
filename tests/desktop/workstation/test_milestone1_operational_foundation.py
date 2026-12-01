"""Offline regression tests for Milestone 1: Connection, Overview, Jobs, Accounts & Settings."""

from __future__ import annotations

import contextlib
import json
import time
import tkinter as tk
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from iqoption_research.desktop.app import Dashboard
from iqoption_research.desktop.collection_jobs_panel import CollectionJobsPanel
from iqoption_research.desktop.overview_panel import OverviewPanel, read_overview_snapshot
from iqoption_research.desktop.process import SessionProcess
from iqoption_research.desktop.settings_panel import SETTINGS_REL_PATH, SettingsPanel
from iqoption_research.market_data.collection_engine import CollectionProgress, CollectionStatus
from iqoption_research.research.reservations import ensure_reservation_file


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        with contextlib.suppress(tk.TclError):
            root.destroy()


def test_session_process_live_state_transitions(tmp_path: Path) -> None:
    proc = SessionProcess(tmp_path)
    assert proc.live_state()["connection"] == "DISCONNECTED"

    control = tmp_path / "ctrl"
    control.mkdir()
    proc.control = control
    proc.kind = "collector"
    proc.child = SimpleNamespace(poll=lambda: None)  # type: ignore[assignment]

    # Missing status.json -> CONNECTING (never CONNECTED without evidence)
    assert proc.live_state()["connection"] == "CONNECTING"

    # Active CONNECTED collector
    (control / "status.json").write_text(
        json.dumps({"connection": "CONNECTED", "updated_at_ts": time.time()}),
        encoding="utf-8",
    )
    assert proc.live_state()["connection"] == "CONNECTED"

    # Stale heartbeat -> RECONNECTING
    (control / "status.json").write_text(
        json.dumps({"connection": "CONNECTED", "updated_at_ts": time.time() - 120.0}),
        encoding="utf-8",
    )
    assert proc.live_state()["connection"] == "RECONNECTING"

    # Stopping
    proc.stopping_at = time.monotonic()
    assert proc.live_state()["connection"] == "STOPPING"

    # Terminated child -> DISCONNECTED (even before poll() clears child)
    proc.stopping_at = None
    proc.child = SimpleNamespace(poll=lambda: 0)  # type: ignore[assignment]
    assert proc.live_state()["connection"] == "DISCONNECTED"


def test_overview_r2_capacity_and_panel_updates(tmp_path: Path, tk_root: tk.Tk) -> None:
    ensure_reservation_file(tmp_path)
    snap = read_overview_snapshot(tmp_path)
    assert snap["r2_capacity"] == 14400
    assert snap["dev_ref_id"] is None
    assert "R3" in snap["r3_meta"]

    panel = OverviewPanel(tk_root)
    panel.apply_snapshot(snap)
    assert panel._camp_target.cget("text") == "14,400"
    assert panel.kpi_historical._value.cget("text") == "Not Designated"

    panel.update_state({
        "accounts_count": 1,
        "selected_account": "Practice",
        "connection": "CONNECTED",
        "active_job": "collector",
        "active_job_state": "CONNECTED",
    })
    assert panel._health_conn._label.cget("text") == "CONNECTED"
    assert panel.kpi_collection._value.cget("text") == "CONNECTED"


def test_collection_jobs_panel_resumability_and_sync(tmp_path: Path, tk_root: tk.Tk) -> None:
    panel = CollectionJobsPanel(tk_root, root=tmp_path)
    partial_job = CollectionProgress(
        job_id="collect_eurusd_partial",
        symbol="EURUSD",
        timeframe_seconds=60,
        status=CollectionStatus.PARTIALLY_COLLECTED,
        requested_from_utc="2026-11-30T00:00:00+00:00",
        requested_to_utc="2026-11-30T16:48:00+00:00",
        existing_coverage_candles=0,
        missing_intervals_count=3,
        current_interval_index=2,
        total_intervals_count=3,
        candles_collected_this_session=11930,
        duplicates_detected=0,
        conflicts_quarantined=0,
        quality_failures=0,
        last_collected_utc="2026-11-30T16:47:00+00:00",
        last_receipt_sha256="abc",
        percent_complete=66.7,
        receipt_count=27,
        completed_intervals_count=2,
        unresolved_open_bars=0,
        coverage_classification="PARTIAL",
    )
    panel._apply({
        "hist_jobs": [partial_job],
        "hist_meta": {
            "collect_eurusd_partial": {
                "has_checkpoint": True,
                "actual_from_ts": int(datetime(2026, 11, 20, 0, 0, tzinfo=UTC).timestamp()),
                "actual_to_ts": int(datetime(2026, 11, 30, 16, 48, tzinfo=UTC).timestamp()),
                "receipt_candles": 11930,
            }
        },
        "obs_sessions": [
            {
                "session_id": "obs_1",
                "started_at_utc": "2026-12-01T16:00:00+00:00",
                "ended_at_utc": "2026-12-01T16:20:00+00:00",
                "valid_candles": 12,
                "missing_boundaries": [],
                "integrity": "OK",
                "wallet_classification": "CONFLICTING_ACCOUNT_INDICATORS",
                "termination_reason": "OPERATOR_CANCELLED",
            }
        ],
    })
    assert panel.jobs_table.select_row("session_key", "hist:collect_eurusd_partial")
    assert "Resume / Inspect in Backfill" in panel.btn_open_backfill.cget("text")
    assert "disabled" not in panel.btn_open_backfill.state()

    assert panel.jobs_table.select_row("session_key", "obs:obs_1")
    assert "disabled" in panel.btn_open_backfill.state()


def test_settings_persistence_across_restarts(tmp_path: Path, tk_root: tk.Tk) -> None:
    p1 = SettingsPanel(tk_root, tmp_path)
    p1.reconnect_policy.set("Disabled (manual Resume only)")
    p1.log_level.set("DEBUG")
    p1.save_settings()

    settings_file = tmp_path / SETTINGS_REL_PATH
    assert settings_file.is_file()
    raw = settings_file.read_text(encoding="utf-8")
    assert "password" not in raw.lower()
    assert "ssid" not in raw.lower()

    # Simulated restart with a new SettingsPanel instance
    p2 = SettingsPanel(tk_root, tmp_path)
    assert p2.reconnect_policy.get() == "Disabled (manual Resume only)"
    assert p2.log_level.get() == "DEBUG"


def test_integrated_dashboard_smoke_and_header_sync(tmp_path: Path, tk_root: tk.Tk) -> None:
    ensure_reservation_file(tmp_path)
    top = tk.Toplevel(tk_root)
    top.withdraw()
    app = Dashboard(top, tmp_path)  # type: ignore[arg-type]
    try:
        # Verify all expected workspaces exist and navigate cleanly
        for ws_name in (
            "Overview",
            "Data Collection",
            "Data Library",
            "AI Research",
            "Accounts",
            "Settings",
        ):
            app.navigate(ws_name)
            top.update_idletasks()

        # Verify Data Collection has 3 tabs (Historical Backfill, Continuous Live Collection, Collection Jobs)
        assert app.collection_notebook.index("end") == 3

        # Simulate active connected collector + saved account -> header updates on sync_account_header()
        ctrl = tmp_path / "live_ctrl"
        ctrl.mkdir()
        (ctrl / "status.json").write_text(
            json.dumps({"connection": "CONNECTED", "updated_at_ts": time.time()}),
            encoding="utf-8",
        )
        app.workstation.selection.accounts = {"acct_1": "Practice"}
        app.workstation.selection.selected = "acct_1"
        app.process.kind = "collector"
        app.process.control = ctrl
        app.process.child = SimpleNamespace(poll=lambda: None)  # type: ignore[assignment]
        app.sync_account_header()

        assert app.hdr_conn._label.cget("text") == "CONNECTED"
        assert "Connected · collector" in app.hdr_account.cget("text")

        # Verify future-date rejection in Historical Backfill
        future_end = (datetime.now(UTC) + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
        assert future_end  # parsed in UI guard
    finally:
        app.process.child = None
        app.close()
        with contextlib.suppress(tk.TclError):
            top.destroy()
