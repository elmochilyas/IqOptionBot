"""Selected job configuration and receipt-derived coverage in the existing Tk panel."""

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace

from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel
from iqoption_research.market_data.collection_engine import (
    CollectionCheckpoint,
    HistoricalCollectionCoordinator,
)


def test_selected_job_does_not_replace_collection_parameters(tmp_path: Path) -> None:
    coord = HistoricalCollectionCoordinator(tmp_path)
    job, _, _ = coord.plan_collection(
        symbol="EURUSD",
        start_utc="2026-11-23T10:00:00Z",
        end_utc="2026-11-23T10:05:00Z",
        timeframe_seconds=60,
    )
    path = coord.checkpoints_dir / f"{job}.json"
    checkpoint = CollectionCheckpoint.load(path)
    checkpoint.status = "PARTIALLY_COLLECTED"
    checkpoint.current_interval_index = 1
    checkpoint.account_id = "account_b"
    checkpoint.save(path)
    window = tk.Tk()
    window.withdraw()
    panel = CollectionCenterPanel(
        SimpleNamespace(root=tmp_path, window=window), ttk.Notebook(window)
    )
    try:
        panel._accounts_map = {"Account A": "account_a", "Account B": "account_b"}
        panel.combo_account.set("Account A")
        panel.combo_timeframe.set("300 (M5 - 5 Minutes)")
        panel.combo_jobs.set(
            next(label for label, value in panel._jobs_map.items() if value == job)
        )
        panel._last_verification_report = {"job_id": "different_job"}
        panel.combo_symbol.set("EURUSD_OP")
        panel.entry_start_utc.delete(0, "end")
        panel.entry_start_utc.insert(0, "2026-11-25T10:00:00+00:00")
        panel.entry_end_utc.delete(0, "end")
        panel.entry_end_utc.insert(0, "2026-11-25T11:00:00+00:00")
        panel._on_job_selected()
        assert panel._get_timeframe_seconds() == 300
        assert panel.combo_symbol.get() == "EURUSD_OP"
        assert panel.combo_account.get() == "Account A"
        assert panel.entry_start_utc.get() == "2026-11-25T10:00:00+00:00"
        assert panel.entry_end_utc.get() == "2026-11-25T11:00:00+00:00"
        assert panel.lbl_intervals.cget("text") == "1 / 1"
        assert str(panel.btn_resume.cget("state")) == "normal"
        assert str(panel.btn_start.cget("state")) == "disabled"
        assert panel._last_verification_report is None
        assert str(panel.btn_export_report.cget("state")) == "disabled"
    finally:
        panel.shutdown()
        window.destroy()


def test_s5_timeframe_is_not_interpreted_as_m1(tmp_path: Path) -> None:
    window = tk.Tk()
    window.withdraw()
    panel = CollectionCenterPanel(
        SimpleNamespace(root=tmp_path, window=window), ttk.Notebook(window)
    )
    try:
        panel.combo_timeframe.set("5 (S5 - 5 Seconds)")
        assert panel._get_timeframe_seconds() == 5
        panel.combo_timeframe.set("60 (M1 - 1 Minute)")
        assert panel._get_timeframe_seconds() == 60
    finally:
        panel.shutdown()
        window.destroy()
