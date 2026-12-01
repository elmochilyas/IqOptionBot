"""Overview workspace: 4-card KPI hierarchy, Fresh Data Campaign, System Health, and Recent Activity."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from typing import Any

from iqoption_research.desktop.theme import SPACING
from iqoption_research.desktop.widgets import (
    CardFrame,
    EmptyState,
    KPICard,
    ProgressPanel,
    SectionHeader,
    StatusChip,
    unknown,
)


class OverviewPanel(ttk.Frame):
    """Structured dark-theme operator overview with clear visual hierarchy."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        on_navigate: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(parent, style="TFrame", padding=SPACING["l"])
        self._on_navigate = on_navigate
        self._operations: list[tuple[str, str, str, str]] = []

        SectionHeader(
            self,
            "Overview",
            "EURUSD M1 research workstation — read-only data acquisition and offline evaluation.",
        ).pack(fill="x", pady=(0, SPACING["l"]))

        # --- 1. Four Primary KPI Cards ---------------------------------------
        kpi_row = ttk.Frame(self, style="TFrame")
        kpi_row.pack(fill="x", pady=(0, SPACING["l"]))
        for col_idx in range(4):
            kpi_row.columnconfigure(col_idx, weight=1, uniform="kpi")

        self.kpi_historical = KPICard(kpi_row, "Historical Market Data", icon="⛁", tone="info")
        self.kpi_historical.set(value="78,386", note="Cached R1 manifest (2026-11-30T16:48Z)")
        self.kpi_historical.grid(row=0, column=0, sticky="nsew", padx=(0, SPACING["s"]))

        self.kpi_collection = KPICard(kpi_row, "Collection Status", icon="◫", tone="neutral")
        self.kpi_collection.set(value="Idle", note="No active collection")
        self.kpi_collection.grid(row=0, column=1, sticky="nsew", padx=SPACING["xs"])

        self.kpi_research = KPICard(kpi_row, "Research Status", icon="◈", tone="warning")
        self.kpi_research.set(value="Not Ready", note="Predictive edge not demonstrated")
        self.kpi_research.grid(row=0, column=2, sticky="nsew", padx=SPACING["xs"])

        self.kpi_execution = KPICard(kpi_row, "Execution Status", icon="◉", tone="error")
        self.kpi_execution.set(value="Disabled", note="Genuine execution disabled (Authority NONE)")
        self.kpi_execution.grid(row=0, column=3, sticky="nsew", padx=(SPACING["s"], 0))

        # --- 2. Middle Split: Fresh Data Campaign (left) + System Health (right)
        mid = ttk.Frame(self, style="TFrame")
        mid.pack(fill="x", pady=(0, SPACING["l"]))
        mid.columnconfigure(0, weight=3)
        mid.columnconfigure(1, weight=2)

        # Fresh Data Campaign Card
        campaign_card = CardFrame(mid, padding=SPACING["card"])
        campaign_card.grid(row=0, column=0, sticky="nsew", padx=(0, SPACING["s"]))
        cb = campaign_card.body

        camp_hdr = ttk.Frame(cb, style="Surface.TFrame")
        camp_hdr.pack(fill="x", pady=(0, SPACING["s"]))
        ttk.Label(camp_hdr, text="Fresh Data Campaign (R2)", style="Heading.TLabel").pack(
            side="left"
        )
        StatusChip(camp_hdr, "20,000-30,000 Target", state="info").pack(side="right")

        ttk.Label(
            cb,
            text="Purpose: Acquire additional provenance-eligible EURUSD M1 candles (2026-12-01 → 2026-12-14) for development.",
            style="SurfaceSecondary.TLabel",
            wraplength=620,
        ).pack(anchor="w", pady=(0, SPACING["m"]))

        stats_row = ttk.Frame(cb, style="Surface.TFrame")
        stats_row.pack(fill="x", pady=(0, SPACING["m"]))
        for i in range(3):
            stats_row.columnconfigure(i, weight=1)

        self._camp_eligible = self._stat_cell(stats_row, 0, "Verified Eligible", "0")
        self._camp_target = self._stat_cell(stats_row, 1, "Campaign Target", "25,000")
        self._camp_latest = self._stat_cell(
            stats_row, 2, "Latest Verified Candle", "2026-11-30T16:48:00Z"
        )

        self.campaign_progress = ProgressPanel(cb)
        self.campaign_progress.configure(style="Surface.TFrame")
        for child in self.campaign_progress.winfo_children():
            if isinstance(child, ttk.Label):
                child.configure(style="SurfaceSecondary.TLabel")
        self.campaign_progress.set("0 / 25,000 new eligible candles (0.0%)", 0.0)
        self.campaign_progress.pack(fill="x", pady=(0, SPACING["m"]))

        camp_actions = ttk.Frame(cb, style="Surface.TFrame")
        camp_actions.pack(fill="x")
        if on_navigate is not None:
            ttk.Button(
                camp_actions,
                text="Open Data Collection",
                style="Primary.TButton",
                command=lambda: on_navigate("Data Collection"),
            ).pack(side="left", padx=(0, SPACING["s"]))
            ttk.Button(
                camp_actions,
                text="View Data Library",
                command=lambda: on_navigate("Data Library"),
            ).pack(side="left")

        # System Health Card
        health_card = CardFrame(mid, padding=SPACING["card"])
        health_card.grid(row=0, column=1, sticky="nsew", padx=(SPACING["xs"], 0))
        hb = health_card.body

        ttk.Label(hb, text="System Health", style="Heading.TLabel").pack(
            anchor="w", pady=(0, SPACING["m"])
        )

        self._health_accounts = self._health_row(hb, "Account Availability", "Checking…", "neutral")
        self._health_integrity = self._health_row(
            hb, "Dataset Integrity", "Cached Manifest", "info"
        )
        self._health_collector = self._health_row(
            hb, "Collection Service", "Ready (Offline)", "neutral"
        )
        self._health_protection = self._health_row(
            hb, "Research Protection", "R3 Confirmatory Locked", "success"
        )

        # --- 3. Recent Activity (Compact Empty State or Actual Operations) ----
        activity_card = CardFrame(self, padding=SPACING["card"])
        activity_card.pack(fill="both", expand=True)
        ab = activity_card.body

        act_hdr = ttk.Frame(ab, style="Surface.TFrame")
        act_hdr.pack(fill="x", pady=(0, SPACING["s"]))
        ttk.Label(act_hdr, text="Recent Activity", style="Heading.TLabel").pack(side="left")

        self._act_container = ttk.Frame(ab, style="Surface.TFrame")
        self._act_container.pack(fill="both", expand=True)

        self._empty_activity = EmptyState(
            self._act_container,
            "No recent operations",
            "Start a historical backfill or continuous live collection job to record activity here.",
        )
        self._empty_activity.pack(fill="both", expand=True)

        cols = ("time", "subsystem", "action", "status")
        self.ops_tree = ttk.Treeview(self._act_container, columns=cols, show="headings", height=5)
        for col, heading, width in (
            ("time", "UTC Time", 170),
            ("subsystem", "Subsystem", 140),
            ("action", "Operation", 380),
            ("status", "Status", 140),
        ):
            self.ops_tree.heading(col, text=heading)
            self.ops_tree.column(col, width=width, anchor="w")

    @staticmethod
    def _stat_cell(parent: ttk.Frame, col: int, label: str, value: str) -> ttk.Label:
        cell = ttk.Frame(parent, style="Surface.TFrame")
        cell.grid(row=0, column=col, sticky="w", padx=(0, SPACING["m"]))
        ttk.Label(cell, text=label, style="SurfaceSecondary.TLabel").pack(anchor="w")
        val_lbl = ttk.Label(cell, text=value, style="Surface.TLabel")
        val_lbl.pack(anchor="w", pady=(2, 0))
        return val_lbl

    @staticmethod
    def _health_row(parent: ttk.Frame, label: str, value: str, state: str) -> StatusChip:
        row = ttk.Frame(parent, style="Surface.TFrame")
        row.pack(fill="x", pady=SPACING["xs"])
        ttk.Label(row, text=label, style="Surface.TLabel").pack(side="left")
        chip = StatusChip(row, value, state=state)
        chip.pack(side="right")
        return chip

    def update_state(self, state: dict[str, Any]) -> None:
        """Update overview cards from actual backend state without fabricating values."""
        if "historical_count" in state:
            cnt = unknown(state["historical_count"])
            ds = state.get("historical_dataset", "rds_eurusd_m1_dev_filtered_20261201")
            self.kpi_historical.set(value=cnt, note=f"Dataset: {ds}")
        if "latest_candle" in state:
            self._camp_latest.configure(text=unknown(state["latest_candle"]))
        if "new_eligible" in state:
            val = state["new_eligible"]
            self._camp_eligible.configure(text=unknown(val))
            if isinstance(val, int):
                pct = min(100.0, (val / 25000.0) * 100.0)
                self.campaign_progress.set(
                    f"{val:,} / 25,000 new eligible candles ({pct:.1f}%)", pct
                )
        if "integrity" in state:
            val = unknown(state["integrity"])
            tone = "success" if val == "Verified" else ("warning" if val == "Degraded" else "info")
            self._health_integrity.set(val, state=tone)
        if "accounts_count" in state:
            cnt = state["accounts_count"]
            if isinstance(cnt, int):
                self._health_accounts.set(
                    f"{cnt} Saved" if cnt > 0 else "None Saved",
                    state="success" if cnt > 0 else "warning",
                )
            else:
                self._health_accounts.set(unknown(cnt), state="neutral")
        if "active_job" in state:
            job = state["active_job"]
            job_state = str(state.get("active_job_state", "Idle"))
            if job in (None, "None"):
                self.kpi_collection.set(value="Idle", note="No active collection", tone="neutral")
                self._health_collector.set("Ready (Offline)", state="neutral")
            else:
                self.kpi_collection.set(value=job_state, note=f"Job: {job}", tone="info")
                self._health_collector.set(job_state, state="info")

    def add_operation(self, utc_time: str, subsystem: str, action: str, status: str) -> None:
        if not self._operations:
            self._empty_activity.pack_forget()
            self.ops_tree.pack(fill="both", expand=True)
        self._operations.insert(0, (utc_time, subsystem, action, status))
        self.ops_tree.insert("", 0, values=(utc_time, subsystem, action, status))
        children = self.ops_tree.get_children()
        if len(children) > 50:
            self.ops_tree.delete(children[-1])
