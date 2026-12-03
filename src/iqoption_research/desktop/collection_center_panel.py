"""Desktop Collection Center panel for operator-governed market data acquisition (Phase 44).

Enforces strict operator safety, verifiable coverage, and non-blocking background collection:
1. Saved account selector from secure Windows credential vault.
2. Symbol selector with explicit Regular vs OTC instrument indicator.
3. Base timeframe selection (default 60s).
4. Explicit UTC date/time range selection with synchronized Casablanca local time (UTC+1).
5. Quick presets (30, 90, 180, 365 days).
6. Real-time operational metrics: cursor, unique retained, duplicates, conflicts, receipts, connection state.
7. Operator controls: Start, Stop/Pause, Resume, Verify & Snapshot.
8. Background worker thread updating UI via thread-safe window.after().
"""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import threading
import time
import tkinter as tk
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING, Any

from iqoption_research.market_data.collection_engine import (
    CollectionCheckpoint,
    CollectionProgress,
    CollectionStatus,
    HistoricalCollectionCoordinator,
)
from iqoption_research.market_data.instruments import InstrumentRegistry
from iqoption_research.market_data.sessions import (
    format_casablanca_display,
    get_market_schedule,
    parse_explicit_utc_datetime,
)
from iqoption_research.research.dataset_manager import (
    ResearchDatasetManager,
    gap_aware_development_eligible,
)

if TYPE_CHECKING:
    from iqoption_research.desktop.app import Dashboard

logger = logging.getLogger(__name__)

UNVERIFIED_OTC_MESSAGE = (
    "OTC schedule unverified; verified collection/snapshot is disabled for this instrument."
)

# ``_set_controls_state`` receives a UI state label, which is not always an
# operation identity. Only a named operation may hold the single operator slot;
# an idle label must normalize to ``None``. Storing the literal "idle" left a
# non-None placeholder that every busy guard reported as "(idle) still running",
# which blocked Depth Probes -> Multi-Asset Backfill and every later action.
IDLE_STATE_LABELS = frozenset({"", "idle", "none", "null"})


class _ResponsiveControlRow(ttk.Frame):
    """Place operator controls in rows that wrap to the width of their pane.

    The Collection Center left pane is about 40% of a split window, so fixed
    side-by-side packing clipped the longer controls (Run Multi-Asset Backfill,
    5s Depth Probes, Observe Live Candle Updates) at 1366x768. This row measures
    each control and starts a new line whenever the next control would not
    fit, so every essential control stays reachable without resizing a pane.
    """

    def __init__(self, parent: tk.Misc, *, padx: int = 4, pady: int = 2) -> None:
        super().__init__(parent)
        self._items: list[tk.Widget] = []
        self._padx = padx
        self._pady = pady
        self._available = 0
        self._laid_out: tuple[int, tuple[int, ...]] | None = None
        # The row must never request the unwrapped single-line width: a wide
        # request would freeze the grid column and let the canvas clip it. Its
        # size is therefore managed explicitly from the arranged rows.
        self.grid_propagate(False)
        self.configure(width=1, height=1)
        self.bind("<Configure>", self._on_configure, add="+")

    def add(self, widget: tk.Widget) -> tk.Widget:
        """Register a control and place it at the current pane width."""
        self._items.append(widget)
        self._arrange(self._available)
        return widget

    def _on_configure(self, event: Any) -> None:
        self._available = int(event.width)
        self._arrange(self._available)

    def _arrange(self, available: int) -> None:
        if not self._items:
            return
        widths = [max(widget.winfo_reqwidth(), 1) for widget in self._items]
        heights = [max(widget.winfo_reqheight(), 1) for widget in self._items]
        # A brand-new row has no allocated width yet. Laying out one control per
        # line keeps the row from ever requesting the unwrapped single-line
        # width that a narrow pane used to clip.
        if available <= 1:
            available = max(widths) + 2 * self._padx
        rows: list[list[int]] = []
        row: list[int] = []
        used = 0
        for index, width in enumerate(widths):
            span = width + 2 * self._padx
            if row and used + span > available:
                rows.append(row)
                row = []
                used = 0
            row.append(index)
            used += span
        if row:
            rows.append(row)
        signature = (available, tuple(len(entry) for entry in rows))
        if signature == self._laid_out:
            return
        self._laid_out = signature
        # Controls are positioned explicitly so a wide control on one line can
        # never widen a shared grid column and push a later line off the pane.
        y = 0
        for entries in rows:
            line_height = max(heights[index] for index in entries)
            x = 0
            for index in entries:
                self._items[index].place(
                    x=x + self._padx,
                    y=y + self._pady,
                    width=widths[index],
                    height=heights[index],
                )
                x += widths[index] + 2 * self._padx
            y += line_height + 2 * self._pady
        # The width request stays minimal: the weighted grid column (or pack
        # fill="x") owns the real width, so the row can always shrink to fit.
        self.configure(width=1, height=max(y, 1))


class CollectionCenterPanel:
    """Dedicated Desktop Collection Center tab inside Research Workstation V2."""

    btn_plan: ttk.Button
    btn_start: ttk.Button
    btn_stop: ttk.Button
    btn_resume: ttk.Button
    btn_verify: ttk.Button
    btn_export_report: ttk.Button
    lbl_job_id: ttk.Label
    lbl_cursor: ttk.Label
    lbl_range_req: ttk.Label
    lbl_candles: ttk.Label
    lbl_duplicates: ttk.Label
    lbl_conflicts: ttk.Label
    lbl_intervals: ttk.Label
    lbl_receipts: ttk.Label

    def __init__(self, dashboard: Dashboard, notebook: ttk.Notebook) -> None:
        self.dashboard = dashboard
        self.root = dashboard.root
        self.coordinator = HistoricalCollectionCoordinator(self.root)
        self.dataset_manager = ResearchDatasetManager(self.root)

        self.current_job_id: str | None = None
        self._cancel_requested = False
        self._worker_thread: threading.Thread | None = None
        self._collection_start_time: float | None = None
        self._active_operation: str | None = None
        self._verify_cancel_requested = False
        self._last_verification_report: dict[str, Any] | None = None
        self._op_start_time: float | None = None
        self._accounts_map: dict[str, str] = {}
        self._jobs_map: dict[str, str] = {}
        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._ui_poll_pending = False
        self._ui_poll_after_id: str | None = None
        # Every background operation carries a generation token. Results from a
        # superseded generation or a job other than the selected one are discarded.
        self._operation_generation = 0
        self._plan_request: tuple[str, str, str, int] | None = None
        self._plan_base_job_id: str | None = None
        self._pending_start_after_plan = False
        # True only while the active operation owns the selected collection job,
        # so Stop never cancels an unrelated job during a diagnostic probe.
        self._operation_cancels_job = False

        # Main frame
        self.frame = ttk.Frame(notebook, padding=12)
        notebook.add(self.frame, text="Collection Center")

        # Top Header & Safety Invariants
        header = ttk.Frame(self.frame)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(
            header,
            text="Operational Market Data Collection Center · Phase 44",
            font=("Segoe UI", 13, "bold"),
            foreground="#17324d",
        ).pack(anchor="w")

        ttk.Label(
            header,
            text=(
                "READ-ONLY MARKET DATA COLLECTION ONLY    |    ZERO TRADING EXECUTION    |    "
                "NO WALLET MUTATIONS    |    FAIL-CLOSED GOVERNANCE"
            ),
            font=("Segoe UI", 9, "bold"),
            foreground="#9c3414",
        ).pack(anchor="w", pady=(2, 4))

        # Main layout: Split into Left (Configuration & Controls) and Right (Operational Status & Log)
        paned = ttk.PanedWindow(self.frame, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left_pane = ttk.Frame(paned, padding=8)
        right_pane = ttk.Frame(paned, padding=8)
        paned.add(left_pane, weight=2)
        paned.add(right_pane, weight=3)

        # Reserve the controls before allocating remaining height to parameters.
        self._build_controls_ui(left_pane)
        config_host = ttk.Frame(left_pane)
        config_host.pack(fill="both", expand=True)
        canvas = tk.Canvas(config_host, highlightthickness=0, width=1, height=1)
        scrollbar = ttk.Scrollbar(config_host, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        config_content = ttk.Frame(canvas)
        content_id = canvas.create_window((0, 0), window=config_content, anchor="nw")
        config_content.bind(
            "<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.bind(
            "<Configure>", lambda event: canvas.itemconfigure(content_id, width=event.width)
        )
        self._build_config_ui(config_content)
        self._build_status_ui(right_pane)

        # Refresh accounts, jobs, and initialize dates
        self._refresh_accounts()
        self._refresh_jobs()
        self._apply_preset(30)
        self._schedule_ui_poll()

    def _dispatch_to_ui(self, callback: Callable[[], None]) -> None:
        """Thread-safe dispatch of a callback to the main Tkinter thread."""
        self._ui_queue.put(callback)

    def _log_backfill_progress(self, symbol: str, progress: Any) -> None:
        self._dispatch_to_ui(
            lambda: self._log(
                f"[{symbol}] pages={getattr(progress, 'pages_fetched', 0)} "
                f"candles={getattr(progress, 'candles_collected', 0)}"
            )
        )

    def _log_probe_progress(self, symbol: int, timeframe: int, message: str) -> None:
        self._dispatch_to_ui(lambda: self._log(f"  [{symbol}/{timeframe}] {message}"))

    def _dispatch_live_status(self, status: Any) -> None:
        self._dispatch_to_ui(lambda: self._apply_live_status(status))

    def _schedule_ui_poll(self) -> None:
        """Keep exactly one recurring UI poll scheduled on the Tk main thread."""
        if self._ui_poll_pending or self._ui_poll_after_id is not None:
            return
        with contextlib.suppress(Exception):
            if self.dashboard.window.winfo_exists():
                self._ui_poll_pending = True
                self._ui_poll_after_id = self.dashboard.window.after(20, self._scheduled_poll)

    def _scheduled_poll(self) -> None:
        """Tk callback wrapper that owns the recurring poll timer."""
        self._ui_poll_after_id = None
        self._ui_poll_pending = False
        self._poll_ui_queue()
        self._schedule_ui_poll()

    def shutdown(self) -> None:
        """Cancel pending UI callbacks before the Tk window is destroyed."""
        self._ui_poll_pending = True
        if self._ui_poll_after_id is not None:
            with contextlib.suppress(Exception):
                self.dashboard.window.after_cancel(self._ui_poll_after_id)
            self._ui_poll_after_id = None
        while not self._ui_queue.empty():
            with contextlib.suppress(queue.Empty):
                self._ui_queue.get_nowait()

    def _poll_ui_queue(self) -> None:
        """Drain queued UI callbacks strictly on the main thread."""
        # Manual pumps may call this directly. They must not disturb the one
        # recurring Tk timer owned by ``_scheduled_poll``; otherwise every pump
        # would leave another stale ``after`` callback queued for a dead widget.
        while not self._ui_queue.empty():
            try:
                cb = self._ui_queue.get_nowait()
                cb()
            except queue.Empty:
                break
            except Exception as exc:
                logger.exception("Error executing queued UI callback: %s", exc)

    def _next_operation_generation(self) -> int:
        """Invalidate callbacks from every previously started background operation."""
        self._operation_generation += 1
        return self._operation_generation

    def _is_current_worker_result(self, generation: int, job_id: str | None) -> bool:
        """Reject stale worker results before they can mutate the visible job."""
        if generation != self._operation_generation:
            logger.debug("Discarding stale worker result from generation %s", generation)
            return False
        if job_id is not None and job_id != self.current_job_id:
            logger.debug(
                "Discarding worker result for job %s; selected job is %s",
                job_id,
                self.current_job_id,
            )
            return False
        return True

    def _reject_if_busy(self) -> bool:
        """True when another operation owns the slot; warns the operator once."""
        if self._active_operation is None:
            return False
        messagebox.showwarning(
            "Operation in Progress",
            f"An operation ({self._active_operation}) is currently in progress. Please wait.",
        )
        return True

    @property
    def operation_active(self) -> bool:
        """Whether a collection-center worker currently owns its operation slot."""
        return self._active_operation is not None

    def _begin_operation(self, operation: str, *, cancel_job_on_stop: bool = False) -> int | None:
        """Reserve the single operator slot and return its generation token.

        Returns ``None`` while a genuine operation is still running, so callers
        must not start their worker. Discovery, bounded probes, collection,
        verification and snapshot registration all own the slot through this one
        entry point instead of each button managing busy state by itself.
        """
        if self._reject_if_busy():
            return None
        generation = self._next_operation_generation()
        self._operation_cancels_job = cancel_job_on_stop
        self._set_controls_state(operation)
        return generation

    def _finish_operation(self, generation: int | None = None) -> bool:
        """Release the slot once, and only for the generation that owns it.

        A completion from a superseded generation must never free the slot of
        the operation that replaced it, so genuine concurrency stays blocked.
        """
        if generation is not None and generation != self._operation_generation:
            logger.debug(
                "Ignoring completion of superseded operation generation %s (current %s)",
                generation,
                self._operation_generation,
            )
            return False
        self._operation_cancels_job = False
        self._set_controls_state(None)
        return True

    def _build_config_ui(self, parent: ttk.Frame) -> None:
        cfg_frame = ttk.LabelFrame(parent, text="Collection Parameters", padding=10)
        cfg_frame.pack(fill="x", pady=(0, 8))
        # Give the control column the leftover width so the responsive rows can
        # re-wrap instead of letting the canvas clip the long buttons.
        cfg_frame.columnconfigure(1, weight=1)

        # 1. Saved Account Selector
        ttk.Label(cfg_frame, text="Broker Account (Vault):").grid(
            row=0, column=0, sticky="w", pady=4
        )
        self.combo_account = ttk.Combobox(cfg_frame, state="readonly", width=36)
        self.combo_account.grid(row=0, column=1, sticky="ew", pady=4, padx=4)

        # 2. Symbol & Instrument Type
        ttk.Label(cfg_frame, text="Symbol / Asset:").grid(row=1, column=0, sticky="w", pady=4)
        sym_frame = ttk.Frame(cfg_frame)
        sym_frame.grid(row=1, column=1, sticky="ew", pady=4, padx=4)

        self.combo_symbol = ttk.Combobox(
            sym_frame,
            values=[
                "EURUSD",
                "EURUSD_OP",
                "GBPUSD_OP",
                "USDJPY_OP",
                "EURGBP_OP",
                "EURUSD-OTC",
                "GBPUSD-OTC",
            ],
            state="readonly",
            width=14,
        )
        self.combo_symbol.set("EURUSD")
        self.combo_symbol.pack(side="left")
        self.combo_symbol.bind("<<ComboboxSelected>>", self._on_symbol_changed)

        self.lbl_instrument_type = ttk.Label(
            sym_frame,
            text="[Regular Forex - Interbank Schedule]",
            foreground="#1e6b20",
            font=("Segoe UI", 9, "bold"),
        )
        self.lbl_instrument_type.pack(side="left", padx=8)

        # 3. Base Timeframe
        ttk.Label(cfg_frame, text="Timeframe:").grid(row=2, column=0, sticky="w", pady=4)
        self.combo_timeframe = ttk.Combobox(
            cfg_frame,
            values=[
                "5 (S5 - 5 Seconds)",
                "60 (M1 - 1 Minute)",
                "300 (M5 - 5 Minutes)",
                "900 (M15 - 15 Minutes)",
            ],
            state="readonly",
            width=36,
        )
        self.combo_timeframe.current(1)
        self.combo_timeframe.grid(row=2, column=1, sticky="ew", pady=4, padx=4)

        # 4. UTC Date Range Pickers & Local Casablanca Displays
        ttk.Label(cfg_frame, text="Start UTC (ISO):").grid(row=3, column=0, sticky="w", pady=4)
        self.entry_start_utc = ttk.Entry(cfg_frame, width=38)
        self.entry_start_utc.grid(row=3, column=1, sticky="ew", pady=4, padx=4)
        self.entry_start_utc.bind("<KeyRelease>", self._update_casablanca_labels)

        self.lbl_start_casa = ttk.Label(
            cfg_frame,
            text="Local (Casablanca UTC+1): --",
            foreground="#555",
            font=("Segoe UI", 8),
        )
        self.lbl_start_casa.grid(row=4, column=1, sticky="w", padx=4)

        ttk.Label(cfg_frame, text="End UTC (ISO):").grid(row=5, column=0, sticky="w", pady=4)
        self.entry_end_utc = ttk.Entry(cfg_frame, width=38)
        self.entry_end_utc.grid(row=5, column=1, sticky="ew", pady=4, padx=4)
        self.entry_end_utc.bind("<KeyRelease>", self._update_casablanca_labels)

        self.lbl_end_casa = ttk.Label(
            cfg_frame,
            text="Local (Casablanca UTC+1): --",
            foreground="#555",
            font=("Segoe UI", 8),
        )
        self.lbl_end_casa.grid(row=6, column=1, sticky="w", padx=4)

        # 5. Range Presets
        ttk.Label(cfg_frame, text="Presets:").grid(row=7, column=0, sticky="w", pady=6)
        preset_frame = ttk.Frame(cfg_frame)
        preset_frame.grid(row=7, column=1, sticky="w", pady=6, padx=4)

        for days in (30, 90, 180, 365):
            btn = ttk.Button(
                preset_frame,
                text=f"{days} Days",
                command=self._make_preset_handler(days),
                width=8,
            )
            btn.pack(side="left", padx=2)

        # 6. Existing Jobs Selector
        ttk.Label(cfg_frame, text="Existing Jobs:").grid(row=8, column=0, sticky="w", pady=4)
        job_frame = ttk.Frame(cfg_frame)
        job_frame.grid(row=8, column=1, sticky="ew", pady=4, padx=4)

        self.combo_jobs = ttk.Combobox(job_frame, state="readonly", width=26)
        self.combo_jobs.pack(side="left", fill="x", expand=True)
        self.combo_jobs.bind("<<ComboboxSelected>>", self._on_job_selected)

        self.btn_refresh_jobs = ttk.Button(
            job_frame, text="Refresh", command=self._refresh_jobs, width=8
        )
        self.btn_refresh_jobs.pack(side="left", padx=(4, 0))

        # 7. Multi-Asset Backfill Selection
        ttk.Label(cfg_frame, text="Multi-Asset Batch:").grid(row=9, column=0, sticky="nw", pady=4)
        ma_container = ttk.Frame(cfg_frame)
        ma_container.grid(row=9, column=1, sticky="ew", pady=4, padx=4)
        ma_frame = _ResponsiveControlRow(ma_container)
        ma_frame.pack(fill="x")
        self.multi_asset_vars: dict[str, tk.BooleanVar] = {}
        for sym in ("EURUSD", "EURUSD_OP", "GBPUSD_OP", "USDJPY_OP", "EURGBP_OP", "GBPUSD-OTC"):
            var = tk.BooleanVar(value=(sym != "EURUSD"))
            self.multi_asset_vars[sym] = var
            ma_frame.add(ttk.Checkbutton(ma_frame, text=sym, variable=var))
        ma_presets = _ResponsiveControlRow(ma_container)
        ma_presets.pack(fill="x", pady=(4, 0))
        self.btn_pilot_preset = ma_presets.add(
            ttk.Button(
                ma_presets,
                text="Pilot (Oct 15 2h)",
                command=self._apply_pilot_preset,
                width=16,
            )
        )
        self.btn_full_r1_preset = ma_presets.add(
            ttk.Button(
                ma_presets,
                text="Full R1 (Oct15-Nov30)",
                command=self._apply_full_r1_preset,
                width=20,
            )
        )
        self.btn_5s_pilot_preset = ma_presets.add(
            ttk.Button(
                ma_presets,
                text="5s Pilot (Nov30 2h)",
                command=self._apply_5s_pilot_preset,
                width=12,
            )
        )
        self.btn_multi_asset_backfill = ma_presets.add(
            ttk.Button(
                ma_presets,
                text="Run Multi-Asset Backfill",
                command=self._start_multi_asset_backfill,
                width=18,
            )
        )

        # 8. Operator Instrument Discovery & M1 Availability Probe
        ttk.Label(cfg_frame, text="Discovery & Probe:").grid(row=10, column=0, sticky="w", pady=4)
        disc_frame = _ResponsiveControlRow(cfg_frame)
        disc_frame.grid(row=10, column=1, sticky="ew", pady=4, padx=4)
        self.btn_discover_instruments = disc_frame.add(
            ttk.Button(
                disc_frame,
                text="Discover Market Instruments",
                command=self._discover_market_instruments,
                width=25,
            )
        )
        self.btn_probe_m1 = disc_frame.add(
            ttk.Button(
                disc_frame,
                text="Probe M1 Availability",
                command=self._probe_m1_availability,
                width=20,
            )
        )
        self.btn_bounded_probes = disc_frame.add(
            ttk.Button(
                disc_frame,
                text="Run Bounded Discovery Probes",
                command=self._run_bounded_discovery_probes,
                width=26,
            )
        )

        # 9. Milestone 5A/5B High-Resolution Diagnostics & Live Recording
        ttk.Label(cfg_frame, text="High-Res Diagnostics:").grid(
            row=11, column=0, sticky="nw", pady=4
        )
        hr_frame = _ResponsiveControlRow(cfg_frame)
        hr_frame.grid(row=11, column=1, sticky="ew", pady=4, padx=4)
        self.combo_hr_asset = ttk.Combobox(
            hr_frame,
            values=["EURUSD (1)", "EURUSD_OP (1861)", "Both (1 & 1861)"],
            state="readonly",
            width=18,
        )
        self.combo_hr_asset.current(2)
        self.combo_hr_asset.bind(
            "<<ComboboxSelected>>", lambda _e: self._reset_cross_res_m1_choice()
        )
        hr_frame.add(self.combo_hr_asset)
        self.combo_hr_duration = ttk.Combobox(
            hr_frame,
            values=["5m", "30m", "60m", "240m"],
            state="readonly",
            width=7,
        )
        self.combo_hr_duration.current(0)
        hr_frame.add(self.combo_hr_duration)
        self.btn_hr_probe = hr_frame.add(
            ttk.Button(
                hr_frame,
                text="Probe Historical Resolutions",
                command=self._probe_high_res_resolutions,
                width=24,
            )
        )
        self.btn_hr_5s_depth = hr_frame.add(
            ttk.Button(
                hr_frame,
                text="5s Depth Probes",
                command=self._probe_5s_depth,
                width=16,
            )
        )
        self.btn_hr_retention = hr_frame.add(
            ttk.Button(
                hr_frame,
                text="5s Retention (Nov 17-27)",
                command=self._probe_s5_retention_and_plan,
                width=22,
            )
        )
        self.btn_hr_live = hr_frame.add(
            ttk.Button(
                hr_frame,
                text="Observe Live Candle Updates",
                command=self._observe_live_candle_updates,
                width=24,
            )
        )
        self.combo_hr_m1_ref = ttk.Combobox(
            hr_frame,
            values=["Auto (Max Overlap)"],
            state="readonly",
            width=34,
            postcommand=self._refresh_cross_res_m1_choices,
        )
        self.combo_hr_m1_ref.current(0)
        hr_frame.add(self.combo_hr_m1_ref)
        self.btn_hr_cross_res = hr_frame.add(
            ttk.Button(
                hr_frame,
                text="Verify 5s vs M1",
                command=self._verify_cross_resolution,
                width=15,
            )
        )
        self.btn_hr_view = hr_frame.add(
            ttk.Button(
                hr_frame,
                text="View Diagnostic Evidence",
                command=self._view_high_res_evidence,
                width=22,
            )
        )
        self.btn_hr_export = hr_frame.add(
            ttk.Button(
                hr_frame,
                text="Export Evidence",
                command=self._export_high_res_evidence,
                width=15,
            )
        )

    def _make_preset_handler(self, days: int) -> Callable[[], None]:
        return lambda: self._apply_preset(days)

    def _build_controls_ui(self, parent: ttk.Frame) -> None:
        ctl_frame = ttk.LabelFrame(parent, text="Operator Controls", padding=10)
        ctl_frame.pack(side="bottom", fill="x", pady=(8, 0))
        ctl_frame.columnconfigure((0, 1), weight=1, uniform="controls")
        controls = (
            ("btn_plan", "Inspect & Plan", self._plan_collection, "normal"),
            ("btn_start", "Start Collection", self._start_collection, "normal"),
            ("btn_stop", "Stop / Pause", self._stop_clicked, "disabled"),
            ("btn_resume", "Resume Interrupted", self._resume_collection, "disabled"),
            ("btn_verify", "Verify Integrity & Snapshot", self._verify_and_snapshot, "normal"),
        )
        for index, (name, text, command, state) in enumerate(controls):
            button = ttk.Button(ctl_frame, text=text, command=command, state=state)
            button.grid(
                row=index // 2,
                column=index % 2,
                columnspan=2 if index == 4 else 1,
                sticky="ew",
                padx=2,
                pady=4,
            )
            setattr(self, name, button)
        # Explicit minima keep spanning-button requests and theme rounding from
        # shrinking either action column below its longest label.
        column_minimum = max(getattr(self, name).winfo_reqwidth() + 4 for name, *_ in controls[:-1])
        ctl_frame.columnconfigure((0, 1), minsize=column_minimum)

    def _build_status_ui(self, parent: ttk.Frame) -> None:
        status_frame = ttk.LabelFrame(parent, text="Live Operational Status", padding=10)
        status_frame.pack(fill="both", expand=True)

        # Connection / Execution badge
        state_row = ttk.Frame(status_frame)
        state_row.pack(fill="x", pady=(0, 6))
        ttk.Label(state_row, text="Status:", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.lbl_status_badge = ttk.Label(
            state_row,
            text="IDLE",
            font=("Segoe UI", 10, "bold"),
            foreground="#444",
        )
        self.lbl_status_badge.pack(side="left", padx=8)

        self.lbl_elapsed = ttk.Label(state_row, text="Elapsed: 00:00:00", foreground="#555")
        self.lbl_elapsed.pack(side="right")

        # Progress bar
        self.progress_bar = ttk.Progressbar(status_frame, maximum=100.0, mode="determinate")
        self.progress_bar.pack(fill="x", pady=(0, 8))

        # Metrics Grid
        grid_frame = ttk.Frame(status_frame)
        grid_frame.pack(fill="x", pady=(0, 8))

        labels = [
            ("Job ID:", "lbl_job_id", 0, 0),
            ("Active Cursor:", "lbl_cursor", 0, 2),
            ("Requested Range:", "lbl_range_req", 1, 0),
            ("Candles Received:", "lbl_candles", 1, 2),
            ("Duplicates Discarded:", "lbl_duplicates", 2, 0),
            ("Conflicts Quarantined:", "lbl_conflicts", 2, 2),
            ("Missing Intervals:", "lbl_intervals", 3, 0),
            ("Receipts Emitted:", "lbl_receipts", 3, 2),
        ]

        for text, attr_name, row, col in labels:
            ttk.Label(grid_frame, text=text, font=("Segoe UI", 9, "bold")).grid(
                row=row, column=col, sticky="w", pady=2, padx=(4, 2)
            )
            lbl = ttk.Label(grid_frame, text="--", foreground="#17324d")
            lbl.grid(row=row, column=col + 1, sticky="w", pady=2, padx=(0, 12))
            setattr(self, attr_name, lbl)

        # Reason for stop/failure & Export Report button
        log_header = ttk.Frame(status_frame)
        log_header.pack(fill="x", pady=(4, 2))
        ttk.Label(log_header, text="Diagnostics & Output Log:").pack(side="left")
        self.btn_export_report = ttk.Button(
            log_header,
            text="Export Report JSON",
            command=self._export_report,
            state="disabled",
            width=18,
        )
        self.btn_export_report.pack(side="right")
        self.txt_log = tk.Text(status_frame, height=12, wrap="word", font=("Consolas", 9))
        self.txt_log.pack(fill="both", expand=True)

    def _log(self, message: str) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        self.txt_log.insert("end", f"[{ts} UTC] {message}\n")
        self.txt_log.see("end")

    def _on_symbol_changed(self, _event: Any = None) -> None:
        sym = self.combo_symbol.get().strip().upper()
        if "OTC" in sym:
            self.lbl_instrument_type.config(
                text="[OTC Broker Schedule - Unverified; collection/snapshot disabled]",
                foreground="#b35900",
            )
        else:
            self.lbl_instrument_type.config(
                text="[Regular Forex - Interbank Schedule]", foreground="#1e6b20"
            )

    def _resolve_job_symbol(self, job_id: str) -> str:
        """Resolve a job's instrument from progress/checkpoint, not the visible selector."""
        try:
            return self.coordinator.get_progress(job_id).symbol.strip()
        except Exception as exc:  # noqa: BLE001 - fall back to the durable checkpoint
            logger.debug("Could not resolve job symbol from progress: %s", exc)

        try:
            ckpt_path = self.coordinator.checkpoints_dir / f"{job_id}.json"
            if ckpt_path.is_file():
                symbol = str(json.loads(ckpt_path.read_text(encoding="utf-8")).get("symbol", ""))
                if symbol.strip():
                    return symbol.strip()
        except Exception as exc:  # noqa: BLE001 - fall back to the visible operator input
            logger.debug("Could not resolve job symbol from checkpoint: %s", exc)

        return self.combo_symbol.get().strip().upper()

    @staticmethod
    def _is_otc_symbol(symbol: str) -> bool:
        """Classify OTC instruments, including symbols not in the registry."""
        try:
            return InstrumentRegistry.get(symbol).is_otc
        except Exception:  # noqa: BLE001 - unsupported OTC variants are still OTC by name
            return "OTC" in symbol.strip().upper()

    def _unverified_otc_block_reason(self, job_id: str) -> str | None:
        """Return an operator-facing block reason when OTC verification is unavailable."""
        symbols = [self.combo_symbol.get().strip().upper()]
        if job_id:
            symbols.append(self._resolve_job_symbol(job_id))

        for symbol in dict.fromkeys(s for s in symbols if s):
            if self._is_otc_symbol(symbol) and not get_market_schedule(symbol).is_schedule_verified:
                return f"{symbol}: {UNVERIFIED_OTC_MESSAGE}"
        return None

    def _apply_preset(self, days: int) -> None:
        now_dt = datetime.now(UTC).replace(microsecond=0)
        start_dt = now_dt - timedelta(days=days)
        self.entry_start_utc.delete(0, "end")
        self.entry_start_utc.insert(0, start_dt.strftime("%Y-%m-%d %H:%M:%S"))
        self.entry_end_utc.delete(0, "end")
        self.entry_end_utc.insert(0, now_dt.strftime("%Y-%m-%d %H:%M:%S"))
        self._update_casablanca_labels()

    def _update_casablanca_labels(self, _event: Any = None) -> None:
        s_text = self.entry_start_utc.get().strip()
        e_text = self.entry_end_utc.get().strip()

        try:
            s_dt = parse_explicit_utc_datetime(s_text)
            s_casa = format_casablanca_display(s_dt)
            self.lbl_start_casa.config(text=f"Local (Casablanca): {s_casa}", foreground="#1e6b20")
        except Exception:  # noqa: BLE001
            self.lbl_start_casa.config(
                text="Local (Casablanca): Invalid UTC format", foreground="#a82315"
            )

        try:
            e_dt = parse_explicit_utc_datetime(e_text)
            e_casa = format_casablanca_display(e_dt)
            self.lbl_end_casa.config(text=f"Local (Casablanca): {e_casa}", foreground="#1e6b20")
        except Exception:  # noqa: BLE001
            self.lbl_end_casa.config(
                text="Local (Casablanca): Invalid UTC format", foreground="#a82315"
            )

    def _refresh_accounts(self) -> None:
        with contextlib.suppress(Exception):
            from iqoption_research.auth.vault import WindowsCredentialVault

            store = WindowsCredentialVault().account_store()
            accounts = store.list_accounts()
            self._accounts_map.clear()
            labels = []
            for a in accounts:
                lbl = f"{a.label} ({a.account_id[:6]}...)"
                self._accounts_map[lbl] = a.account_id
                labels.append(lbl)
            self.combo_account["values"] = labels
            if labels:
                self.combo_account.current(0)
            else:
                self.combo_account["values"] = ["No vault accounts (offline mode)"]
                self.combo_account.current(0)

    def select_job(self, job_id: str) -> None:
        """Refresh jobs and select the requested job ID in the combo."""
        self._refresh_jobs(select_job_id=job_id)

    def _refresh_jobs(
        self,
        select_job_id: str | None = None,
        *,
        select_first: bool = True,
    ) -> None:
        with contextlib.suppress(Exception):
            jobs = self.coordinator.list_jobs()
            self._jobs_map.clear()
            labels = []
            for j in jobs:
                lbl = f"{j.job_id} [{j.status.value}]"
                self._jobs_map[lbl] = j.job_id
                labels.append(lbl)
            self.combo_jobs["values"] = labels
            target_id = select_job_id or self.current_job_id
            if target_id:
                for idx, lbl in enumerate(labels):
                    if self._jobs_map.get(lbl) == target_id:
                        self.combo_jobs.current(idx)
                        return
            if labels and not self.current_job_id and select_first:
                self.combo_jobs.current(0)
                self._on_job_selected()
            elif not select_first:
                self.combo_jobs.set("")

    def _apply_selected_job_configuration(self, job_id: str) -> None:
        """Mirror the selected job's own configuration into the input widgets.

        The selectors must describe the job the operator selected, never the
        defaults left over from a previous job (a selected M1 job must not keep
        displaying M5).
        """
        ckpt_path = self.coordinator.checkpoints_dir / f"{job_id}.json"
        if not ckpt_path.is_file():
            return
        try:
            ckpt = CollectionCheckpoint.load(ckpt_path)
        except Exception as exc:  # noqa: BLE001
            self._log(f"Failed loading job configuration: {exc}")
            return
        if ckpt.symbol:
            self.combo_symbol.set(ckpt.symbol)
        for value in self.combo_timeframe["values"]:
            if str(value).strip().startswith(f"{int(ckpt.timeframe_seconds)} "):
                self.combo_timeframe.set(value)
                break
        self.entry_start_utc.delete(0, "end")
        self.entry_start_utc.insert(
            0, datetime.fromtimestamp(ckpt.requested_from_ts, UTC).isoformat()
        )
        self.entry_end_utc.delete(0, "end")
        self.entry_end_utc.insert(0, datetime.fromtimestamp(ckpt.requested_to_ts, UTC).isoformat())
        self._update_casablanca_labels()
        if ckpt.account_id:
            for label, account_id in self._accounts_map.items():
                if account_id == ckpt.account_id:
                    self.combo_account.set(label)
                    break

    def _on_job_selected(self, _event: Any = None) -> None:
        selected_lbl = self.combo_jobs.get()
        job_id = self._jobs_map.get(selected_lbl)
        if job_id:
            self.current_job_id = job_id
            report = self._last_verification_report
            if report is not None and report.get("job_id") != job_id:
                # A verification report belongs to exactly one job. Selecting a
                # different job must never leave another job's evidence exportable.
                self._last_verification_report = None
                if hasattr(self, "btn_export_report"):
                    self.btn_export_report.config(state="disabled")
            try:
                progress = self.coordinator.get_progress(job_id)
                if "T" not in self.entry_start_utc.get() and "T" not in self.entry_end_utc.get():
                    self.entry_start_utc.delete(0, "end")
                    self.entry_start_utc.insert(0, progress.requested_from_utc)
                    self.entry_end_utc.delete(0, "end")
                    self.entry_end_utc.insert(0, progress.requested_to_utc)
                    self.combo_symbol.set(progress.symbol)
                    self._on_symbol_changed()
                self._update_progress_display(progress)
                self._log(f"Selected existing job: {job_id} ({progress.status.value})")
                if progress.status in (
                    CollectionStatus.CANCELLED,
                    CollectionStatus.INTERRUPTED,
                    CollectionStatus.PARTIALLY_COLLECTED,
                    CollectionStatus.PAUSED,
                    CollectionStatus.FAILED,
                ):
                    self.btn_resume.config(state="normal")
                    self.btn_start.config(state="disabled")
                elif progress.status == CollectionStatus.COMPLETED_VERIFIED:
                    self.btn_resume.config(state="disabled")
                    self.btn_start.config(state="disabled")
                else:
                    self.btn_start.config(state="normal")
                    self.btn_resume.config(state="disabled")
            except Exception as exc:  # noqa: BLE001
                self._log(f"Failed loading job progress: {exc}")

    def _get_timeframe_seconds(self) -> int:
        value = self.combo_timeframe.get().strip().split(maxsplit=1)[0]
        try:
            timeframe_seconds = int(value)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported timeframe selection: {self.combo_timeframe.get()!r}"
            ) from exc
        if timeframe_seconds not in {5, 60, 300, 900}:
            raise ValueError(f"Unsupported timeframe selection: {self.combo_timeframe.get()!r}")
        return timeframe_seconds

    def _confirm_live_connection(self, job_id: str, account_id: str, *, resume: bool) -> bool:
        """Require explicit operator confirmation before opening the live read-only broker."""
        symbol = self.combo_symbol.get().strip().upper() or "UNKNOWN"
        timeframe = self._get_timeframe_seconds()
        start_text = self.entry_start_utc.get().strip()
        end_text = self.entry_end_utc.get().strip()
        try:
            progress = self.coordinator.get_progress(job_id)
            symbol = progress.symbol
            timeframe = progress.timeframe_seconds
            start_text = progress.requested_from_utc
            end_text = progress.requested_to_utc
        except Exception as exc:  # noqa: BLE001 - fall back to the visible operator inputs
            logger.debug("Could not load job details for confirmation: %s", exc)

        action = "Resume" if resume else "Start"
        message = (
            f"Confirm {action.lower()} of a LIVE READ-ONLY collection connection.\n\n"
            f"Job ID: {job_id}\n"
            f"Account ID: {account_id}\n"
            f"UTC range: {start_text} .. {end_text}\n"
            f"Symbol: {symbol}\n"
            f"Timeframe: {timeframe} seconds\n\n"
            "No orders, wallet changes, or unattended operation will be performed."
        )
        confirmed = messagebox.askyesno("Confirm Live Read-Only Collection", message)
        if not confirmed:
            self._log("Operator declined live connection; no broker access was attempted.")
        return bool(confirmed)

    def _plan_collection(self, *, start_after: bool = False) -> None:
        """Start planning on a worker thread; never block the Tk event loop."""
        if self._reject_if_busy():
            return

        symbol = self.combo_symbol.get().strip().upper()
        s_text = self.entry_start_utc.get().strip()
        e_text = self.entry_end_utc.get().strip()
        tf = self._get_timeframe_seconds()

        try:
            s_dt = parse_explicit_utc_datetime(s_text)
            e_dt = parse_explicit_utc_datetime(e_text)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Planning Error", f"Invalid UTC range:\n{exc}")
            self._log(f"Planning failed: {exc}")
            return

        if e_dt <= s_dt:
            msg = "End UTC must be strictly after Start UTC."
            messagebox.showerror("Planning Error", msg)
            self._log(f"Planning failed: {msg}")
            return
        now_ts = int(datetime.now(UTC).timestamp())
        max_closed = datetime.fromtimestamp((now_ts // tf) * tf, UTC)
        if e_dt > max_closed:
            msg = (
                "Future or incomplete candle range rejected: End UTC must be at or before "
                f"the last closed candle ({max_closed.strftime('%Y-%m-%d %H:%M:%S UTC')})."
            )
            messagebox.showerror("Planning Error", msg)
            self._log(f"Planning failed: {msg}")
            return

        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        request: tuple[str, str, str, int] = (symbol, s_dt.isoformat(), e_dt.isoformat(), tf)
        generation = self._begin_operation("planning")
        if generation is None:
            return
        self._plan_request = request
        self._plan_base_job_id = self.current_job_id
        self._pending_start_after_plan = bool(start_after)
        self.lbl_status_badge.config(text="PLANNING...", foreground="#17324d")
        self._log(f"Analyzing existing coverage for {symbol} in background...")
        self._worker_thread = threading.Thread(
            target=self._run_planning_thread,
            args=(*request, selected_account_id, generation),
            daemon=True,
        )
        self._worker_thread.start()

    def _run_planning_thread(
        self,
        symbol: str,
        start_utc: str,
        end_utc: str,
        timeframe_seconds: int,
        account_id: str | None,
        generation: int,
    ) -> None:
        """Expensive coverage inspection and checkpoint creation run off the UI thread."""
        try:
            job_id, missing, progress = self.coordinator.plan_collection(
                symbol=symbol,
                start_utc=start_utc,
                end_utc=end_utc,
                timeframe_seconds=timeframe_seconds,
                account_id=account_id,
                account_label=account_id,
            )
            self._dispatch_to_ui(
                lambda: self._on_planning_completed(
                    job_id,
                    missing,
                    progress,
                    generation,
                    (symbol, start_utc, end_utc, timeframe_seconds),
                )
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            logger.error("Planning worker error: %s", err_msg)
            self._dispatch_to_ui(lambda: self._on_planning_failed(generation, err_msg))

    def _current_plan_inputs(self) -> tuple[str, str, str, int] | None:
        """Snapshot visible inputs so a plan completed after an edit is discarded."""
        try:
            return (
                self.combo_symbol.get().strip().upper(),
                parse_explicit_utc_datetime(self.entry_start_utc.get().strip()).isoformat(),
                parse_explicit_utc_datetime(self.entry_end_utc.get().strip()).isoformat(),
                self._get_timeframe_seconds(),
            )
        except Exception:  # noqa: BLE001
            return None

    def _on_planning_completed(
        self,
        job_id: str,
        missing: list[Any],
        progress: CollectionProgress,
        generation: int,
        request: tuple[str, str, str, int],
    ) -> None:
        if generation != self._operation_generation or self._plan_request != request:
            logger.debug("Discarding stale planning result for job %s", job_id)
            return
        if self.current_job_id != self._plan_base_job_id:
            self._plan_request = None
            self._plan_base_job_id = None
            self._pending_start_after_plan = False
            self._finish_operation(generation)
            self._log("Selected job changed during planning; planned job was discarded.")
            return
        if self._current_plan_inputs() != request:
            self._plan_request = None
            self._plan_base_job_id = None
            self._pending_start_after_plan = False
            self._finish_operation(generation)
            self._log("Planning inputs changed during analysis; planned job was discarded.")
            return

        self._plan_request = None
        self._plan_base_job_id = None
        self.current_job_id = job_id
        self._update_progress_display(progress)
        self._refresh_jobs(select_job_id=job_id)
        self._log(f"Planned job {job_id}: {len(missing)} missing intervals identified.")
        self._finish_operation(generation)

        # A background plan alone never opens the broker. Only an explicit Start
        # request that was pending before planning may continue, and that path
        # still requires the live-connection confirmation dialog.
        if self._pending_start_after_plan:
            self._pending_start_after_plan = False
            self._start_collection()

    def _on_planning_failed(self, generation: int, err_msg: str) -> None:
        if generation != self._operation_generation:
            logger.debug("Discarding stale planning failure from generation %s", generation)
            return
        self._plan_request = None
        self._plan_base_job_id = None
        self._pending_start_after_plan = False
        self._finish_operation(generation)
        self.lbl_status_badge.config(text="PLANNING FAILED", foreground="#a82315")
        self._log(f"Planning failed: {err_msg}")
        messagebox.showerror("Planning Error", f"Failed to plan collection:\n{err_msg}")

    def _update_progress_display(self, p: CollectionProgress) -> None:
        self.lbl_job_id.config(text=p.job_id)
        self.lbl_status_badge.config(text=p.status.value)
        if p.status == CollectionStatus.COMPLETED_VERIFIED:
            self.lbl_status_badge.config(foreground="#1e6b20")
        elif p.status in (
            CollectionStatus.FAILED,
            CollectionStatus.SOURCE_UNAVAILABLE,
        ):
            self.lbl_status_badge.config(foreground="#a82315")
        elif p.status in (
            CollectionStatus.CANCELLED,
            CollectionStatus.PARTIALLY_COLLECTED,
        ):
            self.lbl_status_badge.config(foreground="#b35900")
        else:
            self.lbl_status_badge.config(foreground="#17324d")

        self.lbl_range_req.config(text=f"{p.requested_from_utc[:10]} .. {p.requested_to_utc[:10]}")
        self.lbl_cursor.config(
            text=p.last_collected_utc[:19] if p.last_collected_utc else "Pending"
        )
        self.lbl_candles.config(text=f"{p.candles_collected_this_session:,}")
        self.lbl_duplicates.config(text=f"{p.duplicates_detected:,}")
        self.lbl_conflicts.config(text=f"{p.conflicts_quarantined:,}")
        self.lbl_intervals.config(
            text=f"{min(p.current_interval_index, p.total_intervals_count)} / "
            f"{p.total_intervals_count}"
        )
        self.lbl_receipts.config(text=f"{p.receipt_count:,}")
        self.progress_bar["value"] = p.percent_complete

        if p.failure_reason:
            self._log(f"Status Note: {p.failure_reason}")

    def _set_controls_state(self, operation: str | None) -> None:
        """Update operator control states according to the active operation.

        ``operation`` is a UI state label, so idle labels normalize to ``None``
        here. ``_active_operation`` must never hold a placeholder such as
        "idle": the busy guard reads any non-None value as an operation that is
        still running, which is what blocked every action after a probe.
        """
        if operation is not None:
            label = operation.strip().lower()
            operation = None if label in IDLE_STATE_LABELS else label
        self._active_operation = operation
        if operation == "planning":
            self.btn_plan.config(state="disabled")
            self.btn_start.config(state="disabled")
            self.btn_stop.config(state="disabled", text="Stop / Pause")
            self.btn_resume.config(state="disabled")
            self.btn_verify.config(state="disabled")
            self.combo_jobs.config(state="disabled")
            self.btn_refresh_jobs.config(state="disabled")
            self.combo_symbol.config(state="disabled")
            self.combo_timeframe.config(state="disabled")
            if hasattr(self, "btn_export_report"):
                self.btn_export_report.config(state="disabled")
        elif operation == "verification":
            self.btn_plan.config(state="disabled")
            self.btn_start.config(state="disabled")
            self.btn_stop.config(state="normal", text="Stop Verification")
            self.btn_resume.config(state="disabled")
            self.btn_verify.config(state="disabled")
            self.combo_jobs.config(state="disabled")
            self.btn_refresh_jobs.config(state="disabled")
            self.combo_symbol.config(state="disabled")
            self.combo_timeframe.config(state="disabled")
            if hasattr(self, "btn_export_report"):
                self.btn_export_report.config(state="disabled")
        elif operation == "collection":
            self.btn_plan.config(state="disabled")
            self.btn_start.config(state="disabled")
            self.btn_stop.config(state="normal", text="Stop / Pause")
            self.btn_resume.config(state="disabled")
            self.btn_verify.config(state="disabled")
            self.combo_jobs.config(state="disabled")
            self.btn_refresh_jobs.config(state="disabled")
            self.combo_symbol.config(state="disabled")
            self.combo_timeframe.config(state="disabled")
        elif operation is not None:
            # Non-cancellable background work: snapshot registration, discovery
            # and bounded probes that expose no operator cancel path.
            self.btn_plan.config(state="disabled")
            self.btn_start.config(state="disabled")
            self.btn_stop.config(state="disabled", text="Stop / Pause")
            self.btn_resume.config(state="disabled")
            self.btn_verify.config(state="disabled")
            self.combo_jobs.config(state="disabled")
            self.btn_refresh_jobs.config(state="disabled")
            self.combo_symbol.config(state="disabled")
            self.combo_timeframe.config(state="disabled")
        else:
            self.btn_stop.config(state="disabled", text="Stop / Pause")
            self.btn_plan.config(state="normal")
            self.btn_verify.config(state="normal")
            self.combo_jobs.config(state="readonly")
            self.btn_refresh_jobs.config(state="normal")
            self.combo_symbol.config(state="readonly")
            self.combo_timeframe.config(state="readonly")
            if hasattr(self, "btn_export_report") and self._last_verification_report:
                self.btn_export_report.config(state="normal")

            if self.current_job_id:
                try:
                    progress = self.coordinator.get_progress(self.current_job_id)
                    if progress.status in (
                        CollectionStatus.CANCELLED,
                        CollectionStatus.INTERRUPTED,
                        CollectionStatus.PARTIALLY_COLLECTED,
                        CollectionStatus.PAUSED,
                        CollectionStatus.FAILED,
                    ):
                        self.btn_resume.config(state="normal")
                        self.btn_start.config(state="disabled")
                    elif progress.status == CollectionStatus.COMPLETED_VERIFIED:
                        self.btn_resume.config(state="disabled")
                        self.btn_start.config(state="disabled")
                    else:
                        self.btn_start.config(state="normal")
                        self.btn_resume.config(state="disabled")
                except Exception:  # noqa: BLE001
                    self.btn_start.config(state="normal")
                    self.btn_resume.config(state="disabled")
            else:
                self.btn_start.config(state="normal")
                self.btn_resume.config(state="disabled")

    def _stop_clicked(self) -> None:
        if self._active_operation == "verification":
            self._stop_verification()
        else:
            self._stop_collection()

    def _stop_verification(self) -> None:
        self._verify_cancel_requested = True
        self._log("Cancellation requested by operator. Halting verification worker...")
        self.btn_stop.config(state="disabled")

    def _start_collection(self) -> None:
        if not self.current_job_id:
            # Planning is asynchronous. The completion handler will continue only
            # after the operator has explicitly confirmed the live read-only start.
            self._plan_collection(start_after=True)
            return

        if self._reject_if_busy():
            return

        block_reason = self._unverified_otc_block_reason(self.current_job_id)
        if block_reason:
            self._log(f"Start blocked: {block_reason}")
            messagebox.showwarning("Verified Collection Disabled", block_reason)
            return

        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Please select an authorized broker account from the vault before starting collection.",
            )
            return

        if not self._confirm_live_connection(
            self.current_job_id, selected_account_id, resume=False
        ):
            return

        job_id = self.current_job_id
        generation = self._begin_operation("collection", cancel_job_on_stop=True)
        if generation is None:
            return
        self._cancel_requested = False
        self._collection_start_time = time.monotonic()
        self.lbl_status_badge.config(text="CONNECTING...", foreground="#17324d")
        self._log(
            f"Starting authorized collection session for job {job_id} "
            f"using account {selected_account_label} (ID: {selected_account_id})..."
        )

        self._worker_thread = threading.Thread(
            target=self._run_collection_thread,
            args=(job_id, False, selected_account_id, selected_account_id, None, generation),
            daemon=True,
        )
        self._worker_thread.start()

    def _stop_collection(self) -> None:
        self._cancel_requested = True
        # Diagnostic probes share the "collection" control state but do not own
        # the selected job; only a real collection may cancel its checkpoint.
        if self._operation_cancels_job and self.current_job_id:
            with contextlib.suppress(Exception):
                self.coordinator.cancel_collection(self.current_job_id)
        self._log("Cancellation requested by operator. Signaling background worker...")
        self.btn_stop.config(state="disabled")

    def _resume_collection(self) -> None:
        if not self.current_job_id:
            messagebox.showwarning(
                "Resume Error", "No collection job selected or loaded to resume."
            )
            return

        if self._reject_if_busy():
            return

        # Capture at request time, before confirmation and background broker
        # construction. Any later cancel has a distinct token and survives.
        stale_cancel_token = self.coordinator.capture_stale_cancel_token(self.current_job_id)

        block_reason = self._unverified_otc_block_reason(self.current_job_id)
        if block_reason:
            self._log(f"Resume blocked: {block_reason}")
            messagebox.showwarning("Verified Collection Disabled", block_reason)
            return

        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Please select an authorized broker account from the vault before resuming collection.",
            )
            return

        if not self._confirm_live_connection(self.current_job_id, selected_account_id, resume=True):
            return

        job_id = self.current_job_id
        generation = self._begin_operation("collection", cancel_job_on_stop=True)
        if generation is None:
            return
        self._cancel_requested = False
        self._collection_start_time = time.monotonic()
        self.lbl_status_badge.config(text="RESUMING...", foreground="#b35900")
        self._log(
            f"Resuming collection for job {job_id} "
            f"using account {selected_account_label} (ID: {selected_account_id})..."
        )

        self._worker_thread = threading.Thread(
            target=self._run_collection_thread,
            args=(
                job_id,
                True,
                selected_account_id,
                selected_account_id,
                stale_cancel_token,
                generation,
            ),
            daemon=True,
        )
        self._worker_thread.start()

    def _run_collection_thread(
        self,
        job_id: str,
        is_resume: bool,
        account_id: str | None = None,
        account_label: str | None = None,
        stale_cancel_token: str | None = None,
        generation: int = 0,
    ) -> None:
        """Background worker thread for asynchronous collection."""
        import asyncio

        def progress_cb(prog: CollectionProgress) -> None:
            self._dispatch_to_ui(lambda: self._on_collection_progress(prog, generation, job_id))

        async def _exec() -> CollectionProgress:
            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client

            client, cleanup = await _connect_live_client(
                saved_credentials=True, account_id=account_id
            )
            try:
                if is_resume:
                    return await self.coordinator.resume_collection(
                        job_id=job_id,
                        client=client,
                        operator_authorized=True,
                        cancel_token=lambda: self._cancel_requested,
                        progress_cb=progress_cb,
                        account_id=account_id,
                        account_label=account_label,
                        stale_cancel_token=stale_cancel_token,
                        capture_stale_cancel_token=False,
                    )
                return await self.coordinator.execute_collection(
                    job_id=job_id,
                    client=client,
                    cancel_token=lambda: self._cancel_requested,
                    progress_cb=progress_cb,
                    operator_authorized=True,
                    account_id=account_id,
                    account_label=account_label,
                )
            finally:
                await cleanup()

        try:
            final_progress = asyncio.run(_exec())
            self._dispatch_to_ui(lambda: self._on_collection_completed(final_progress, generation))
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            logger.error("Collection thread error: %s", err_msg)
            self._dispatch_to_ui(lambda: self._on_collection_failed(err_msg, generation, job_id))

    def get_selected_multi_assets(self) -> list[str]:
        """Return checked regular-market symbols for multi-asset backfill."""
        return [sym for sym, var in self.multi_asset_vars.items() if var.get()]

    def _apply_pilot_preset(self) -> None:
        from iqoption_research.market_data.multi_asset_backfill import (
            OPTIONS_PRODUCT_RESEARCH_SYMBOLS,
            PILOT_END_UTC,
            PILOT_START_UTC,
        )

        self.entry_start_utc.delete(0, "end")
        self.entry_start_utc.insert(0, PILOT_START_UTC)
        self.entry_end_utc.delete(0, "end")
        self.entry_end_utc.insert(0, PILOT_END_UTC)
        self.combo_timeframe.current(1)
        for sym, var in self.multi_asset_vars.items():
            var.set(sym in OPTIONS_PRODUCT_RESEARCH_SYMBOLS)
        self._update_casablanca_labels()
        self._log("Applied 2-hour Pilot preset (2026-10-15T12:01Z to 14:01Z, M1, *_OP).")

    def _apply_full_r1_preset(self) -> None:
        from iqoption_research.market_data.multi_asset_backfill import (
            FULL_CAMPAIGN_END_UTC,
            FULL_CAMPAIGN_START_UTC,
            OPTIONS_PRODUCT_RESEARCH_SYMBOLS,
        )

        self.entry_start_utc.delete(0, "end")
        self.entry_start_utc.insert(0, FULL_CAMPAIGN_START_UTC)
        self.entry_end_utc.delete(0, "end")
        self.entry_end_utc.insert(0, FULL_CAMPAIGN_END_UTC)
        self.combo_timeframe.current(1)
        for sym, var in self.multi_asset_vars.items():
            var.set(sym in OPTIONS_PRODUCT_RESEARCH_SYMBOLS)
        self._update_casablanca_labels()
        self._log("Applied Full R1 preset (2026-10-15T12:01Z to 2026-11-30T16:48Z, M1, *_OP).")

    def _apply_5s_pilot_preset(self) -> None:
        from iqoption_research.market_data.high_res_diagnostics import (
            FIVE_SEC_PILOT_END_UTC,
            FIVE_SEC_PILOT_START_UTC,
        )

        self.entry_start_utc.delete(0, "end")
        self.entry_start_utc.insert(0, FIVE_SEC_PILOT_START_UTC)
        self.entry_end_utc.delete(0, "end")
        self.entry_end_utc.insert(0, FIVE_SEC_PILOT_END_UTC)
        self.combo_timeframe.current(0)
        for sym, var in self.multi_asset_vars.items():
            var.set(sym in {"EURUSD", "EURUSD_OP"})
        self._update_casablanca_labels()
        self._log("Applied 5s Pilot preset (2026-11-30T14:00Z to 16:00Z, S5, EURUSD + EURUSD_OP).")

    def _start_multi_asset_backfill(self) -> None:
        if self._reject_if_busy():
            return
        selected = self.get_selected_multi_assets()
        if not selected:
            messagebox.showwarning("No Assets Selected", "Select at least one asset.")
            return
        from iqoption_research.market_data.multi_asset_backfill import MultiAssetBackfillCoordinator

        verified, blocked = MultiAssetBackfillCoordinator.validate_requested_symbols(selected)
        for b in blocked:
            self._log(f"[{b.symbol}] {b.status}: {b.error}")
        if not verified:
            messagebox.showwarning(
                "No Verified Assets",
                "None of the selected assets are verified for regular-market collection yet.",
            )
            return

        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Please select an authorized broker account from the vault before starting backfill.",
            )
            return

        start_iso = self.entry_start_utc.get().strip()
        end_iso = self.entry_end_utc.get().strip()
        tf_str = self.combo_timeframe.get().split()[0] if self.combo_timeframe.get() else "60"
        tf_sec = int(tf_str)
        if tf_sec == 5 and not set(verified).issubset({"EURUSD", "EURUSD_OP"}):
            messagebox.showerror(
                "Scoped 5s Collection Policy",
                "5-second historical collection is strictly scoped to EURUSD (1) and EURUSD_OP (1861).",
            )
            return

        tf_label = "M1 (60s)" if tf_sec == 60 else ("S5 (5s)" if tf_sec == 5 else f"{tf_sec}s")
        if not messagebox.askyesno(
            "Confirm Multi-Asset Backfill",
            f"Run sequential read-only backfill for {', '.join(verified)}?\n"
            f"Timeframe: {tf_label}\n"
            f"Range: {start_iso} to {end_iso}\n"
            f"Uses one shared read-only session.",
        ):
            return

        generation = self._begin_operation("collection")
        if generation is None:
            return
        self._cancel_requested = False
        self.current_job_id = None
        self.lbl_status_badge.config(text="MULTI-ASSET RUNNING...", foreground="#17324d")
        for attr in ("lbl_job_id", "lbl_candles", "lbl_gaps", "lbl_pages", "lbl_dups"):
            lbl = getattr(self, attr, None)
            if lbl is not None:
                lbl.config(text="--")
        self._log(f"Starting multi-asset backfill for {', '.join(verified)}...")

        def _worker() -> None:
            import asyncio

            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client

            async def _run() -> Any:
                client, cleanup = await _connect_live_client(
                    saved_credentials=True,
                    account_id=selected_account_id,
                    allow_options_product_research=any(s.endswith("_OP") for s in verified),
                    allow_5s_research=(tf_sec == 5),
                )
                try:
                    ma = MultiAssetBackfillCoordinator(self.coordinator)
                    return await ma.run_backfill(
                        symbols=selected,
                        start_utc=start_iso,
                        end_utc=end_iso,
                        client=client,
                        timeframe_seconds=tf_sec,
                        account_id=selected_account_id,
                        account_label=selected_account_label,
                        operator_authorized=True,
                        cancel_token=lambda: self._cancel_requested,
                        progress_cb=self._log_backfill_progress,
                    )
                finally:
                    await cleanup()

            try:
                res = asyncio.run(_run())

                def _done() -> None:
                    if not self._finish_operation(generation):
                        return
                    if res.failed_count > 0:
                        self.lbl_status_badge.config(
                            text=f"BATCH PARTIAL/FAILED ({res.failed_count} failed)",
                            foreground="#a4262c",
                        )
                    else:
                        self.lbl_status_badge.config(
                            text=f"BATCH COMPLETE ({res.completed_count} verified)",
                            foreground="#1e6b20",
                        )
                    for r in res.asset_reports:
                        gap_txt = str(r.gap_count) if r.gap_count is not None else "N/A"
                        self._log(
                            f"[{r.symbol}] {r.status} | retained={r.retained_candles} | "
                            f"gaps={gap_txt} | snapshot={r.snapshot_id or '--'}"
                        )
                        if r.status != "COMPLETED_VERIFIED":
                            self._log(
                                f"  [{r.symbol}] stage={r.failed_stage} type={r.exception_type} "
                                f"job={r.job_id or '--'} reason={r.error}"
                            )
                    if res.report_path:
                        self._log(f"Batch report saved: {res.report_path}")
                    self.current_job_id = None
                    self.lbl_job_id.config(
                        text=f"Multi-asset batch ({res.completed_count} verified)"
                    )
                    self.lbl_range_req.config(text=f"{start_iso[:10]} .. {end_iso[:10]}")
                    self._refresh_jobs(select_first=False)

                self._dispatch_to_ui(_done)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)

                def _err() -> None:
                    if not self._finish_operation(generation):
                        return
                    self.lbl_status_badge.config(text="BATCH FAILED", foreground="#a82315")
                    self._log(f"Multi-asset backfill failed: {err}")

                self._dispatch_to_ui(_err)

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _discover_market_instruments(self) -> None:
        """Operator-initiated read-only instrument metadata discovery."""
        if self._reject_if_busy():
            return
        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Select an authorized broker account from the vault before discovering instruments.",
            )
            return
        if not messagebox.askyesno(
            "Confirm Read-Only Discovery",
            "Connect in strict read-only mode to query get-initialization-data for "
            "EURUSD, GBPUSD, USDJPY, and EURGBP? No orders or balance switches will occur.",
        ):
            return

        generation = self._begin_operation("discovery")
        if generation is None:
            return
        self._log("Starting operator-authorized read-only instrument discovery...")

        def _worker() -> None:
            import asyncio

            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client
            from iqoption_research.market_data.instrument_discovery import save_discovery_evidence

            async def _run() -> tuple[dict[str, Any], Path]:
                client, cleanup = await _connect_live_client(
                    saved_credentials=True,
                    account_id=selected_account_id,
                )
                try:
                    res = await client.discover_instruments()
                    out = save_discovery_evidence(
                        self.coordinator.repo_root, res, prefix="discovery"
                    )
                    return res, out
                finally:
                    await cleanup()

            try:
                res, out_path = asyncio.run(_run())

                def _done() -> None:
                    if not self._finish_operation(generation):
                        return
                    status = str(res.get("status", "UNKNOWN"))
                    diag = res.get("diagnostics", {})
                    self._log(f"Discovery status={status} | saved (sanitized): {out_path}")
                    self._log(
                        f"  diagnostics: response_name={diag.get('response_name')!r}, "
                        f"msg_keys={diag.get('msg_keys')}, "
                        f"actives_scanned={diag.get('total_actives_scanned', 0)}, "
                        f"rejections={diag.get('rejection_reasons')}, "
                        f"broker_error={diag.get('broker_error')!r}"
                    )
                    for item in res.get("instruments", []):
                        self._log(
                            f"  {item['symbol']} | id={item['active_id']} | otc={item['is_otc']} | "
                            f"type={item['instrument_type']} | prec={item['precision']} | "
                            f"enabled={item['enabled']} | candle_verified={item['candle_availability_verified']}"
                        )
                    if status != "DISCOVERY_VERIFIED":
                        messagebox.showwarning(
                            "Instrument Discovery Incomplete",
                            f"Discovery completed with status {status} (count={res.get('count', 0)}).\n"
                            f"Inspect diagnostics in:\n{out_path}",
                        )

                self._dispatch_to_ui(_done)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
                err_payload = {
                    "discovered_at_utc": datetime.now(UTC).isoformat(),
                    "status": "REQUEST_FAILED",
                    "count": 0,
                    "instruments": [],
                    "diagnostics": {"broker_error": err},
                }
                err_path = save_discovery_evidence(
                    self.coordinator.repo_root, err_payload, prefix="discovery_error"
                )

                def _err() -> None:
                    self._finish_operation(generation)
                    self._log(f"Discovery failed: {err} (saved: {err_path})")
                    messagebox.showerror("Instrument Discovery Failed", err)

                self._dispatch_to_ui(_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _probe_m1_availability(self) -> None:
        """Operator-initiated bounded 10-bar M1 availability probe for the selected symbol."""
        if self._reject_if_busy():
            return
        sym = self.combo_symbol.get().strip().upper()
        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Select an authorized broker account before probing M1 availability.",
            )
            return
        from iqoption_research.market_data.instruments import InstrumentRegistry

        try:
            inst = InstrumentRegistry.get(sym)
        except Exception as exc:  # noqa: BLE001
            messagebox.showwarning(
                "Unverified Instrument",
                f"{sym} is not yet verified/registered ({exc}). Run Discover Market Instruments first.",
            )
            return

        start_iso = self.entry_start_utc.get().strip()
        from iqoption_research.market_data.sessions import parse_explicit_utc_datetime

        probe_end_ts = int(parse_explicit_utc_datetime(start_iso).timestamp()) + 600

        if not messagebox.askyesno(
            "Confirm Read-Only M1 Probe",
            f"Run bounded 10-bar M1 read-only probe for {inst.symbol} (active_id={inst.active_id}) "
            f"ending at {probe_end_ts}?",
        ):
            return

        generation = self._begin_operation("discovery")
        if generation is None:
            return

        def _worker() -> None:
            import asyncio

            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client
            from iqoption_research.market_data.instrument_discovery import save_discovery_evidence

            async def _run() -> tuple[dict[str, Any], Path]:
                client, cleanup = await _connect_live_client(
                    saved_credentials=True,
                    account_id=selected_account_id,
                )
                try:
                    res = await client.probe_candle_availability(
                        symbol=inst.symbol,
                        active_id=inst.active_id,
                        endtime=probe_end_ts,
                        size=60,
                        count=10,
                    )
                    out = save_discovery_evidence(
                        self.coordinator.repo_root, res, prefix="m1_probe"
                    )
                    return res, out
                finally:
                    await cleanup()

            try:
                res, out_path = asyncio.run(_run())

                def _done() -> None:
                    if not self._finish_operation(generation):
                        return
                    self._log(
                        f"M1 Probe [{res['symbol']} id={res['active_id']}]: {res['status']} "
                        f"(count={res.get('returned_count', 0)}) -> {out_path}"
                    )

                self._dispatch_to_ui(_done)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)

                def _err() -> None:
                    self._finish_operation(generation)
                    self._log(f"M1 Probe failed: {err}")

                self._dispatch_to_ui(_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _run_bounded_discovery_probes(self) -> None:
        """Operator-initiated bounded (<=20 bars) probes for 1 vs 1861 and 1867/1865/1862."""
        if self._reject_if_busy():
            return
        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Select an authorized broker account before running bounded discovery probes.",
            )
            return
        from iqoption_research.market_data.sessions import parse_explicit_utc_datetime

        try:
            r1_start_ts = int(
                parse_explicit_utc_datetime(self.entry_start_utc.get().strip()).timestamp()
            )
            r1_end_ts = int(
                parse_explicit_utc_datetime(self.entry_end_utc.get().strip()).timestamp()
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Invalid UTC Range", f"Enter valid Start/End UTC ISO dates: {exc}")
            return

        if not messagebox.askyesno(
            "Confirm Bounded Diagnostic Probes",
            "Run read-only 20-bar M1 probes for EURUSD ref (1) vs EURUSD_OP (1861), "
            "GBPUSD (1867), USDJPY (1865), and EURGBP (1862) near R1 start/end?\n"
            "No bulk collection, no orders, no balance switching, and no auto-registration.",
        ):
            return

        generation = self._begin_operation("discovery")
        if generation is None:
            return
        self._log("Starting bounded diagnostic probes (1 vs 1861 and 1867/1865/1862)...")

        def _worker() -> None:
            import asyncio

            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client
            from iqoption_research.market_data.instrument_discovery import save_discovery_evidence

            async def _run() -> tuple[dict[str, Any], Path]:
                client, cleanup = await _connect_live_client(
                    saved_credentials=True,
                    account_id=selected_account_id,
                )
                try:
                    res = await client.run_bounded_discovery_probes(
                        r1_start_ts=r1_start_ts, r1_end_ts=r1_end_ts, count=20
                    )
                    out = save_discovery_evidence(
                        self.coordinator.repo_root, res, prefix="probe_comparison"
                    )
                    return res, out
                finally:
                    await cleanup()

            try:
                res, out_path = asyncio.run(_run())

                def _done() -> None:
                    if not self._finish_operation(generation):
                        return
                    comp = res["eurusd_reference_vs_op_1861"]["comparison"]
                    self._log(
                        f"EURUSD 1 vs 1861: overlap={comp['overlapping_timestamps']} "
                        f"identical={comp['streams_identical_on_overlap']} "
                        f"max_diff={comp['max_ohlc_abs_diff']}"
                    )
                    for lbl, info in res["discovered_regular_assets"].items():
                        s_st = info["r1_start_probe"]["status"]
                        s_cnt = info["r1_start_probe"].get("returned_count", 0)
                        e_st = info["r1_end_probe"]["status"]
                        e_cnt = info["r1_end_probe"].get("returned_count", 0)
                        self._log(
                            f"  {lbl} (id={info['active_id']}): start={s_st} ({s_cnt}), end={e_st} ({e_cnt})"
                        )
                    self._log(f"Probe comparison saved (sanitized): {out_path}")

                self._dispatch_to_ui(_done)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)

                def _err() -> None:
                    self._finish_operation(generation)
                    self._log(f"Bounded probes failed: {err}")

                self._dispatch_to_ui(_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _selected_hr_active_ids(self) -> tuple[int, ...]:
        val = self.combo_hr_asset.get() if hasattr(self, "combo_hr_asset") else "Both (1 & 1861)"
        if "1861" in val and "Both" not in val:
            return (1861,)
        if "(1)" in val and "Both" not in val:
            return (1,)
        return (1, 1861)

    def _probe_high_res_resolutions(self) -> None:
        """Operator-initiated bounded sub-minute historical resolution probes (1s..60s, <=20 bars)."""
        if self._reject_if_busy():
            return
        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Select an authorized vault account before probing high-resolution candles.",
            )
            return
        aids = self._selected_hr_active_ids()
        recent_end = int(datetime.now(UTC).timestamp()) - 120
        older_end = recent_end - 86400
        if not messagebox.askyesno(
            "Confirm High-Res Historical Probes",
            f"Run read-only bounded (<=20 bars) probes for resolutions (1s, 5s, 10s, 15s, 30s, 60s) "
            f"on active_ids={aids}?\nNo bulk collection, no orders, no balance switching.",
        ):
            return

        generation = self._begin_operation("collection")
        if generation is None:
            return
        self._cancel_requested = False
        self._log(f"Starting high-res historical probes for active_ids={aids}...")

        def _worker() -> None:
            import asyncio

            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client
            from iqoption_research.market_data.high_res_diagnostics import (
                run_high_res_historical_probes,
                save_high_res_evidence,
            )

            async def _run() -> tuple[dict[str, Any], Path]:
                client, cleanup = await _connect_live_client(
                    saved_credentials=True, account_id=selected_account_id
                )
                try:
                    res = await run_high_res_historical_probes(
                        client,
                        recent_end_ts=recent_end,
                        older_end_ts=older_end,
                        active_ids=aids,
                        count=20,
                        progress_cb=self._log_probe_progress,
                        cancel_check=lambda: self._cancel_requested,
                    )
                    out = save_high_res_evidence(
                        self.coordinator.repo_root, res, prefix="hist_res_probe"
                    )
                    return res, out
                finally:
                    await cleanup()

            try:
                res, out_path = asyncio.run(_run())

                def _done() -> None:
                    if not self._finish_operation(generation):
                        return
                    self._log(f"High-res historical probe status={res['status']} -> {out_path}")
                    for r in res.get("results", []):
                        self._log(
                            f"  {r['symbol']} ({r['requested_active_id']}) {r['requested_timeframe_seconds']}s "
                            f"[{r.get('window', '')}]: {r['broker_status']} | count={r['returned_count']} | "
                            f"genuine_ba={r.get('genuine_bid_ask_count', 0)}"
                        )

                self._dispatch_to_ui(_done)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
                err_type = type(exc).__name__

                def _err() -> None:
                    self._finish_operation(generation)
                    self._log(f"High-res probe failed: {err_type}: {err}")
                    messagebox.showerror("High-Res Probe Error", err)

                self._dispatch_to_ui(_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _selected_live_duration_seconds(self) -> int:
        raw = self.combo_hr_duration.get() if hasattr(self, "combo_hr_duration") else "5m"
        mapping = {"5m": 300, "30m": 1800, "60m": 3600, "240m": 14400}
        return mapping.get(raw.strip(), 300)

    def _probe_5s_depth(self) -> None:
        """Operator-initiated bounded 5s historical depth probes (Oct 15, Nov 16, Nov 30)."""
        if self._reject_if_busy():
            return
        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Select an authorized vault account before running 5s depth probes.",
            )
            return
        aids = self._selected_hr_active_ids()
        if not messagebox.askyesno(
            "Confirm 5s Depth Probes",
            f"Run bounded (<=20 bars) 5s depth probes for active_ids={aids} at Oct 15, Nov 16, and Nov 30?\n"
            "Strictly read-only; no bulk collection or orders.",
        ):
            return
        generation = self._begin_operation("collection")
        if generation is None:
            return
        self._cancel_requested = False
        self._log(f"Starting 5s historical depth probes for active_ids={aids}...")

        def _worker() -> None:
            import asyncio

            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client
            from iqoption_research.market_data.high_res_diagnostics import (
                run_5s_depth_probes,
                save_high_res_evidence,
            )

            async def _run() -> tuple[dict[str, Any], Path]:
                client, cleanup = await _connect_live_client(
                    saved_credentials=True, account_id=selected_account_id
                )
                try:
                    res = await run_5s_depth_probes(
                        client,
                        active_ids=aids,
                        cancel_check=lambda: self._cancel_requested,
                    )
                    out = save_high_res_evidence(
                        self.coordinator.repo_root, res, prefix="depth_5s_probe"
                    )
                    return res, out
                finally:
                    await cleanup()

            try:
                res, out_path = asyncio.run(_run())

                def _done() -> None:
                    if not self._finish_operation(generation):
                        return
                    self._log(f"5s depth probe status={res['status']} -> {out_path}")
                    for r in res.get("results", []):
                        self._log(
                            f"  {r['symbol']} ({r['requested_active_id']}) [{r.get('window', '')}]: "
                            f"{r['broker_status']} | count={r['returned_count']}"
                        )

                self._dispatch_to_ui(_done)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)

                def _err() -> None:
                    self._finish_operation(generation)
                    self._log(f"5s depth probes failed: {err}")
                    messagebox.showerror("5s Depth Probe Error", err)

                self._dispatch_to_ui(_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _probe_s5_retention_and_plan(self) -> None:
        """Operator-initiated Nov 17-27 S5 retention discovery + incremental acquisition plan."""
        if self._reject_if_busy():
            return
        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Select an authorized vault account before running S5 retention discovery.",
            )
            return
        aids = self._selected_hr_active_ids()
        if not messagebox.askyesno(
            "Confirm S5 Retention Discovery",
            f"Run bounded (<=20 bars) S5 retention probes for Nov 17-27 on active_ids={aids}?\n"
            "Read-only; builds incremental S5+M1 acquisition plan without touching R3.",
        ):
            return
        generation = self._begin_operation("collection")
        if generation is None:
            return
        self._cancel_requested = False
        self._log(f"Starting Nov 17-27 S5 retention discovery (active_ids={aids})...")

        def _worker() -> None:
            import asyncio

            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client
            from iqoption_research.market_data.high_res_diagnostics import (
                build_s5_incremental_acquisition_plan,
                run_s5_retention_discovery,
                save_high_res_evidence,
            )

            async def _run() -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
                client, cleanup = await _connect_live_client(
                    saved_credentials=True, account_id=selected_account_id
                )
                try:
                    res = await run_s5_retention_discovery(
                        client,
                        active_ids=aids,
                        cancel_check=lambda: self._cancel_requested,
                    )
                    plan = build_s5_incremental_acquisition_plan(
                        self.coordinator.repo_root, retention_report=res
                    )
                    out_res = save_high_res_evidence(
                        self.coordinator.repo_root, res, prefix="retention_5s_discovery"
                    )
                    out_plan = save_high_res_evidence(
                        self.coordinator.repo_root, plan, prefix="s5_acquisition_plan"
                    )
                    return res, plan, out_res, out_plan
                finally:
                    await cleanup()

            try:
                res, _plan, out_res, out_plan = asyncio.run(_run())

                def _done() -> None:
                    if not self._finish_operation(generation):
                        return
                    self._log(f"S5 retention discovery {res['status']} -> {out_res}")
                    for sym, s_info in res.get("retention_summary_by_symbol", {}).items():
                        self._log(
                            f"  {sym}: avail={s_info['available_windows']} | "
                            f"unavail={s_info['unavailable_windows']} | "
                            f"earliest={s_info['earliest_available_utc']}"
                        )
                    self._log(f"Incremental S5+M1 acquisition plan saved -> {out_plan}")

                self._dispatch_to_ui(_done)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)

                def _err() -> None:
                    self._finish_operation(generation)
                    self._log(f"S5 retention discovery failed: {err}")
                    messagebox.showerror("S5 Retention Error", err)

                self._dispatch_to_ui(_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _reset_cross_res_m1_choice(self) -> None:
        if hasattr(self, "combo_hr_m1_ref"):
            self.combo_hr_m1_ref["values"] = ["Auto (Max Overlap)"]
            self.combo_hr_m1_ref.current(0)

    def _refresh_cross_res_m1_choices(self) -> None:
        if not hasattr(self, "combo_hr_m1_ref"):
            return
        aids = self._selected_hr_active_ids()
        symbol = "EURUSD" if aids[0] == 1 else "EURUSD_OP"
        from iqoption_research.market_data.cross_resolution import list_compatible_m1_references

        try:
            candidates = list_compatible_m1_references(self.coordinator.repo_root, symbol=symbol)
        except Exception:  # noqa: BLE001
            candidates = []
        values = ["Auto (Max Overlap)"] + [
            f"{c['m1_snapshot_id']} ({c['overlap_complete_minutes']}m)" for c in candidates
        ]
        current = self.combo_hr_m1_ref.get()
        self.combo_hr_m1_ref["values"] = values
        if current not in values:
            self.combo_hr_m1_ref.current(0)

    def _verify_cross_resolution(self) -> None:
        """Compare verified 5s snapshot against compatible verified M1 snapshot for selected symbol."""
        aids = self._selected_hr_active_ids()
        symbol = "EURUSD" if aids[0] == 1 else "EURUSD_OP"
        from iqoption_research.market_data.cross_resolution import (
            select_best_cross_resolution_snapshots,
            verify_5s_snapshot_against_m1_snapshot,
        )
        from iqoption_research.market_data.high_res_diagnostics import save_high_res_evidence

        selected_ref = (
            self.combo_hr_m1_ref.get().strip() if hasattr(self, "combo_hr_m1_ref") else ""
        )
        explicit_m1_id: str | None = None
        if selected_ref and not selected_ref.startswith("Auto"):
            explicit_m1_id = selected_ref.split(" (", 1)[0].strip()

        try:
            s5_id, m1_id, _ = select_best_cross_resolution_snapshots(
                self.coordinator.repo_root,
                symbol=symbol,
                m1_snapshot_id=explicit_m1_id,
            )
            res = verify_5s_snapshot_against_m1_snapshot(self.coordinator.repo_root, s5_id, m1_id)
            out_path = save_high_res_evidence(
                self.coordinator.repo_root, res, prefix="cross_resolution"
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"Cross-resolution check failed: {exc}")
            messagebox.showerror("Cross-Resolution Error", str(exc))
            return
        max_diff_disp = "N/A" if res["max_ohlc_diff"] is None else res["max_ohlc_diff"]
        self._log(
            f"Cross-resolution {symbol} ({s5_id} vs {m1_id}): status={res['status']} | "
            f"matched={res['matched_minute_buckets']} | exact={res['exact_ohlc_matches']} | "
            f"max_diff={max_diff_disp} -> {out_path}"
        )

    @staticmethod
    def _format_hms(seconds: int) -> str:
        s = max(0, int(seconds))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"

    def _apply_live_status(self, st: dict[str, Any]) -> None:
        status_val = str(st.get("status") or "IN_PROGRESS")
        pct = float(st.get("progress_pct") or 0.0)
        el_s = int(st.get("elapsed_seconds") or 0)
        rem_s = int(st.get("remaining_seconds") or 0)
        conn_state = str(st.get("connection_state") or "UNKNOWN")
        rec_attempts = int(st.get("reconnect_attempts") or 0)
        total_rx = int(st.get("total_updates") or 0)
        persisted = int(st.get("persisted_updates") or 0)
        last_rx = str(st.get("last_received_utc") or "--")

        if status_val == "OBSERVATION_COMPLETE":
            color = "#1e6b20"
            badge = f"OBSERVATION_COMPLETE ({pct:.1f}%)"
        elif status_val == "OBSERVATION_FAILED":
            color = "#a82315"
            badge = f"OBSERVATION_FAILED ({conn_state})"
        elif status_val in {"CANCELLED", "EMPTY_OBSERVATION", "RECONNECTING"}:
            color = "#b35900"
            badge = (
                f"RECONNECTING (attempt {rec_attempts})"
                if status_val == "RECONNECTING"
                else f"{status_val} ({pct:.1f}%)"
            )
        else:
            color = "#17324d"
            badge = f"LIVE OBS {pct:.1f}% | {conn_state}"

        self.lbl_status_badge.config(text=badge, foreground=color)
        self.lbl_elapsed.config(
            text=f"Elapsed: {self._format_hms(el_s)} | Remaining: {self._format_hms(rem_s)}"
        )
        self.progress_bar["value"] = pct
        by_inst = st.get("by_instrument")
        if isinstance(by_inst, dict) and by_inst:
            inst_txt = " | ".join(
                f"{v.get('symbol')}: {v.get('total_updates', 0)}/{v.get('persisted_updates', 0)}"
                for v in by_inst.values()
            )
            self.lbl_candles.config(text=inst_txt)
        else:
            self.lbl_candles.config(text=f"{total_rx} rx / {persisted} persisted")
        self.lbl_cursor.config(text=f"{conn_state} | reconnects={rec_attempts}")
        self.lbl_receipts.config(text=f"last={last_rx}")

    def _observe_live_candle_updates(self) -> None:
        """Operator-initiated bounded passive live candle-generated observation."""
        if self._reject_if_busy():
            return
        selected_account_label = self.combo_account.get()
        selected_account_id = self._accounts_map.get(selected_account_label)
        if not selected_account_id:
            messagebox.showerror(
                "Account Required",
                "Select an authorized vault account before observing live candle updates.",
            )
            return
        aids = self._selected_hr_active_ids()
        is_sync = len(aids) > 1
        aid = aids[0]
        dur_sec = self._selected_live_duration_seconds()
        dur_min = dur_sec // 60
        target_desc = f"active_ids={aids} (synchronized)" if is_sync else f"active_id={aid}"
        if not messagebox.askyesno(
            "Confirm Live Observation",
            f"Passively observe live candle-generated updates for {target_desc} for {dur_min}m ({dur_sec}s)?\n"
            "Persists every update to data/live_observations/. Click Stop / Pause anytime to end early.",
        ):
            return

        generation = self._begin_operation("collection")
        if generation is None:
            return
        self._cancel_requested = False
        for attr in (
            "lbl_job_id",
            "lbl_cursor",
            "lbl_range_req",
            "lbl_candles",
            "lbl_duplicates",
            "lbl_conflicts",
            "lbl_intervals",
            "lbl_receipts",
        ):
            lbl = getattr(self, attr, None)
            if lbl is not None:
                lbl.config(text="--")
        self.progress_bar["value"] = 0.0
        self.lbl_status_badge.config(text="LIVE OBS CONNECTING...", foreground="#17324d")
        self.lbl_elapsed.config(text=f"Elapsed: 00:00:00 | Remaining: {self._format_hms(dur_sec)}")
        self._log(
            f"Starting {dur_sec}s passive live candle-generated observation ({target_desc})..."
        )

        def _worker() -> None:
            import asyncio

            from iqoption_research.cli.commands.backfill_cmd import _connect_live_client
            from iqoption_research.market_data.high_res_diagnostics import (
                observe_live_candle_updates,
                observe_synchronized_live_candles,
                save_high_res_evidence,
            )

            async def _run() -> tuple[dict[str, Any], Path]:
                client, cleanup = await _connect_live_client(
                    saved_credentials=True, account_id=selected_account_id
                )
                try:
                    if is_sync:
                        res = await observe_synchronized_live_candles(
                            client,
                            active_ids=tuple(aids),
                            size=60,
                            duration_seconds=dur_sec,
                            root=self.coordinator.repo_root,
                            reconnect_factory=lambda: _connect_live_client(
                                saved_credentials=True, account_id=selected_account_id
                            ),
                            status_cb=self._dispatch_live_status,
                            cancel_check=lambda: self._cancel_requested,
                        )
                        out = save_high_res_evidence(
                            self.coordinator.repo_root, res, prefix="live_sync_obs"
                        )
                    else:
                        res = await observe_live_candle_updates(
                            client,
                            active_id=aid,
                            size=60,
                            duration_seconds=dur_sec,
                            root=self.coordinator.repo_root,
                            reconnect_factory=lambda: _connect_live_client(
                                saved_credentials=True, account_id=selected_account_id
                            ),
                            status_cb=self._dispatch_live_status,
                            cancel_check=lambda: self._cancel_requested,
                        )
                        out = save_high_res_evidence(
                            self.coordinator.repo_root, res, prefix="live_candle_obs"
                        )
                    return res, out
                finally:
                    await cleanup()

            try:
                res, out_path = asyncio.run(_run())

                def _done() -> None:
                    if not self._finish_operation(generation):
                        return
                    if is_sync:
                        sess = res.get("sessions", {})
                        by_inst = {
                            k: {
                                "symbol": v.get("symbol"),
                                "total_updates": v.get("total_updates", 0),
                                "persisted_updates": v.get("persisted_updates", 0),
                            }
                            for k, v in sess.items()
                        }
                        tot_rx = sum(v.get("total_updates", 0) for v in sess.values())
                        tot_p = sum(v.get("persisted_updates", 0) for v in sess.values())
                        self._apply_live_status({
                            "status": res["status"],
                            "elapsed_seconds": dur_sec
                            if res["status"] == "OBSERVATION_COMPLETE"
                            else 0,
                            "remaining_seconds": 0
                            if res["status"] == "OBSERVATION_COMPLETE"
                            else dur_sec,
                            "progress_pct": 100.0
                            if res["status"] == "OBSERVATION_COMPLETE"
                            else float(self.progress_bar["value"]),
                            "total_updates": tot_rx,
                            "persisted_updates": tot_p,
                            "by_instrument": by_inst,
                            "connection_state": res["status"],
                            "reconnect_attempts": res.get("session_reconnect_attempts", 0),
                            "last_received_utc": res.get("ended_at_utc"),
                        })
                        inst_summary = " | ".join(
                            f"{v['symbol']}: rx={v['total_updates']}, persisted={v['persisted_updates']}, "
                            f"chunks={len(v.get('chunk_files', []))}"
                            for v in sess.values()
                        )
                        self._log(
                            f"Synchronized live observation {res['status']}: {inst_summary} | "
                            f"reconnects={res.get('session_reconnect_attempts', 0)} | "
                            f"campaign={res.get('campaign_dir')} | evidence={out_path}"
                        )
                    else:
                        self._apply_live_status({
                            "status": res["status"],
                            "elapsed_seconds": dur_sec
                            if res["status"] == "OBSERVATION_COMPLETE"
                            else 0,
                            "remaining_seconds": 0
                            if res["status"] == "OBSERVATION_COMPLETE"
                            else dur_sec,
                            "progress_pct": 100.0
                            if res["status"] == "OBSERVATION_COMPLETE"
                            else float(self.progress_bar["value"]),
                            "total_updates": res["total_updates"],
                            "persisted_updates": res.get("persisted_updates", res["total_updates"]),
                            "connection_state": res["status"],
                            "reconnect_attempts": res.get("session_reconnect_attempts", 0),
                            "last_received_utc": res.get("last_received_utc"),
                        })
                        self._log(
                            f"Live observation {res['status']}: updates={res['total_updates']} | "
                            f"persisted={res.get('persisted_updates', res['total_updates'])} | "
                            f"partial={res['partial_updates_count']} | completed={res['completed_updates_count']} | "
                            f"price_changes={res['price_change_updates_count']} | "
                            f"genuine_bid_ask={res['genuine_bid_ask_updates_count']} | "
                            f"reconnects={res.get('session_reconnect_attempts', 0)} | "
                            f"chunks={len(res.get('chunk_files', []))} -> {out_path}"
                        )

                self._dispatch_to_ui(_done)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
                err_type = type(exc).__name__

                def _err() -> None:
                    self._finish_operation(generation)
                    self.lbl_status_badge.config(text="OBSERVATION_FAILED", foreground="#a82315")
                    self._log(f"Live observation failed: {err_type}: {err}")
                    messagebox.showerror("Live Observation Error", err)

                self._dispatch_to_ui(_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _latest_high_res_evidence_file(self) -> Path | None:
        from iqoption_research.market_data.high_res_diagnostics import DEFAULT_HIGH_RES_EVIDENCE_DIR

        base = self.coordinator.repo_root / DEFAULT_HIGH_RES_EVIDENCE_DIR
        if not base.is_dir():
            return None
        files = sorted(base.glob("*.json"), reverse=True)
        return files[0] if files else None

    def _view_high_res_evidence(self) -> None:
        latest = self._latest_high_res_evidence_file()
        if latest is None:
            messagebox.showinfo(
                "No Diagnostic Evidence",
                "No high-resolution diagnostic files found under data/discovery_evidence/high_resolution/.",
            )
            return
        win = tk.Toplevel(self.dashboard.window)
        win.title(f"High-Res Diagnostic Evidence — {latest.name}")
        win.geometry("760x520")
        txt = tk.Text(win, wrap="word", font=("Consolas", 9))
        txt.pack(fill="both", expand=True)
        txt.insert("1.0", latest.read_text(encoding="utf-8"))
        txt.configure(state="disabled")

    def _export_high_res_evidence(self) -> None:
        from tkinter import filedialog

        latest = self._latest_high_res_evidence_file()
        if latest is None:
            messagebox.showinfo(
                "No Diagnostic Evidence",
                "No high-resolution diagnostic files found to export.",
            )
            return
        dest = filedialog.asksaveasfilename(
            defaultextension=".json",
            initialfile=latest.name,
            filetypes=[("JSON files", "*.json")],
        )
        if not dest:
            return
        Path(dest).write_text(latest.read_text(encoding="utf-8"), encoding="utf-8")
        self._log(f"Exported high-res evidence to: {dest}")
        messagebox.showinfo("Evidence Exported", f"Exported to:\n{dest}")

    def _on_collection_progress(
        self, prog: CollectionProgress, generation: int, job_id: str
    ) -> None:
        if self._is_current_worker_result(generation, job_id):
            self._update_progress_display(prog)

    def _on_collection_completed(self, prog: CollectionProgress, generation: int) -> None:
        if not self._is_current_worker_result(generation, prog.job_id):
            return
        self._update_progress_display(prog)
        self._finish_operation(generation)

        if prog.status in (
            CollectionStatus.CANCELLED,
            CollectionStatus.PARTIALLY_COLLECTED,
            CollectionStatus.INTERRUPTED,
        ):
            self._log(f"Collection stopped with status: {prog.status.value}. Resume available.")
        elif prog.status == CollectionStatus.COMPLETED_VERIFIED:
            self._log(
                "Collection successfully finished and verified complete! Ready for snapshot registration."
            )
            messagebox.showinfo(
                "Collection Complete",
                f"Job {prog.job_id} successfully completed with full verified coverage!",
            )

    def _on_collection_failed(self, err_msg: str, generation: int, job_id: str) -> None:
        if not self._is_current_worker_result(generation, job_id):
            return
        self._finish_operation(generation)
        self.lbl_status_badge.config(text="ERROR / FAILED", foreground="#a82315")
        self._log(f"Collection halted due to error: {err_msg}")
        messagebox.showerror("Collection Stopped", f"Collection stopped with error:\n{err_msg}")

    def _verify_and_snapshot(self) -> None:
        if not self.current_job_id:
            messagebox.showwarning("Verify Error", "No collection job selected to verify.")
            return

        if self._reject_if_busy():
            return

        block_reason = self._unverified_otc_block_reason(self.current_job_id)
        if block_reason:
            self._log(f"Verification/snapshot blocked: {block_reason}")
            messagebox.showwarning("Verified Snapshot Disabled", block_reason)
            return

        job_id = self.current_job_id
        generation = self._begin_operation("verification")
        if generation is None:
            return
        self._verify_cancel_requested = False
        self._op_start_time = time.monotonic()
        self.lbl_status_badge.config(text="VERIFYING...", foreground="#17324d")
        self.progress_bar["value"] = 0.0
        self._log(f"Starting background integrity verification for job {job_id}...")

        self._worker_thread = threading.Thread(
            target=self._run_verification_thread,
            args=(job_id, generation),
            daemon=True,
        )
        self._worker_thread.start()

    def _run_verification_thread(self, job_id: str, generation: int) -> None:
        from iqoption_research.market_data.collection_engine import VerificationProgress

        last_ui_vp_time = 0.0

        def progress_cb(vp: VerificationProgress) -> None:
            nonlocal last_ui_vp_time
            now = time.monotonic()
            if (
                now - last_ui_vp_time >= 0.05
                or abs(vp.percent_complete - 100.0) < 1e-6
                or vp.receipts_checked == 0
            ):
                last_ui_vp_time = now
                self._dispatch_to_ui(lambda: self._on_verification_progress(vp, generation, job_id))

        try:
            report = self.coordinator.verify_job_integrity(
                job_id,
                cancel_token=lambda: self._verify_cancel_requested,
                progress_cb=progress_cb,
            )
            self._dispatch_to_ui(
                lambda: self._on_verification_completed(job_id, report, generation)
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            logger.error("Verification worker error: %s", err_msg)
            self._dispatch_to_ui(lambda: self._on_verification_failed(job_id, err_msg, generation))

    def _on_verification_progress(
        self, vp: Any, generation: int = 0, job_id: str | None = None
    ) -> None:
        if not self._is_current_worker_result(generation, job_id):
            return
        self.progress_bar["value"] = vp.percent_complete
        self.lbl_receipts.config(text=f"{vp.receipts_checked:,} / {vp.total_receipts:,}")
        self.lbl_candles.config(text=f"{vp.candles_verified:,}")
        self.lbl_status_badge.config(text=f"VERIFYING ({vp.percent_complete:.0f}%)")
        self.lbl_cursor.config(text=f"Files: {vp.files_checked} | {vp.current_operation}")
        elapsed_sec = int(vp.elapsed_seconds)
        hours = elapsed_sec // 3600
        minutes = (elapsed_sec % 3600) // 60
        seconds = elapsed_sec % 60
        self.lbl_elapsed.config(text=f"Elapsed: {hours:02d}:{minutes:02d}:{seconds:02d}")

    def _log_verification_summary(self, job_id: str, report: dict[str, Any]) -> None:
        """Display concise summaries instead of dumping thousands of timestamps."""
        verified = report.get("verified", False)
        status_label = "VERIFIED COMPLETE" if verified else f"INCOMPLETE ({report.get('status')})"
        symbol = report.get("symbol", "--")
        candles = report.get("unique_verified_candles", 0)
        receipt_sum = report.get("receipt_candles_sum", 0)
        rcpts = report.get("receipt_count", 0)
        legacy = report.get("legacy_receipt_count", 0)
        completed_ivs = report.get("completed_intervals", 0)
        total_ivs = report.get("total_intervals", 0)
        gaps = report.get("coverage_gaps_count", 0)
        errors = report.get("errors", [])
        prov = ", ".join(report.get("provenance_status", [])) or "None"

        self._log(
            f"--- Verification Summary for {job_id} ---\n"
            f"Result: {status_label} | Symbol: {symbol}\n"
            f"Candles: {candles:,} unique verified (receipt sum: {receipt_sum:,})\n"
            f"Receipts: {rcpts} valid ({legacy} legacy) | Intervals: {completed_ivs}/{total_ivs} completed\n"
            f"Coverage Gaps: {gaps} | Provenance: {prov}\n"
            f"Errors: {len(errors)}" + (f" ({'; '.join(errors[:3])})" if errors else "")
        )

    def _on_verification_completed(
        self, job_id: str, report: dict[str, Any], generation: int = 0
    ) -> None:
        if not self._is_current_worker_result(generation, job_id):
            return
        self._last_verification_report = report
        if hasattr(self, "btn_export_report"):
            self.btn_export_report.config(state="normal")

        self._log_verification_summary(job_id, report)

        status = report.get("status")
        if status == "CANCELLED":
            self._finish_operation(generation)
            self.lbl_status_badge.config(text="CANCELLED", foreground="#b35900")
            self._log(f"Verification of job {job_id} was cancelled by operator.")
            return

        # Gap-aware research snapshot eligibility for PARTIALLY_COLLECTED jobs.
        # The policy lives in one place so the panel and the backend never drift.
        if gap_aware_development_eligible(report):
            if messagebox.askyesno(
                "Gap-Aware Research Snapshot",
                "This job has confirmed source gaps and eligible provenance. "
                "Create a gap-aware development research snapshot?\n\n"
                "The original collection stays PARTIALLY_COLLECTED. Missing candles "
                "stay missing and are recorded as gaps; nothing is interpolated.",
            ):
                self._start_snapshot_worker(job_id, report, generation)
            else:
                self._finish_operation(generation)
            return
        if not report.get("verified"):
            self._finish_operation(generation)
            self.lbl_status_badge.config(text=status or "UNVERIFIED", foreground="#a82315")
            msg = (
                f"Job {job_id} could not be verified complete.\n"
                f"Status: {status}\n"
                f"Completed Intervals: {report.get('completed_intervals')} / {report.get('total_intervals')}\n"
                f"Errors: {report.get('errors')}"
            )
            messagebox.showwarning("Verification Incomplete", msg)
            return

        self.lbl_status_badge.config(text="COMPLETED_VERIFIED", foreground="#1e6b20")
        self.progress_bar["value"] = 100.0

        # Verified complete! Offer automatic snapshot registration
        if messagebox.askyesno(
            "Integrity Verified",
            f"Job {job_id} is verified complete!\n\n"
            f"Unique Verified Candles: {report.get('unique_verified_candles', 0):,}\n"
            f"Receipt Candles: {report.get('receipt_candles_sum', 0):,}\n"
            f"Receipts: {report.get('receipt_count', 0):,}\n\n"
            "Would you like to register an immutable research dataset snapshot now?",
        ):
            self._start_snapshot_worker(job_id, report, generation)
        else:
            self._finish_operation(generation)

    def _on_verification_failed(self, job_id: str, err_msg: str, generation: int = 0) -> None:
        if not self._is_current_worker_result(generation, job_id):
            return
        self._finish_operation(generation)
        self.lbl_status_badge.config(text="VERIFICATION FAILED", foreground="#a82315")
        self._log(f"Verification failed for job {job_id}: {err_msg}")
        messagebox.showerror("Verification Error", f"Verification failed:\n{err_msg}")

    def _start_snapshot_worker(
        self, job_id: str, report: dict[str, Any], generation: int = 0
    ) -> None:
        # The verification generation keeps ownership of the slot: registering
        # the snapshot continues that operation rather than starting a new one.
        self._operation_cancels_job = False
        self._set_controls_state("snapshot")
        self.lbl_status_badge.config(text="CREATING SNAPSHOT...", foreground="#17324d")
        self._log(f"Registering immutable research snapshot for job {job_id} in background...")

        self._worker_thread = threading.Thread(
            target=self._run_snapshot_thread,
            args=(job_id, report, generation),
            daemon=True,
        )
        self._worker_thread.start()

    def _run_snapshot_thread(
        self, job_id: str, report: dict[str, Any], generation: int = 0
    ) -> None:
        try:
            snap = self.coordinator.create_snapshot_for_job(job_id, integrity=report)
            self._dispatch_to_ui(lambda: self._on_snapshot_completed(job_id, snap, generation))
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            logger.error("Snapshot worker error: %s", err_msg)
            self._dispatch_to_ui(lambda: self._on_snapshot_failed(job_id, err_msg, generation))

    def _on_snapshot_completed(self, job_id: str, snap: Any, generation: int = 0) -> None:
        if not self._is_current_worker_result(generation, job_id):
            return
        self._finish_operation(generation)
        self.lbl_status_badge.config(text="SNAPSHOT REGISTERED", foreground="#1e6b20")
        snap_id = snap.manifest.snapshot_id
        self._log(f"Created immutable research snapshot: {snap_id}")
        self._refresh_jobs(select_job_id=job_id)
        lab = getattr(self.dashboard, "laboratory", None)
        if lab is not None and hasattr(lab, "refresh"):
            with contextlib.suppress(Exception):
                lab.refresh(select_snapshot_id=snap_id)
        data_lib = getattr(self.dashboard, "data_library", None)
        if data_lib is not None and hasattr(data_lib, "refresh"):
            with contextlib.suppress(Exception):
                data_lib.refresh(select_snapshot_id=snap_id)
        jobs_panel = getattr(self.dashboard, "collection_jobs", None)
        if jobs_panel is not None and hasattr(jobs_panel, "refresh"):
            with contextlib.suppress(Exception):
                jobs_panel.refresh()
        ov_refresh = getattr(self.dashboard, "refresh_overview", None)
        if callable(ov_refresh):
            with contextlib.suppress(Exception):
                ov_refresh()
        ws = getattr(self.dashboard, "workstation", None)
        if ws is not None and hasattr(ws, "refresh"):
            with contextlib.suppress(Exception):
                ws.refresh()
        messagebox.showinfo(
            "Snapshot Registered",
            f"Snapshot successfully created:\n{snap_id}\nCandles: {snap.manifest.total_candles:,}",
        )

    def _on_snapshot_failed(self, job_id: str, err_msg: str, generation: int = 0) -> None:
        if not self._is_current_worker_result(generation, job_id):
            return
        self._finish_operation(generation)
        self.lbl_status_badge.config(text="SNAPSHOT FAILED", foreground="#a82315")
        self._log(f"Snapshot registration failed: {err_msg}")
        messagebox.showerror("Snapshot Error", f"Failed registering snapshot:\n{err_msg}")

    def _export_report(self) -> None:
        if not self._last_verification_report:
            messagebox.showinfo("Export Report", "No verification report available to export.")
            return

        job_id = self._last_verification_report.get("job_id", "job")
        default_name = f"integrity_report_{job_id}.json"
        path = filedialog.asksaveasfilename(
            parent=self.dashboard.window,
            title="Export Verification Integrity Report",
            defaultextension=".json",
            initialfile=default_name,
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if path:
            try:
                Path(path).write_text(
                    json.dumps(self._last_verification_report, indent=2, default=str),
                    encoding="utf-8",
                )
                self._log(f"Exported full verification report to {path}")
                messagebox.showinfo("Export Complete", f"Report saved successfully to:\n{path}")
            except Exception as exc:  # noqa: BLE001
                self._log(f"Export failed: {exc}")
                messagebox.showerror("Export Failed", f"Could not save report:\n{exc}")
