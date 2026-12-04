"""Native Tk/ttk research dashboard. All automatic work is local and offline."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import tkinter as tk
import webbrowser
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any
from zoneinfo import ZoneInfo

from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel
from iqoption_research.desktop.collection_jobs_panel import CollectionJobsPanel
from iqoption_research.desktop.core import STUDY, require_slot, slot_used, slots
from iqoption_research.desktop.data_library_panel import DataLibraryPanel
from iqoption_research.desktop.diagnostics_panel import ModelDiagnosticsPanel
from iqoption_research.desktop.execution_center_panel import ExecutionCenterPanel
from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel
from iqoption_research.desktop.overview_panel import OverviewPanel, read_overview_snapshot
from iqoption_research.desktop.process import SessionProcess, refresh
from iqoption_research.desktop.settings_panel import SettingsPanel
from iqoption_research.desktop.shadow_panel import ShadowEvaluationPanel
from iqoption_research.desktop.theme import (
    HEADER_HEIGHT,
    MIN_WINDOW,
    SIDEBAR_WIDTH,
    SPACING,
    apply_dark_surface_recursive,
    apply_styles,
)
from iqoption_research.desktop.widgets import NavItem, StatusChip
from iqoption_research.desktop.windows import DashboardMutex
from iqoption_research.desktop.workstation import WorkstationPanels
from iqoption_research.desktop_observation.journal import SidecarJournal
from iqoption_research.desktop_observation.service import DesktopObservationService
from iqoption_research.ml.forward_evaluation import export_forward_evidence
from iqoption_research.research.daily_research import (
    FROZEN_REFERENCES,
    build_daily_research_plan,
    run_daily_research_update,
)
from iqoption_research.research.prospective_eval import UnverifiedOutcomeProvenanceError
from iqoption_research.research.prospective_pilot import (
    PilotStudySpecification,
    ProspectivePilotError,
)


class Dashboard:
    def __init__(self, window: tk.Tk, root: Path) -> None:
        self.window, self.root = window, root
        self.process = SessionProcess(root)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="offline-audit")
        self.pending: Future[dict[str, Any]] | None = None
        self._overview_refresh_pending = False
        self._daily_plan_future: Future[dict[str, Any]] | None = None
        self._daily_plan: dict[str, Any] | None = None
        self._daily_preview_requested = False
        self._daily_cancel = threading.Event()
        self._daily_thread: threading.Thread | None = None
        # Queue the authoritative offline audit before any panel queues its own
        # executor work, so startup evidence is not blocked behind tab scans.
        self.refresh()
        self.snapshot: dict[str, Any] | None = None
        self.degraded_panels: set[str] = set()
        self.launch_requested = False
        self.closing = False
        self.last_session = ""
        self.schedule_text = ""
        self.local_zone = ZoneInfo("Africa/Casablanca")
        self.desktop_observation = DesktopObservationService.from_environment(
            journal=SidecarJournal(root / "data" / "desktop_observation")
        )
        window.title("IQOPTION · Research Workstation")
        window.geometry(f"1366x{min(768, max(700, window.winfo_screenheight() - 80))}")
        window.minsize(*MIN_WINDOW)
        apply_styles(window)

        shell = ttk.Frame(window, style="TFrame")
        shell.pack(fill="both", expand=True)

        # --- Left Sidebar Navigation -----------------------------------------
        self.sidebar = ttk.Frame(shell, style="Nav.TFrame", width=SIDEBAR_WIDTH)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        ttk.Frame(shell, style="Border.TFrame", width=1).pack(side="left", fill="y")

        brand = ttk.Frame(
            self.sidebar,
            style="Nav.TFrame",
            padding=(SPACING["l"], SPACING["l"], SPACING["m"], SPACING["m"]),
        )
        brand.pack(fill="x")
        ttk.Label(brand, text="IQ RESEARCH", style="NavTitle.TLabel").pack(anchor="w")
        ttk.Label(brand, text="Workstation v2", style="NavSub.TLabel").pack(anchor="w")

        self.nav_buttons: dict[str, NavItem] = {}
        self._workspaces: dict[str, tk.Widget] = {}
        self.active_section = "Overview"

        ttk.Label(self.sidebar, text="WORKSPACES", style="NavGroup.TLabel").pack(
            anchor="w", padx=SPACING["l"], pady=(SPACING["s"], SPACING["xs"])
        )
        workspace_sections = (
            ("Overview", "▪"),
            ("Data Collection", "◫"),
            ("Data Library", "⛁"),
            ("AI Research", "◈"),
            ("Live Testing", "◉"),
            ("Reports", "▤"),
        )
        for name, icon in workspace_sections:
            item = NavItem(self.sidebar, name, icon, self._nav_cmd(name))
            item.pack(fill="x", pady=1)
            self.nav_buttons[name] = item

        ttk.Label(self.sidebar, text="SYSTEM", style="NavGroup.TLabel").pack(
            anchor="w", padx=SPACING["l"], pady=(SPACING["l"], SPACING["xs"])
        )
        system_sections = (
            ("Accounts", "◎"),
            ("Settings", "⚙"),
            ("Diagnostics", "⌖"),
        )
        for name, icon in system_sections:
            item = NavItem(self.sidebar, name, icon, self._nav_cmd(name))
            item.pack(fill="x", pady=1)
            self.nav_buttons[name] = item

        nav_footer = ttk.Frame(
            self.sidebar, style="Nav.TFrame", padding=(SPACING["l"], SPACING["m"])
        )
        nav_footer.pack(side="bottom", fill="x")
        ttk.Label(nav_footer, text="Research-Only Mode", style="NavFooter.TLabel").pack(anchor="w")
        ttk.Label(nav_footer, text="Genuine Execution Disabled", style="NavFooter.TLabel").pack(
            anchor="w"
        )

        # --- Right Column: Global Header + Workspace Host --------------------
        right_col = ttk.Frame(shell, style="TFrame")
        right_col.pack(side="left", fill="both", expand=True)

        self.header = ttk.Frame(
            right_col,
            style="Header.TFrame",
            height=HEADER_HEIGHT,
            padding=(SPACING["l"], SPACING["s"]),
        )
        self.header.pack(fill="x")
        self.header.pack_propagate(False)
        ttk.Frame(right_col, style="Border.TFrame", height=1).pack(fill="x")

        # Header left: Asset/TF, Connection, Masked Account
        hdr_left = ttk.Frame(self.header, style="Header.TFrame")
        hdr_left.pack(side="left", fill="y")
        self.hdr_asset = ttk.Label(hdr_left, text="EURUSD · M1", style="Header.TLabel")
        self.hdr_asset.pack(side="left", padx=(0, SPACING["m"]))
        self.hdr_conn = StatusChip(hdr_left, "DISCONNECTED", state="neutral")
        self.hdr_conn.pack(side="left", padx=(0, SPACING["m"]))
        self.hdr_account = ttk.Label(hdr_left, text="Account: None", style="HeaderSecondary.TLabel")
        self.hdr_account.pack(side="left")

        # Header right: Research-only status + compact clock
        hdr_right = ttk.Frame(self.header, style="Header.TFrame")
        hdr_right.pack(side="right", fill="y")
        self.hdr_authority = StatusChip(
            hdr_right,
            "Research Only · Execution Disabled",
            state="warning",
        )
        self.hdr_authority.pack(side="left", padx=(0, SPACING["m"]))
        self.clock = ttk.Label(hdr_right, text="", style="HeaderSecondary.TLabel")
        self.clock.pack(side="left")

        # Hidden compatibility labels (not packed into the main shell)
        self.system_status = ttk.Label(
            right_col, text="Accounts and collector: loading offline state…"
        )
        self.subsystem_status = ttk.Label(
            right_col, text="Research subsystems: loading offline state…"
        )
        self.state = ttk.Label(right_col, text="Loading offline audit…")

        # --- Workspace Stack -------------------------------------------------
        self.workspace_host = ttk.Frame(right_col, style="TFrame")
        self.workspace_host.pack(fill="both", expand=True)

        # 1. Overview
        self.overview_panel = OverviewPanel(
            self.workspace_host,
            on_navigate=self.navigate,
            on_preview_daily=self.preview_daily_update,
            on_run_daily=self.start_daily_update,
            on_cancel_daily=self.cancel_daily_update,
            on_view_evidence=self.view_latest_evidence,
            on_export_evidence=self.export_daily_evidence,
        )
        self._workspaces["Overview"] = self.overview_panel
        self._overview_future: Future[dict[str, Any]] | None = None

        # 2. Data Collection (Historical Backfill + Continuous Live Collection)
        self.collection_notebook = ttk.Notebook(self.workspace_host)
        self._workspaces["Data Collection"] = self.collection_notebook
        self.collection_center = CollectionCenterPanel(self, self.collection_notebook)
        # Rename tab to "Historical Backfill"
        self.collection_notebook.tab(0, text="Historical Backfill")

        # 3. Data Library & 7. Accounts (from WorkstationPanels)
        self.workstation_notebook = ttk.Notebook(self.workspace_host)
        self.accounts_notebook = ttk.Notebook(self.workspace_host)
        self.data_library = DataLibraryPanel(self.workspace_host, dashboard=self)
        self.workstation = WorkstationPanels(
            self,
            self.workstation_notebook,
            account_notebook=self.accounts_notebook,
            collector_notebook=self.collection_notebook,
        )
        self.collection_jobs = CollectionJobsPanel(self.collection_notebook, dashboard=self)
        self.collection_notebook.add(self.collection_jobs, text="Collection Jobs")
        self._workspaces["Accounts"] = self.accounts_notebook
        self._workspaces["Data Library"] = self.data_library

        # 4. AI Research
        self.ai_notebook = ttk.Notebook(self.workspace_host)
        self._workspaces["AI Research"] = self.ai_notebook
        self.laboratory = ModelLaboratoryPanel(self, self.ai_notebook)

        # 5. Live Testing
        self.live_notebook = ttk.Notebook(self.workspace_host)
        self._workspaces["Live Testing"] = self.live_notebook
        self.shadow_evaluation = ShadowEvaluationPanel(self, self.live_notebook)
        self.execution_center = ExecutionCenterPanel(self, self.live_notebook)

        # 6. Reports (Legacy Phase 38 Evaluation + Session Reports)
        self.reports_notebook = ttk.Notebook(self.workspace_host)
        self._workspaces["Reports"] = self.reports_notebook
        phase_body = ttk.Frame(self.reports_notebook, padding=12)
        self.identity = ttk.Label(phase_body, text="Verifying immutable study and both anchors…")
        self.identity.pack(anchor="w", pady=4)
        self.next_slot = ttk.Label(phase_body)
        self.next_slot.pack(anchor="w", pady=4)
        self.market = ttk.Label(
            phase_body,
            text=(
                "Broker connection: NOT PROBED offline. Regular EURUSD only; no OTC substitution. "
                "Calendar eligibility does not verify broker availability."
            ),
            wraplength=1100,
        )
        self.market.pack(anchor="w", pady=4)
        self.wallet = ttk.Label(phase_body, text="Wallet: UNKNOWN (no live verification)")
        self.wallet.pack(anchor="w", pady=4)
        controls = ttk.Frame(phase_body)
        controls.pack(fill="x", pady=10)
        self.start_button = ttk.Button(controls, text="Start Observation", command=self.start)
        self.start_button.pack(side="left")
        self.start_button.state(["disabled"])
        self.stop_button = ttk.Button(controls, text="Stop / Cancel", command=self.stop)
        self.stop_button.pack(side="left", padx=8)
        self.stop_button.state(["disabled"])
        self.refresh_button = ttk.Button(controls, text="Refresh offline", command=self.refresh)
        self.refresh_button.pack(side="left")
        self.saved = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            controls,
            text="Use saved Windows Vault credentials for this session",
            variable=self.saved,
        ).pack(side="left", padx=16)
        self.progress = ttk.Progressbar(phase_body, maximum=100)
        self.progress.pack(fill="x", pady=(0, 10))
        evaluation = ttk.Notebook(phase_body)
        evaluation.pack(fill="both", expand=True)
        self.reports_notebook.add(phase_body, text="Legacy Phase 38 Evaluation")
        self.overview = self.text_tab(self.reports_notebook, "Legacy Overview Log")
        self.audit = self.text_tab(evaluation, "Sessions & wallet audit")
        self.recovery = self.text_tab(evaluation, "Missing labels / recovery preview")
        self.schedule = self.text_tab(evaluation, "Registered slots")
        self.details = self.text_tab(evaluation, "Verified offline report")

        # 8. Settings
        self.settings_panel = SettingsPanel(self.workspace_host, root)
        self._workspaces["Settings"] = self.settings_panel

        # 9. Diagnostics
        self.diagnostics_notebook = ttk.Notebook(self.workspace_host)
        self._workspaces["Diagnostics"] = self.diagnostics_notebook
        self.model_diagnostics = ModelDiagnosticsPanel(self, self.diagnostics_notebook)

        # Apply dark theme to all legacy raw Tk widgets (Text, Listbox, Canvas)
        apply_dark_surface_recursive(self.workspace_host)

        self.navigate("Overview")
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        self.tick()

    def _nav_cmd(self, section: str) -> Any:
        return lambda: self.navigate(section)

    def navigate(self, section: str) -> None:
        """Switch the active workspace in the main content area."""
        if section not in self._workspaces:
            return
        for name, widget in self._workspaces.items():
            widget.pack_forget()
            btn = self.nav_buttons.get(name)
            if btn is not None:
                btn.set_active(name == section)
        self._workspaces[section].pack(fill="both", expand=True)
        self.active_section = section

    def text_tab(self, notebook: ttk.Notebook, title: str) -> tk.Text:
        frame = ttk.Frame(notebook, padding=8)
        notebook.add(frame, text=title)
        text = tk.Text(
            frame,
            wrap="word",
            font=("Consolas", 11),
            relief="flat",
            background="#ffffff",
            foreground="#20364a",
            padx=14,
            pady=12,
        )
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        text.configure(state="disabled")
        return text

    @staticmethod
    def write(widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", value)
        widget.yview_moveto(0)
        widget.configure(state="disabled")

    def _safe_panel_tick(self, name: str, panel: Any) -> bool:
        """Keep one degraded panel from blocking navigation or the timer loop."""
        try:
            panel.tick()
        except Exception as exc:  # noqa: BLE001 - isolate per-panel failures
            self.degraded_panels.add(name)
            self.state.configure(text=f"{name} degraded: {type(exc).__name__}: {exc}")
            current = str(self.subsystem_status.cget("text"))
            if "DEGRADED PANELS" not in current:
                self.subsystem_status.configure(
                    text=current + " · DEGRADED PANELS: " + ", ".join(sorted(self.degraded_panels))
                )
            return True
        return bool(panel.busy()) if hasattr(panel, "busy") else False

    def refresh(self) -> None:
        if self.pending is None:
            self.pending = self.executor.submit(refresh, self.root)
            button = getattr(self, "refresh_button", None)
            if button is not None:
                button.state(["disabled"])
        self.refresh_overview()

    def refresh_overview(self) -> None:
        if getattr(self, "closing", False):
            return
        if getattr(self, "_overview_future", None) is None:
            self._overview_future = self.executor.submit(read_overview_snapshot, self.root)
        else:
            self._overview_refresh_pending = True

    def preview_daily_update(self) -> None:
        if self._daily_thread is not None and self._daily_thread.is_alive():
            return
        if self._daily_plan_future is None:
            self._daily_preview_requested = True
            self._daily_plan_future = self.executor.submit(build_daily_research_plan, self.root)

    def _show_daily_preview(self, title: str, body: str) -> None:
        """Show a durable, main-thread-owned preview/error window."""
        existing = getattr(self, "_daily_preview_window", None)
        if existing is not None and existing.winfo_exists():
            existing.destroy()
        window = tk.Toplevel(self.window)
        self._daily_preview_window = window
        window.title(title)
        window.geometry("780x560")
        window.minsize(620, 420)
        window.transient(self.window)
        window.protocol("WM_DELETE_WINDOW", window.destroy)
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)
        text = tk.Text(frame, wrap="word", font=("Consolas", 10), relief="flat")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        text.insert("1.0", body)
        text.configure(state="disabled")
        window.grab_set()
        window.focus_force()

    @staticmethod
    def _format_daily_plan(plan: dict[str, Any]) -> str:
        lines = [
            "Read-only preview; no broker connection has been opened.",
            f"Interval: {plan.get('requested_start_utc')} → {plan.get('requested_end_utc')}",
            f"Feature warmup: {plan.get('feature_warmup_seconds')}s from "
            f"{plan.get('feature_warmup_start_utc')}",
            f"Reservation: R2 {plan.get('reservation_start_utc')} → {plan.get('r2_end_utc')}; "
            f"R3 protected from {plan.get('r3_protected_start_utc')}",
        ]
        for item in plan.get("coverage", []):
            gaps = item.get("missing_intervals", [])
            lines.append(
                f"{item['symbol']} {item['timeframe_seconds']}s: "
                f"latest verified={item.get('latest_verified_boundary_utc') or 'N/A'}, "
                f"missing intervals={len(gaps)}, expected candles="
                f"{item.get('expected_missing_candles', 0):,}"
            )
            for gap in gaps[:3]:
                lines.append(f"  {gap['from_utc']} → {gap['to_utc']}")
            if len(gaps) > 3:
                lines.append(f"  … and {len(gaps) - 3} more interval(s)")
        for job in plan.get("pending_jobs", []):
            lines.append(
                f"Existing job {job['job_id']}: {job['status']} "
                f"({job['symbol']} {job['timeframe_seconds']}s)"
            )
        for ref in plan.get("frozen_references", []):
            lines.append(
                f"{ref['objective']} {ref['frozen_model_id']}: "
                f"cutoff={ref.get('effective_prospective_cutoff_utc', 'N/A')}, "
                f"last evaluated={ref.get('latest_successful_decision_utc', 'N/A')}"
            )
        if plan.get("errors"):
            lines.extend(["", "Blocked:", *[f"• {error}" for error in plan["errors"]]])
        elif plan.get("reservation_exhausted"):
            lines.extend([
                "",
                "R2 is exhausted; an explicitly approved evaluation reservation is required.",
            ])
        elif not plan.get("acquisition_required"):
            lines.extend(["", "No missing market-data intervals are planned."])
        return "\n".join(lines)

    def start_daily_update(self) -> None:
        plan = self._daily_plan
        if plan is None:
            self.preview_daily_update()
            messagebox.showinfo(
                "Daily Research Preview",
                "The read-only plan is being prepared. Review it, then choose Run Daily Research Update.",
                parent=self.window,
            )
            return
        if self._daily_thread is not None and self._daily_thread.is_alive():
            messagebox.showwarning("Daily Research Update", "A daily operation is already active.")
            return
        if self.workstation.busy() or self.collection_center.operation_active:
            messagebox.showwarning(
                "Daily Research Update",
                "Stop or finish the active collection/research operation before starting the daily run.",
                parent=self.window,
            )
            return
        try:
            generated_at = datetime.fromisoformat(str(plan["generated_at_utc"]))
            fresh_end = (int(datetime.now(UTC).timestamp()) // (24 * 60 * 60)) * (24 * 60 * 60)
            plan_end = int(datetime.fromisoformat(str(plan["requested_end_utc"])).timestamp())
        except (KeyError, TypeError, ValueError):
            generated_at = datetime.min.replace(tzinfo=UTC)
            fresh_end = 0
            plan_end = -1
        interval_changed = plan_end != fresh_end and not plan.get("reservation_exhausted")
        if (datetime.now(UTC) - generated_at).total_seconds() > 300 or interval_changed:
            self._daily_plan = None
            self.preview_daily_update()
            messagebox.showinfo(
                "Daily Research Preview",
                "Coverage or the completed-day boundary may have changed. Review the refreshed preview, then run.",
                parent=self.window,
            )
            return
        if not plan.get("can_run"):
            messagebox.showerror(
                "Daily Research Update",
                self._format_daily_plan(plan),
                parent=self.window,
            )
            return
        account_id = self.workstation.selection.selected
        if plan.get("acquisition_required") and not account_id:
            messagebox.showerror(
                "Account Required",
                "Select an authorized saved account before collecting missing intervals.",
                parent=self.window,
            )
            return
        if not messagebox.askyesno(
            "Confirm Daily Research Update",
            self._format_daily_plan(plan)
            + "\n\nContinue with a read-only broker connection only after this confirmation? "
            "No fitting, retraining, orders, or wallet changes will occur.",
            parent=self.window,
        ):
            return
        self._daily_cancel.clear()
        self.overview_panel.set_daily_operation_active(True, "Starting")
        self._daily_thread = threading.Thread(
            target=self._run_daily_update_worker,
            args=(account_id, bool(plan.get("acquisition_required"))),
            name="daily-research-update",
            daemon=True,
        )
        self._daily_thread.start()

    def _run_daily_update_worker(self, account_id: str | None, acquisition_required: bool) -> None:
        def _post_progress(stage: str, detail: str) -> None:
            with contextlib.suppress(tk.TclError):
                self.window.after(
                    0,
                    lambda: self.overview_panel.set_daily_operation_active(
                        True, f"{stage}: {detail}"
                    ),
                )

        async def _run() -> dict[str, Any]:
            client = None
            cleanup = None
            if acquisition_required:
                from iqoption_research.cli.commands.backfill_cmd import _connect_live_client

                client, cleanup = await _connect_live_client(
                    saved_credentials=True,
                    account_id=account_id,
                    allow_options_product_research=True,
                    allow_5s_research=True,
                )
            try:
                return await run_daily_research_update(
                    self.root,
                    client=client,
                    account_id=account_id,
                    cancel_check=self._daily_cancel.is_set,
                    progress=_post_progress,
                )
            finally:
                if cleanup is not None:
                    await cleanup()

        try:
            result = asyncio.run(_run())
            status = str(result.get("status", "COMPLETED"))
            detail = (
                "No new eligible observations were available."
                if status == "NO_NEW_OBSERVATIONS"
                else f"Daily research update {status.lower()}."
            )
            self.window.after(0, lambda: self._finish_daily_update(status, detail))
        except Exception as exc:  # noqa: BLE001 - report the worker's stage-specific failure
            message = f"{type(exc).__name__}: {exc}"
            with contextlib.suppress(tk.TclError):
                self.window.after(0, lambda: self._finish_daily_update("FAILED", message))

    def _finish_daily_update(self, status: str, message: str) -> None:
        self._daily_thread = None
        self.overview_panel.set_daily_operation_active(False, status)
        self.refresh_overview()
        if status in {"FAILED", "CANCELLED"}:
            messagebox.showerror("Daily Research Update", message, parent=self.window)
        else:
            messagebox.showinfo("Daily Research Update", message, parent=self.window)

    def cancel_daily_update(self) -> None:
        if self._daily_thread is None or not self._daily_thread.is_alive():
            return
        getattr(self, "_daily_cancel", threading.Event()).set()
        self.overview_panel.set_daily_operation_active(True, "Cancellation requested")

    def view_latest_evidence(self) -> None:
        paths = [
            self.root / "data" / "forward_models" / model_id / f"evidence_export_{model_id}.json"
            for model_id, _ in FROZEN_REFERENCES
        ]
        existing = [path for path in paths if path.is_file()]
        if not existing:
            messagebox.showinfo(
                "Latest Evidence",
                "No frozen dispersion evidence export is available in this worktree.",
                parent=self.window,
            )
            return
        latest = max(existing, key=lambda path: path.stat().st_mtime)
        webbrowser.open(latest.resolve().as_uri())

    def export_daily_evidence(self) -> None:
        try:
            paths = [
                export_forward_evidence(self.root, model_id) for model_id, _ in FROZEN_REFERENCES
            ]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            messagebox.showerror(
                "Evidence Export Failed",
                f"{type(exc).__name__}: {exc}",
                parent=self.window,
            )
            return
        messagebox.showinfo(
            "Evidence Exported",
            "\n".join(str(path) for path in paths),
            parent=self.window,
        )

    def start(self) -> None:
        if hasattr(self, "workstation") and self.workstation.busy():
            return
        if self.launch_requested or self.process.child is not None or self.closing:
            return
        self.launch_requested = True
        self.start_button.state(["disabled"])
        self.state.configure(text="Rechecking local evidence before dispatch…")
        self.refresh()

    def stop(self) -> None:
        self.launch_requested = False
        self.process.stop()
        self.state.configure(text="Cancelling; waiting for evidence preservation and process exit…")

    def _finalize_close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
        collection_center = getattr(self, "collection_center", None)
        if collection_center is not None:
            collection_center.shutdown()
        shadow_eval = getattr(self, "shadow_evaluation", None)
        if shadow_eval is not None and hasattr(shadow_eval, "shutdown"):
            shadow_eval.shutdown()
        exec_center = getattr(self, "execution_center", None)
        if exec_center is not None and hasattr(exec_center, "shutdown"):
            exec_center.shutdown()
        desktop_observation = getattr(self, "desktop_observation", None)
        if desktop_observation is not None:
            desktop_observation.stop()
        self.window.destroy()

    def close(self) -> None:
        self.closing = True
        getattr(self, "_daily_cancel", threading.Event()).set()
        self.stop()
        exec_center = getattr(self, "execution_center", None)
        if exec_center is not None and hasattr(exec_center, "shutdown"):
            # Request stop only. The dashboard tick performs bounded polling; Tk never
            # joins the runtime worker thread.
            exec_center.shutdown()
        if self.process.child is not None or (
            exec_center is not None and hasattr(exec_center, "busy") and exec_center.busy()
        ):
            self.state.configure(
                text="Shutting down active sessions; final PAPER report will be persisted…"
            )
            return
        self._finalize_close()

    def sync_account_header(self) -> None:
        """Synchronize the global header and overview from the authoritative account and process state."""
        ws = getattr(self, "workstation", None)
        sel = ws.selection if ws is not None else None
        label = sel.accounts.get(sel.selected) if (sel is not None and sel.selected) else None
        live = self.process.live_state()
        conn = str(live.get("connection", "DISCONNECTED")).upper()
        active_child = self.process.child is not None
        active_kind = self.process.kind if active_child else "idle"

        if hasattr(self, "hdr_account"):
            if not label:
                acct_text = "Account: None"
            elif active_child and conn == "CONNECTED":
                acct_text = f"Account: {label} (Connected · {active_kind})"
            elif active_child and conn in ("CONNECTING", "RECONNECTING", "STOPPING"):
                acct_text = f"Account: {label} ({conn.title()})"
            elif conn == "FAILED":
                acct_text = f"Account: {label} (Failed)"
            else:
                acct_text = f"Account: {label} (Saved · Offline)"
            self.hdr_account.configure(text=acct_text)

        if hasattr(self, "hdr_conn"):
            tone = {
                "CONNECTED": "success",
                "CONNECTING": "warning",
                "RECONNECTING": "warning",
                "STOPPING": "warning",
                "FAILED": "error",
            }.get(conn, "neutral")
            self.hdr_conn.set(conn, state=tone)

        if hasattr(self, "overview_panel"):
            overview_state: dict[str, Any] = {
                "connection": conn,
                "active_job": active_kind if active_child else None,
                "active_job_state": conn if active_child else "Idle",
            }
            if sel is not None:
                overview_state["accounts_count"] = len(sel.accounts)
                overview_state["selected_account"] = label or "None"
            self.overview_panel.update_state(overview_state)

    def render(self) -> None:
        if self.snapshot is None:
            return
        self.sync_account_header()
        snapshot = self.snapshot
        status, study = snapshot["status"], snapshot["study"]
        connection = self.process.live_state().get("connection", "DISCONNECTED")
        status_text = (
            "Research provenance VERIFIED · Outcome evaluation READY · "
            f"Model preflight {'READY' if snapshot['model_eligible'] else 'FAILED'} · "
            f"Account {connection} (no credential probe) · "
            "Desktop Shadow read-only/independent · Research operations fail closed"
        )
        if self.degraded_panels:
            status_text += " · DEGRADED PANELS: " + ", ".join(sorted(self.degraded_panels))
        self.subsystem_status.configure(text=status_text)
        classifications = sorted({str(w["classification"]) for w in snapshot["wallets"]})
        self.wallet.configure(
            text="Recorded wallet classification: "
            + (", ".join(classifications) if classifications else "UNKNOWN")
        )
        self.identity.configure(
            text=(
                f"Study {study['study_id']} · BOTH anchors verified\n"
                f"SHA-256 {study['study_specification_sha256']}"
            )
        )
        self.progress["value"] = status["total_unique_committed_predictions"]
        verified = sum(w["journal_verified_predictions"] for w in snapshot["wallets"])
        total = sum(s["total_registry_observations"] for s in status["session_audits"])
        unverified = total - verified
        metrics = status["probabilistic_metrics"]
        self.write(
            self.overview,
            self.workstation.overview()
            + "\n".join([
                "MODEL PREFLIGHT        "
                + ("READY" if snapshot["model_eligible"] else "FAILED / MISSING"),
                "CONNECTION             Not probed; connection occurs in the visible session",
                f"PILOT STATUS           {status['pilot_status']}",
                "",
                f"ELIGIBLE PROGRESS      {status['total_unique_committed_predictions']} / 100",
                f"Historical reference   {status['reference_observations']}",
                f"New compliant          {status['new_unique_committed_predictions']}",
                f"Remaining              {status['remaining_to_target']}",
                "",
                f"Journal verified predictions (all sessions) {verified}",
                f"Other / unverified observations            {unverified}",
                "Journal verification alone does not establish schedule compliance.",
                f"Labeled / unlabeled     {status['verified_labeled_predictions']} / "
                f"{status['unlabeled_predictions']}",
                f"Rejected observations   {status['rejected_observations']}",
                f"Signal coverage         {status['signal_rate']:.1%}",
                f"SKIP rate               {status['abstention_rate']:.1%}",
                f"Brier score             {metrics.get('brier_score', 'N/A — no valid labels')}",
                f"Log loss                {metrics.get('log_loss', 'N/A')}",
                f"Directional accuracy    {metrics.get('directional_accuracy_overall', 'N/A')}",
                "Baseline comparison     "
                + str(metrics.get("brier_skill_score_against_0_50_baseline", "N/A")),
                "Small research sample; directional accuracy does not establish profitability.",
                "",
                "Wallet classifications are per session; practice verification is not inferred.",
                *sorted({str(w["classification"]) for w in snapshot["wallets"]}),
                "",
                *status["data_quality_warnings"],
            ]),
        )
        wallet_by_session = {w["session"]: w for w in snapshot["wallets"]}
        rows = []
        for audit in reversed(status["session_audits"]):
            wallet = wallet_by_session.get(audit["session_id"], {})
            rows.append(
                f"{audit['session_id']}\n"
                f"  {audit['cohort_group']} · {audit['window_conformity']}\n"
                f"  Observed {audit['total_registry_observations']} | "
                f"Eligible {audit['valid_committed_predictions']} | "
                f"Rejected {audit['rejected_observations_count']} | "
                f"Uncommitted {audit['uncommitted_observations_count']}\n"
                f"  Journal verified: {audit['journal_verified']} | "
                f"Wallet: {wallet.get('classification', 'UNKNOWN')}\n"
                f"  Stop: {wallet.get('stop_reason', 'UNKNOWN')}\n"
                f"  Rejections: {json.dumps(audit['rejection_reasons'])}\n"
                f"  Deviation: {audit['deviation_reason'] or 'none'}\n"
            )
        self.write(self.audit, "\n".join(rows) or "No evidence sessions discovered.")
        self.write(
            self.recovery,
            (
                "OFFLINE PREVIEW ONLY — no recovery commands are executed.\n"
                "Historical backfill requires separate operator authorization through the CLI.\n\n"
                + json.dumps(
                    {
                        "proposed_windows": status["missing_label_windows"],
                        "missing_candles": status["missing_candle_details"],
                    },
                    indent=2,
                )
            ),
        )
        self.write(self.details, json.dumps(status, indent=2))

    def render_subsystem_failure(
        self, exc: Exception, subsystem: str = "Research provenance"
    ) -> None:
        """Show an explicit blocked state without hiding the original integrity error."""
        self.snapshot = None
        connection = self.process.live_state().get("connection", "DISCONNECTED")
        self.identity.configure(text=f"{subsystem} FAILED — displayed report is stale")
        self.subsystem_status.configure(
            text=(
                f"{subsystem} FAILED / BLOCKED · Outcome evaluation BLOCKED · "
                "Live observation/execution BLOCKED · "
                f"Account {connection} (no credential probe) · "
                "Desktop Shadow and DIAGNOSTICS remain independently accessible"
            )
        )
        self.state.configure(text=f"{subsystem} failed: {type(exc).__name__}: {exc}")
        if isinstance(exc, UnverifiedOutcomeProvenanceError):
            action = (
                "ACTION: restore or re-collect a checksum-bound broker acquisition receipt for "
                "the affected outcome candle through the existing operator-supervised flow. "
                "No candle, receipt or validation rule was changed or bypassed."
            )
        else:
            action = (
                "ACTION: repair the affected local evidence or configuration through its "
                "existing operator workflow, then use Refresh offline. No validation was bypassed."
            )
        blocked = "\n".join([
            f"{subsystem.upper()}        FAILED / BLOCKED",
            "OUTCOME EVALUATION      BLOCKED",
            "LIVE/EXECUTION          BLOCKED (orders disabled)",
            f"ACCOUNT                 {connection} (no credential probe)",
            "DESKTOP SHADOW          INDEPENDENT READ-ONLY STATUS",
            "DIAGNOSTICS             AVAILABLE (unaffected tabs remain usable)",
            "",
            f"ORIGINAL ERROR          {type(exc).__name__}: {exc}",
            action,
            "",
            "Fail-closed state retained; no provenance was fabricated or removed.",
        ])
        self.wallet.configure(text="Wallet classification: UNKNOWN (research blocked)")
        self.next_slot.configure(text="Registered slots unavailable while research is blocked")
        for widget in (self.overview, self.audit, self.recovery, self.schedule, self.details):
            self.write(widget, blocked)

    def tick(self) -> None:
        now = datetime.now(UTC)
        self.clock.configure(
            text=f"{now:%H:%M:%S} UTC · {now.astimezone(self.local_zone):%H:%M} Local"
        )
        self.sync_account_header()
        ov_fut = getattr(self, "_overview_future", None)
        if ov_fut is not None and ov_fut.done():
            self._overview_future = None
            try:
                overview = ov_fut.result()
            except Exception as exc:  # noqa: BLE001 - surface snapshot failures without stale data
                self.state.configure(text=f"Overview refresh failed: {type(exc).__name__}: {exc}")
                if self._overview_refresh_pending and not self.closing:
                    self._overview_refresh_pending = False
                    self._overview_future = self.executor.submit(read_overview_snapshot, self.root)
                else:
                    self._overview_refresh_pending = False
            else:
                if self._overview_refresh_pending and not self.closing:
                    self._overview_refresh_pending = False
                    self._overview_future = self.executor.submit(read_overview_snapshot, self.root)
                else:
                    self.overview_panel.apply_snapshot(overview)
        plan_future = getattr(self, "_daily_plan_future", None)
        if plan_future is not None and plan_future.done():
            self._daily_plan_future = None
            try:
                self._daily_plan = plan_future.result()
                if self._daily_preview_requested:
                    self._show_daily_preview(
                        "Daily Research Preview", self._format_daily_plan(self._daily_plan)
                    )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._show_daily_preview(
                    "Daily Research Preview — Error", f"{type(exc).__name__}: {exc}"
                )
            finally:
                self._daily_preview_requested = False
        if self.pending is not None and self.pending.done():
            try:
                self.snapshot = self.pending.result()
                self.render()
                if self.launch_requested and not self.closing:
                    self.process.start(
                        self.saved.get(),
                        self.snapshot,
                        account_id=self.workstation.selection.selected,
                    )
                    self.state.configure(
                        text="Foreground session active; supervise the visible console."
                    )
                elif self.process.child is None:
                    self.state.configure(
                        text=(self.last_session + " · Offline audit refreshed.")
                        if self.last_session
                        else "Offline audit refreshed. Connection not probed."
                    )
            except Exception as exc:  # noqa: BLE001 - display offline failure, fail closed
                self.render_subsystem_failure(exc, "Research preflight")
            finally:
                self.pending = None
                self.launch_requested = False
                self.refresh_button.state(["!disabled"])
        result = self.process.poll()
        if result is not None:
            self.last_session = result[1]
            self.state.configure(text=result[1])
            self.refresh()
            if hasattr(self, "workstation"):
                self.workstation.finished()
        can_start = False
        if self.snapshot is not None:
            study = PilotStudySpecification.from_dict(self.snapshot["study"])
            available = slots(study, now)
            next_available = next(
                (
                    s
                    for s in available
                    if not slot_used(self.root, self.snapshot, s)
                    and (s.end - max(now, s.start)).total_seconds() >= 300
                ),
                None,
            )
            if next_available:
                seconds = max(0, int((next_available.start - now).total_seconds()))
                self.next_slot.configure(
                    text=(
                        f"Next unattempted slot: {next_available.start:%a %H:%M} UTC / "
                        f"{next_available.start.astimezone(self.local_zone):%H:%M} Morocco "
                        f"· in {seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"
                    )
                )
            else:
                self.next_slot.configure(text="No unattempted eligible slot in the next eight days")
            schedule_text = "UTC date / window          Morocco window       State\n\n" + "\n".join(
                f"{s.start:%a %Y-%m-%d %H:%M}-{s.end:%H:%M}   "
                f"{s.start.astimezone(self.local_zone):%H:%M}-"
                f"{s.end.astimezone(self.local_zone):%H:%M}           "
                f"{'ATTEMPTED' if slot_used(self.root, self.snapshot, s) else 'registered'}"
                for s in available
            )
            if schedule_text != self.schedule_text:
                self.schedule_text = schedule_text
                self.write(self.schedule, self.schedule_text)
            try:
                current = require_slot(self.root / STUDY, now=now, study=study)
                can_start = self.snapshot["model_eligible"] and not slot_used(
                    self.root, self.snapshot, current
                )
            except ProspectivePilotError as exc:
                self.render_subsystem_failure(exc, "Study integrity")
                can_start = False
            except (ValueError, OSError):
                can_start = False
        busy = self.process.child is not None
        for name in (
            "workstation",
            "laboratory",
            "shadow_evaluation",
            "execution_center",
            "model_diagnostics",
        ):
            panel = getattr(self, name, None)
            if panel is not None:
                self._safe_panel_tick(name, panel)
        if hasattr(self, "workstation"):
            busy = busy or self.workstation.future is not None
        if hasattr(self, "laboratory"):
            busy = busy or self.laboratory.busy()
        if hasattr(self, "shadow_evaluation"):
            busy = busy or self.shadow_evaluation.busy()
        if hasattr(self, "execution_center"):
            busy = busy or self.execution_center.busy()
        if hasattr(self, "model_diagnostics"):
            busy = busy or self.model_diagnostics.busy()
        self.start_button.state([
            "!disabled"
            if can_start and not busy and self.pending is None and not self.closing
            else "disabled"
        ])
        self.stop_button.state(["!disabled" if busy else "disabled"])
        if self.closing and not busy:
            # close() already requested bounded shutdown; finalize here instead of
            # re-entering close() so lifecycle handlers run exactly once.
            self._finalize_close()
            return
        self.window.after(500, self.tick)


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    window = tk.Tk()
    mutex = None
    try:
        mutex = DashboardMutex(root)
        Dashboard(window, root)
        window.mainloop()
    except Exception as exc:  # noqa: BLE001 - GUI startup errors must be visible
        messagebox.showerror("Research dashboard", str(exc), parent=window)
    finally:
        if mutex is not None:
            mutex.close()


if __name__ == "__main__":
    main()
