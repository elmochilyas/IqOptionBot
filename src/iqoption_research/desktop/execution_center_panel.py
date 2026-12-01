"""Desktop Execution Center panel inside Research Workstation V2 (Phase 50).

Strictly offline PAPER simulation & supervised Practice readiness audit panel.
Never transmits live broker orders from dashboard buttons and never exposes secrets.
"""

from __future__ import annotations

import contextlib
import json
import tkinter as tk
from collections.abc import Callable
from concurrent.futures import Future
from datetime import UTC, datetime
from functools import wraps
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import TYPE_CHECKING, Any

from iqoption_research.desktop.continuous_paper import (
    ContinuousPaperConfig,
    ContinuousPaperPreflight,
    ContinuousPaperSession,
    build_preflight,
    parse_duration,
)
from iqoption_research.execution.models import (
    OrderSide,
    OrderState,
    PaperOrder,
    ProductType,
)
from iqoption_research.execution.offline_demo import OfflineExecutionDemoController
from iqoption_research.observation.adapter import ObservationAuthorizationToken

if TYPE_CHECKING:
    from iqoption_research.desktop.app import Dashboard


def _fmt_ts(ts: float | None) -> str:
    if ts is None or ts <= 0:
        return "-"
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%m-%d %H:%M:%S")


def _visible_ui_failure(
    action: str, status_attr: str
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Surface unexpected Tk callback failures in the UI, not only on stderr."""

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        def wrapped(self: ExecutionCenterPanel, *args: Any, **kwargs: Any) -> Any:
            try:
                return func(self, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - Tk callbacks must fail visibly
                detail = f"{type(exc).__name__}: {exc}"
                status = getattr(self, status_attr, None)
                if isinstance(status, ttk.Label):
                    with contextlib.suppress(Exception):
                        status.configure(
                            text=f"{action} failed: {detail}. Correct the problem and retry.",
                            foreground="#9c3414",
                        )
                with contextlib.suppress(Exception):
                    messagebox.showerror(
                        f"Execution Center · {action}",
                        (
                            f"{action} failed.\n{detail}\n\n"
                            "Nothing was started or changed by this action. "
                            "Correct the reported problem and retry."
                        ),
                        parent=self.dialog_parent,
                    )
                return None

        return wrapped

    return decorate


class ExecutionCenterPanel:
    """Consolidated Execution Center tab inside Research Workstation V2."""

    def __init__(
        self,
        dashboard: Dashboard,
        notebook: ttk.Notebook,
        *,
        continuous_session: ContinuousPaperSession | None = None,
        continuous_preflight: ContinuousPaperPreflight | None = None,
    ) -> None:
        self.dashboard = dashboard
        # ``repo_root`` is a filesystem path used by offline discovery; it is not
        # a Tk widget. Modal dialogs must use the real Tk window below.
        self.repo_root = dashboard.root
        self.dialog_parent: tk.Misc = dashboard.window
        self.controller = OfflineExecutionDemoController(self.repo_root)
        self._account_options = self.controller.list_vault_accounts_safe()
        self._account_label_to_id: dict[str, str | None] = {
            opt.label: opt.account_id for opt in self._account_options
        }

        self.continuous_session = continuous_session or ContinuousPaperSession(
            self.repo_root,
            desktop_observation_service=getattr(dashboard, "desktop_observation", None),
        )
        self._preflight_future: Future[ContinuousPaperPreflight] | None = None
        self._preflight = continuous_preflight or ContinuousPaperPreflight(
            accounts=(), models=(), warnings=("Continuous PAPER discovery pending…",)
        )
        self._last_continuous_signature: tuple[Any, ...] | None = None

        self.frame = ttk.Frame(notebook, padding=6)
        notebook.add(self.frame, text="Execution Center")

        # Fixed safety banner and continuous controls remain reachable at every
        # window size; only the detailed telemetry below is scrolled.
        banner = ttk.Frame(self.frame)
        banner.pack(fill="x", pady=(0, 3))
        ttk.Label(
            banner,
            text="Execution Center · Phase 50 Demo Trading Readiness",
            font=("Segoe UI", 11, "bold"),
            foreground="#17324d",
        ).pack(side="left", anchor="w")
        self.lbl_genuine_disabled_banner = ttk.Label(
            banner,
            text=(
                "GENUINE BROKER EXECUTION: DISABLED  |  PRACTICE: BLOCKED  |  "
                "PAPER SIMULATION READY"
            ),
            font=("Segoe UI", 8, "bold"),
            foreground="#9c3414",
        )
        self.lbl_genuine_disabled_banner.pack(side="right", anchor="e")

        controls = ttk.LabelFrame(
            self.frame,
            text="Continuous PAPER Controls (Always Accessible)",
            padding=4,
        )
        controls.pack(fill="x", pady=(0, 3))
        control_row = ttk.Frame(controls)
        control_row.pack(fill="x")
        self.btn_continuous_start = ttk.Button(
            control_row, text="Start Continuous PAPER", command=self.on_start_continuous
        )
        self.btn_continuous_start.pack(side="left", padx=(0, 4))
        self.btn_continuous_stop = ttk.Button(
            control_row, text="Stop", command=self.on_stop_continuous, state="disabled"
        )
        self.btn_continuous_stop.pack(side="left", padx=(0, 4))
        self.btn_continuous_emergency = ttk.Button(
            control_row,
            text="Emergency Stop (Continuous)",
            command=self.on_emergency_stop_continuous,
            state="disabled",
        )
        self.btn_continuous_emergency.pack(side="left")
        ttk.Label(
            controls,
            text=(
                "REAL order transmission is permanently disabled. "
                "Reset Stop (Offline) affects only the Offline PAPER demo; "
                "it cannot clear a continuous runtime emergency stop."
            ),
            font=("Segoe UI", 8, "bold"),
            foreground="#9c3414",
            wraplength=1100,
        ).pack(anchor="w", pady=(2, 0))

        canvas = tk.Canvas(self.frame, highlightthickness=0)
        yscroll = ttk.Scrollbar(self.frame, orient="vertical", command=canvas.yview)
        self._scroll_canvas = canvas
        self._scrollbar = yscroll
        self._scroll_content = ttk.Frame(canvas)
        canvas_window = canvas.create_window((0, 0), window=self._scroll_content, anchor="nw")
        canvas.configure(yscrollcommand=yscroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        yscroll.pack(side="right", fill="y")
        self._scroll_content.bind(
            "<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfigure(canvas_window, width=e.width),
        )
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        canvas.bind("<Button-4>", lambda _e: canvas.yview_scroll(-1, "units"))
        canvas.bind("<Button-5>", lambda _e: canvas.yview_scroll(1, "units"))

        # Row 1: Three uniform status cards (Mode | Account & Safety | Trading Overview)
        cards = ttk.Frame(self._scroll_content)
        cards.pack(fill="x", pady=(0, 3))
        cards.columnconfigure(0, weight=1, uniform="ec_cards")
        cards.columnconfigure(1, weight=1, uniform="ec_cards")
        cards.columnconfigure(2, weight=1, uniform="ec_cards")

        self.lbl_mode_paper = self._build_mode_card(cards)
        self._build_account_safety_card(cards)
        self._build_trading_overview_card(cards)

        # Row 2: Compact two-line PAPER controls toolbar (zero live broker order buttons)
        self._build_controls_bar()

        # Additive live-data PAPER section. The offline controls above are unchanged.
        self._build_continuous_paper_section()

        # Row 3: Full-height tabbed notebook for Order Journal & Diagnostics
        self.diag_notebook = ttk.Notebook(self._scroll_content)
        self.diag_notebook.pack(fill="both", expand=True, pady=(3, 0))

        journal_tab = ttk.Frame(self.diag_notebook, padding=4)
        self.diag_notebook.add(journal_tab, text="Order Journal (PAPER/SIMULATED)")
        self._build_order_journal(journal_tab)
        self._build_diagnostics_tabs()
        self.refresh_view()
        if continuous_preflight is None:
            self.refresh_continuous_preflight()

    def _build_mode_card(self, parent: ttk.Frame) -> dict[str, ttk.Label]:
        box = ttk.LabelFrame(parent, text="Execution Mode", padding=5)
        box.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        box.columnconfigure(1, weight=1)

        labels: dict[str, ttk.Label] = {}
        rows = (
            ("paper", "PAPER Simulation:", "ACTIVE (Air-gapped)"),
            ("practice", "Supervised Practice:", "BLOCKED"),
            ("broker_verif", "Broker Verification:", "0 Orders / 0 Settlements"),
            ("real_mode", "REAL Execution:", "PERMANENTLY DISABLED"),
        )
        for idx, (key, title, init) in enumerate(rows):
            ttk.Label(box, text=title, font=("Segoe UI", 8, "bold")).grid(
                row=idx, column=0, sticky="nw", pady=1
            )
            val = ttk.Label(
                box,
                text=init,
                font=("Segoe UI", 8, "bold" if key in {"real_mode", "practice"} else "normal"),
                foreground="#9c3414" if key in {"real_mode", "practice"} else "#17324d",
                wraplength=240,
            )
            val.grid(row=idx, column=1, sticky="w", padx=(4, 0), pady=1)
            labels[key] = val
        return labels

    def _build_account_safety_card(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Account & Safety", padding=5)
        box.grid(row=0, column=1, sticky="nsew", padx=(0, 4))
        box.columnconfigure(1, weight=1)

        ttk.Label(box, text="Vault Account:", font=("Segoe UI", 8, "bold")).grid(
            row=0, column=0, sticky="w", pady=1
        )
        self.var_vault_account = tk.StringVar(
            value=self._account_options[0].label if self._account_options else ""
        )
        self.cbo_vault = ttk.Combobox(
            box,
            textvariable=self.var_vault_account,
            values=list(self._account_label_to_id.keys()),
            state="readonly",
            width=26,
        )
        self.cbo_vault.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(4, 0), pady=1)
        self.cbo_vault.bind("<<ComboboxSelected>>", lambda _e: self._on_account_changed())

        self.lbl_wallet_authority = self._kv_row(box, 1, "Wallet Authority:", "-")
        self.lbl_broker_conn = self._kv_row(box, 2, "Broker Status:", "OFFLINE_PAPER_AIRGAPPED")
        self.lbl_risk_controls = self._kv_row(box, 3, "Risk Controls:", "14 Active")
        self.lbl_auth_status = self._kv_row(box, 4, "AI Authority:", "NONE (Stage C untouched)")

        btn_row = ttk.Frame(box)
        btn_row.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        self.btn_emergency_stop = ttk.Button(
            btn_row, text="Emergency Stop", command=self.on_emergency_stop
        )
        self.btn_emergency_stop.pack(side="left", padx=(0, 4))
        self.btn_reset_stop = ttk.Button(
            btn_row, text="Reset Stop (Offline)", command=self.on_reset_stop
        )
        self.btn_reset_stop.pack(side="left")
        ttk.Label(
            box,
            text="Offline demo only; does not reset Continuous PAPER stops.",
            font=("Segoe UI", 7),
            foreground="#9c3414",
            wraplength=235,
        ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(1, 0))

    def _build_trading_overview_card(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Trading Overview (Virtual PAPER)", padding=5)
        box.grid(row=0, column=2, sticky="nsew")
        box.columnconfigure(1, weight=1)

        self.lbl_balance = self._kv_row(box, 0, "Virtual Balance:", "$10,000.00")
        self.lbl_positions = self._kv_row(box, 1, "Open / Closed:", "0 / 0")
        self.lbl_wlt = self._kv_row(box, 2, "Wins / Losses / Ties:", "0 / 0 / 0")
        self.lbl_pnl = self._kv_row(box, 3, "Simulated P&L:", "$+0.00 (Assumed 85% Binary)")
        self.lbl_exposure = self._kv_row(box, 4, "Exposure / Uncertain:", "$0.00 / 0")

    @staticmethod
    def _kv_row(
        parent: ttk.Frame | ttk.LabelFrame,
        row: int,
        key: str,
        value: str,
        *,
        wraplength: int = 235,
    ) -> ttk.Label:
        ttk.Label(parent, text=key, font=("Segoe UI", 8, "bold")).grid(
            row=row, column=0, sticky="nw", pady=1
        )
        lbl = ttk.Label(parent, text=value, font=("Segoe UI", 8), wraplength=wraplength)
        lbl.grid(row=row, column=1, columnspan=2, sticky="w", padx=(4, 0), pady=1)
        return lbl

    def _build_controls_bar(self) -> None:
        bar = ttk.LabelFrame(
            self._scroll_content,
            text="Offline PAPER Controls (Zero Live Order Transmission)",
            padding=4,
        )
        bar.pack(fill="x", pady=(0, 2))

        row1 = ttk.Frame(bar)
        row1.pack(fill="x", pady=(0, 2))

        self.var_product = tk.StringVar(value=ProductType.BINARY.value)
        self.var_symbol = tk.StringVar(value="EURUSD")
        self.var_side = tk.StringVar(value=OrderSide.CALL.value)
        self.var_stake = tk.StringVar(value="25.0")

        ttk.Label(row1, text="Product:").pack(side="left")
        ttk.Combobox(
            row1,
            textvariable=self.var_product,
            values=[p.value for p in ProductType],
            state="readonly",
            width=8,
        ).pack(side="left", padx=(2, 6))

        ttk.Label(row1, text="Asset:").pack(side="left")
        ttk.Combobox(
            row1,
            textvariable=self.var_symbol,
            values=["EURUSD", "EURUSD_OTC", "EURUSD_OP", "GBPUSD", "USDJPY"],
            state="readonly",
            width=11,
        ).pack(side="left", padx=(2, 6))

        ttk.Label(row1, text="Side:").pack(side="left")
        ttk.Combobox(
            row1,
            textvariable=self.var_side,
            values=[OrderSide.CALL.value, OrderSide.PUT.value],
            state="readonly",
            width=5,
        ).pack(side="left", padx=(2, 6))

        ttk.Label(row1, text="Stake $:").pack(side="left")
        ttk.Entry(row1, textvariable=self.var_stake, width=6).pack(side="left", padx=(2, 8))

        self.btn_inject_signal = ttk.Button(
            row1, text="Inject Signal", command=self.on_inject_signal
        )
        self.btn_inject_signal.pack(side="left", padx=(0, 4))

        self.btn_advance_candle = ttk.Button(
            row1, text="Advance & Settle", command=self.on_advance_candle
        )
        self.btn_advance_candle.pack(side="left", padx=(0, 4))

        self.lbl_action_status = ttk.Label(row1, text="Ready (PAPER Offline)", foreground="#17324d")
        self.lbl_action_status.pack(side="right", padx=4)

        row2 = ttk.Frame(bar)
        row2.pack(fill="x")

        self.btn_run_ai_replay = ttk.Button(
            row2, text="Run Frozen 3-Model Replay", command=self.on_run_ai_replay
        )
        self.btn_run_ai_replay.pack(side="left", padx=(0, 4))

        self.btn_run_full_demo = ttk.Button(
            row2, text="Run Offline Acceptance Suite", command=self.on_run_full_suite
        )
        self.btn_run_full_demo.pack(side="left", padx=(0, 4))

        self.btn_restart_recovery = ttk.Button(
            row2, text="Simulate Restart Recovery", command=self.on_restart_recovery
        )
        self.btn_restart_recovery.pack(side="left", padx=(0, 4))

        self.btn_export_report = ttk.Button(
            row2, text="Export Report", command=self.on_export_report
        )
        self.btn_export_report.pack(side="left")

    def _build_continuous_paper_section(self) -> None:
        """Additive existing-runtime controls; never modifies offline PAPER controls."""
        box = ttk.LabelFrame(
            self._scroll_content,
            text=(
                "Continuous PAPER Bot · Existing Runtime · Genuine Broker Market Data · "
                "Locally Simulated Orders Only"
            ),
            padding=5,
        )
        box.pack(fill="x", pady=(0, 3))
        ttk.Label(
            box,
            text=(
                "NO_DEMONSTRATED_EDGE  |  REAL ORDER TRANSMISSION DISABLED  |  "
                "OBSERVE_ONLY BROKER SESSION  |  PAPER engine, risk, and settlement only"
            ),
            font=("Segoe UI", 8, "bold"),
            foreground="#9c3414",
        ).pack(anchor="w", pady=(0, 3))

        top = ttk.Frame(box)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        top.columnconfigure(3, weight=2)

        self._continuous_account_label_to_id: dict[str, str] = {}
        self.var_continuous_account = tk.StringVar(value="")
        ttk.Label(top, text="Saved Vault Account:", font=("Segoe UI", 8, "bold")).grid(
            row=0, column=0, sticky="w", pady=1
        )
        self.cbo_continuous_account = ttk.Combobox(
            top,
            textvariable=self.var_continuous_account,
            values=(),
            state="readonly",
            width=30,
        )
        self.cbo_continuous_account.grid(row=0, column=1, sticky="ew", padx=(4, 6), pady=1)

        self._continuous_model_label_to_option: dict[str, Any] = {}
        self.var_continuous_model = tk.StringVar(value="")
        ttk.Label(top, text="Compatible Model:", font=("Segoe UI", 8, "bold")).grid(
            row=1, column=0, sticky="w", pady=1
        )
        self.cbo_continuous_model = ttk.Combobox(
            top,
            textvariable=self.var_continuous_model,
            values=(),
            state="readonly",
            width=60,
        )
        self.cbo_continuous_model.grid(
            row=1, column=1, columnspan=3, sticky="ew", padx=(4, 0), pady=1
        )
        self.cbo_continuous_model.bind(
            "<<ComboboxSelected>>", lambda _e: self._on_continuous_model_selected()
        )

        ttk.Label(top, text="Duration:", font=("Segoe UI", 8, "bold")).grid(
            row=0, column=2, sticky="w", pady=1
        )
        self.var_continuous_duration = tk.StringVar(value="unbounded")
        ttk.Entry(top, textvariable=self.var_continuous_duration, width=14).grid(
            row=0, column=3, sticky="w", padx=(4, 0), pady=1
        )
        ttk.Label(
            top, text="seconds; 'unbounded' runs until Stop / Emergency Stop / shutdown"
        ).grid(row=0, column=4, sticky="w", padx=(6, 0), pady=1)

        self.var_continuous_shadow = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top,
            text="Attach dashboard-owned Desktop Shadow sidecar (read-only comparison)",
            variable=self.var_continuous_shadow,
            command=self._on_desktop_shadow_selected,
        ).grid(row=2, column=1, columnspan=4, sticky="w", pady=1)

        btn_row = ttk.Frame(top)
        btn_row.grid(row=3, column=0, columnspan=5, sticky="w", pady=(3, 0))
        self.btn_continuous_refresh = ttk.Button(
            btn_row, text="Refresh Discovery", command=self.refresh_continuous_preflight
        )
        self.btn_continuous_refresh.pack(side="left", padx=(0, 4))
        ttk.Label(
            btn_row,
            text="Start / Stop / Emergency Stop are in the fixed control strip above.",
            font=("Segoe UI", 8),
            foreground="#17324d",
        ).pack(side="left", padx=(6, 0))

        detail = ttk.Frame(box)
        detail.pack(fill="x", pady=(3, 0))
        detail.columnconfigure(1, weight=1)
        detail.columnconfigure(3, weight=1)
        self.lbl_continuous_state = self._kv_row(detail, 0, "Runtime State:", "IDLE")
        self.lbl_continuous_data = self._kv_row(
            detail, 1, "Data Source:", "none · simulation NONE · real orders DISABLED"
        )
        self.lbl_continuous_balance = self._kv_row(
            detail,
            2,
            "Continuous PAPER Balance:",
            "$10,000.00 (separate from Offline PAPER balance above)",
        )
        self.lbl_continuous_signals = self._kv_row(
            detail, 3, "CALL / PUT / SKIP:", "0 / 0 / 0 · risk rejections 0"
        )
        self.lbl_continuous_feature = self._kv_row(detail, 4, "Feature Buffer:", "unknown (0 rows)")
        self.lbl_continuous_shadow = self._kv_row(detail, 5, "Desktop Shadow:", "DISABLED")
        self.lbl_continuous_report = self._kv_row(detail, 6, "Final Report:", "-")
        self.lbl_continuous_auth = self._kv_row(detail, 7, "Authentication:", "UNKNOWN")
        self.lbl_continuous_read_only = self._kv_row(
            detail, 8, "Read-only market permission:", "NOT_GRANTED"
        )
        self.lbl_continuous_practice = self._kv_row(
            detail, 9, "Practice wallet authority:", "UNKNOWN"
        )
        self.lbl_continuous_paper = self._kv_row(
            detail, 10, "Local PAPER execution:", "LOCAL_PAPER_ONLY"
        )
        self.lbl_continuous_genuine = self._kv_row(
            detail, 11, "Genuine broker execution:", "DISABLED"
        )
        self.lbl_continuous_duration = self._kv_row(
            detail,
            12,
            "Duration / Remaining:",
            "unbounded · remaining -",
            wraplength=420,
        )
        self.lbl_continuous_feed = self._kv_row(
            detail,
            13,
            "Feed Health:",
            "uninitialized · gaps 0 · idle",
            wraplength=420,
        )
        self.lbl_continuous_last_message = self._kv_row(
            detail, 14, "Last Message:", "-", wraplength=420
        )
        self.lbl_continuous_last_candle = self._kv_row(
            detail, 15, "Last Candle:", "-", wraplength=420
        )
        self.lbl_continuous_reconnects = self._kv_row(
            detail, 16, "Reconnects:", "0", wraplength=560
        )
        self.lbl_continuous_reconnect_detail = self._kv_row(
            detail,
            22,
            "Reconnect Telemetry:",
            "requests 0 · no-ops 0 · exhaustions 0",
            wraplength=560,
        )
        self.lbl_continuous_risk = self._kv_row(
            detail, 17, "Risk Breaker / Halt:", "active · no halt reason", wraplength=560
        )
        self.lbl_continuous_orders = self._kv_row(
            detail, 18, "PAPER Orders / Settlements:", "0 / 0", wraplength=560
        )
        self.lbl_continuous_pnl = self._kv_row(detail, 19, "Virtual P&L:", "$+0.00", wraplength=560)
        self.lbl_continuous_safety = self._kv_row(
            detail, 20, "Safety / Original Reason:", "-", wraplength=560
        )
        self.lbl_continuous_journal = self._kv_row(
            detail, 21, "Final Journal:", "-", wraplength=560
        )
        self.lbl_continuous_status = ttk.Label(
            box,
            text="Discovery pending. An observation token is requested only on Start.",
            foreground="#17324d",
            wraplength=1100,
        )
        self.lbl_continuous_status.pack(anchor="w", pady=(3, 0))
        self.lbl_continuous_termination = ttk.Label(
            box,
            text="Termination reason: none",
            foreground="#17324d",
            wraplength=1100,
        )
        self.lbl_continuous_termination.pack(anchor="w", pady=(1, 0))

        diagnostics = ttk.Frame(box)
        diagnostics.pack(fill="x", pady=(2, 0))
        self.txt_continuous_diagnostics = tk.Text(
            diagnostics,
            height=3,
            wrap="word",
            font=("Consolas", 8),
            background="#ffffff",
            foreground="#20364a",
        )
        diagnostics_scroll = ttk.Scrollbar(
            diagnostics, orient="vertical", command=self.txt_continuous_diagnostics.yview
        )
        self.txt_continuous_diagnostics.configure(yscrollcommand=diagnostics_scroll.set)
        self.txt_continuous_diagnostics.pack(side="left", fill="x", expand=True)
        diagnostics_scroll.pack(side="right", fill="y")
        self.txt_continuous_diagnostics.configure(state="disabled")

        self.txt_continuous_model = tk.Text(
            box,
            height=4,
            wrap="word",
            font=("Consolas", 8),
            background="#ffffff",
            foreground="#20364a",
        )
        model_ysb = ttk.Scrollbar(box, orient="vertical", command=self.txt_continuous_model.yview)
        self.txt_continuous_model.configure(yscrollcommand=model_ysb.set)
        self.txt_continuous_model.pack(side="left", fill="x", expand=True, pady=(3, 0))
        model_ysb.pack(side="right", fill="y", pady=(3, 0))
        self.txt_continuous_model.configure(state="disabled")
        self._apply_preflight(self._preflight)

    def _build_order_journal(self, parent: ttk.Frame | ttk.LabelFrame) -> None:
        cols = (
            "order_id",
            "source",
            "product",
            "asset",
            "direction",
            "stake",
            "submitted",
            "expiration",
            "status",
            "broker_ticket",
            "settlement_evidence",
            "failure_reason",
        )
        headings = {
            "order_id": ("Order ID", 105),
            "source": ("Source", 130),
            "product": ("Product", 65),
            "asset": ("Asset", 85),
            "direction": ("Dir", 48),
            "stake": ("Stake", 65),
            "submitted": ("Submitted", 100),
            "expiration": ("Expiration", 100),
            "status": ("Lifecycle Status", 120),
            "broker_ticket": ("Broker Ticket", 118),
            "settlement_evidence": ("Settlement Evidence", 165),
            "failure_reason": ("Failure Reason", 155),
        }
        host = ttk.Frame(parent)
        host.pack(fill="both", expand=True)

        self.tree_orders = ttk.Treeview(host, columns=cols, show="headings", height=9)
        ysb = ttk.Scrollbar(host, orient="vertical", command=self.tree_orders.yview)
        xsb = ttk.Scrollbar(host, orient="horizontal", command=self.tree_orders.xview)
        self.tree_orders.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        for col in cols:
            text, width = headings[col]
            self.tree_orders.heading(col, text=text)
            self.tree_orders.column(col, width=width, minwidth=50, stretch=True)

        self.tree_orders.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        host.rowconfigure(0, weight=1)
        host.columnconfigure(0, weight=1)

    def _build_diagnostics_tabs(self) -> None:
        # Tab 1: Execution Readiness & Capability Matrix
        cap_tab = ttk.Frame(self.diag_notebook, padding=4)
        self.diag_notebook.add(cap_tab, text="Readiness & Capability Matrix")
        cap_cols = (
            "operation_id",
            "product",
            "status",
            "evidence_level",
            "live_allowed",
            "blockers",
        )
        self.tree_matrix = ttk.Treeview(cap_tab, columns=cap_cols, show="headings", height=9)
        cap_ysb = ttk.Scrollbar(cap_tab, orient="vertical", command=self.tree_matrix.yview)
        self.tree_matrix.configure(yscrollcommand=cap_ysb.set)
        for col, title, w in (
            ("operation_id", "Operation", 200),
            ("product", "Product", 70),
            ("status", "Status", 165),
            ("evidence_level", "Protocol Evidence", 160),
            ("live_allowed", "Live Allowed", 80),
            ("blockers", "Blockers", 260),
        ):
            self.tree_matrix.heading(col, text=title)
            self.tree_matrix.column(col, width=w, stretch=True)
        self.tree_matrix.pack(side="left", fill="both", expand=True)
        cap_ysb.pack(side="right", fill="y")

        # Tab 2: Protocol Evidence & 6-Layer Authority
        self.txt_protocol = self._diag_text_tab("Protocol & Wallet Authority")
        # Tab 3: Rejected Orders
        self.txt_rejected = self._diag_text_tab("Rejected Orders")
        # Tab 4: Connection Events & Recovery Status
        self.txt_recovery = self._diag_text_tab("Connection & Recovery Status")

    def _diag_text_tab(self, title: str) -> tk.Text:
        frame = ttk.Frame(self.diag_notebook, padding=4)
        self.diag_notebook.add(frame, text=title)
        text = tk.Text(
            frame,
            height=6,
            wrap="word",
            font=("Consolas", 9),
            background="#ffffff",
            foreground="#20364a",
        )
        ysb = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=ysb.set)
        text.pack(side="left", fill="both", expand=True)
        ysb.pack(side="right", fill="y")
        text.configure(state="disabled")
        return text

    @staticmethod
    def _set_text(widget: tk.Text, content: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")

    @_visible_ui_failure("Vault account selection", "lbl_auth_status")
    def _on_account_changed(self) -> None:
        self.controller.selected_vault_account_id = self._account_label_to_id.get(
            self.var_vault_account.get()
        )
        self.refresh_view()

    # ------------------------------------------------------------------
    # Continuous PAPER session (existing runtime, one background worker)
    # ------------------------------------------------------------------

    @_visible_ui_failure("Continuous PAPER discovery", "lbl_continuous_status")
    def refresh_continuous_preflight(self) -> None:
        """Queue dynamic model/account discovery off the Tk thread."""
        executor = getattr(self.dashboard, "executor", None)
        if executor is None:
            self._apply_preflight(
                ContinuousPaperPreflight(
                    accounts=(), models=(), warnings=("Background executor unavailable.",)
                )
            )
            return
        try:
            self._preflight_future = executor.submit(build_preflight, self.repo_root)
        except RuntimeError as exc:
            self._apply_preflight(
                ContinuousPaperPreflight(
                    accounts=(),
                    models=(),
                    warnings=(f"Discovery unavailable: {type(exc).__name__}",),
                )
            )
        else:
            self.lbl_continuous_status.configure(text="Discovering verified accounts and models…")

    def _apply_preflight(self, preflight: ContinuousPaperPreflight) -> None:
        self._preflight = preflight
        previous_account, previous_model = (
            self.var_continuous_account.get(),
            self.var_continuous_model.get(),
        )
        account_labels = [opt.label for opt in preflight.accounts]
        self._continuous_account_label_to_id = {
            opt.label: opt.account_id for opt in preflight.accounts
        }
        self.cbo_continuous_account.configure(values=account_labels)
        if previous_account in account_labels:
            self.var_continuous_account.set(previous_account)
        elif account_labels:
            self.var_continuous_account.set(account_labels[0])
        else:
            self.var_continuous_account.set("")

        model_labels = [opt.label for opt in preflight.models]
        self._continuous_model_label_to_option = {opt.label: opt for opt in preflight.models}
        self.cbo_continuous_model.configure(values=model_labels)
        if previous_model in model_labels:
            self.var_continuous_model.set(previous_model)
        elif model_labels:
            self.var_continuous_model.set(model_labels[0])
        else:
            self.var_continuous_model.set("")
        self._on_continuous_model_selected()
        warning = "; ".join(preflight.warnings) if preflight.warnings else "Discovery complete."
        self.lbl_continuous_status.configure(text=warning)
        self._update_continuous_buttons()

    @_visible_ui_failure("Continuous PAPER model selection", "txt_continuous_model")
    def _on_continuous_model_selected(self) -> None:
        option = self._continuous_model_label_to_option.get(self.var_continuous_model.get())
        if option is None:
            self._set_text(
                self.txt_continuous_model,
                "No verified runtime-compatible model selected.\n"
                "Unknown/synthetic bundles and Phase 48 research-only bundles are excluded.",
            )
            return
        details = (
            f"Model: {option.model_name} | Algorithm: {option.algorithm}\n"
            f"Instrument: {option.instrument} | Timeframe: {option.timeframe} | "
            f"Horizon: {option.horizon}\n"
            f"Feature schema ({option.feature_count}): {option.feature_schema}\n"
            f"Threshold: {option.threshold}\n"
            f"Provenance: {option.provenance} | Lifecycle: {option.lifecycle_stage}\n"
            f"Evaluation verdict: {option.evaluation_verdict}\n"
            f"Manifest SHA-256: {option.manifest_sha256}"
        )
        self._set_text(self.txt_continuous_model, details)

    def _update_continuous_buttons(self) -> None:
        active = self.continuous_session.is_active
        ready = bool(self._preflight.accounts and self._preflight.models) and not active
        self.btn_continuous_start.configure(state="normal" if ready else "disabled")
        self.btn_continuous_stop.configure(state="normal" if active else "disabled")
        self.btn_continuous_emergency.configure(state="normal" if active else "disabled")
        self.btn_continuous_refresh.configure(state="disabled" if active else "normal")

    def _incompatible_session_reason(self) -> str | None:
        process = getattr(self.dashboard, "process", None)
        if process is not None and getattr(process, "child", None) is not None:
            return (
                "A supervised collector/observation child session is already active. "
                "Stop it before starting the continuous PAPER broker session."
            )
        workstation = getattr(self.dashboard, "workstation", None)
        if workstation is not None and getattr(workstation, "future", None) is not None:
            return "Workstation background work is active; wait for it to finish."
        shadow = getattr(self.dashboard, "shadow_evaluation", None)
        if shadow is not None and callable(getattr(shadow, "busy", None)):
            try:
                if shadow.busy():
                    return "A scientific observation session is active; stop it first."
            except Exception:  # noqa: BLE001 - fail closed for broker exclusivity
                return "Broker-session status is unavailable; starting is blocked."
        return None

    def _activate_desktop_shadow_for_selection(self) -> bool:
        """Reuse the dashboard's single shadow service; never create a second worker."""
        if not bool(self.var_continuous_shadow.get()):
            return True
        service = getattr(self.dashboard, "desktop_observation", None)
        if service is None:
            self.lbl_continuous_status.configure(
                text=(
                    "Desktop Shadow was selected but the dashboard observation service "
                    "is unavailable; start was rejected."
                )
            )
            return False
        activate = getattr(service, "activate", None)
        if not callable(activate):
            self.lbl_continuous_status.configure(
                text="Desktop Shadow service has no activation contract; start was rejected."
            )
            return False
        activate()
        return True

    @_visible_ui_failure("Desktop Shadow selection", "lbl_continuous_status")
    def _on_desktop_shadow_selected(self) -> None:
        if self.continuous_session.is_active:
            self.lbl_continuous_status.configure(
                text=(
                    "Desktop Shadow can only be attached before Continuous PAPER starts; "
                    "restart the session to apply this selection."
                )
            )
            return
        if self._activate_desktop_shadow_for_selection():
            self.lbl_continuous_status.configure(
                text=(
                    "Dashboard-owned Desktop Shadow selected; the existing capture worker "
                    "is attached read-only to the next Continuous PAPER session."
                )
            )

    def _apply_continuous_telemetry(self) -> None:
        snapshot = self.continuous_session.latest_snapshot()
        data = snapshot.to_dict()
        signature_keys = (
            "session_state",
            "session_active",
            "data_source",
            "virtual_balance",
            "call_signals_count",
            "put_signals_count",
            "skip_signals_count",
            "risk_rejections_count",
            "feature_buffer_status",
            "feature_buffer_size",
            "last_error",
            "termination_reason",
            "session_id",
            "final_report_path",
            "final_journal_path",
            "authentication_status",
            "read_only_market_permission",
            "practice_wallet_authority",
            "local_paper_execution",
            "genuine_broker_execution",
            "feed_health",
            "feed_gaps_count",
            "connection_status",
            "subscription_state",
            "last_message_time",
            "last_valid_candle_time",
            "last_completed_candle_time",
            "reconnection_attempts",
            "reconnect_requests_total",
            "reconnect_noops_total",
            "reconnect_exhaustions_total",
            "last_reconnect_result",
            "last_reconnect_reason",
            "completed_candles_count",
            "accepted_candles_count",
            "forming_candles_count",
            "circuit_breaker_state",
            "risk_halt_reason",
            "risk_halt_ts",
            "paper_trades_count",
            "settled_trades_count",
            "session_pnl",
            "safety_verdict",
            "safety_block_reason",
            "original_rejection_reason",
            "safety_verification_age_seconds",
            "time_remaining_seconds",
            "uptime_seconds",
        )
        signature = (
            *(str(data.get(key)) for key in signature_keys),
            json.dumps(data.get("desktop_shadow"), sort_keys=True, default=str),
        )
        if signature == self._last_continuous_signature:
            return
        self._last_continuous_signature = signature
        state = str(data.get("session_state", "IDLE"))
        data_source = str(data.get("data_source", "none"))
        simulation = str(data.get("simulation", "NONE"))
        real_orders = str(data.get("real_order_execution", "DISABLED"))
        self.lbl_continuous_state.configure(text=state)
        self.lbl_continuous_data.configure(
            text=f"{data_source} · simulation {simulation} · real orders {real_orders}"
        )
        try:
            balance = float(data.get("virtual_balance", 10000.0))
        except (TypeError, ValueError):
            balance = 10000.0
        self.lbl_continuous_balance.configure(
            text=f"${balance:,.2f} (separate from Offline PAPER balance above)"
        )
        self.lbl_continuous_signals.configure(
            text=(
                f"{int(data.get('call_signals_count', 0))} / "
                f"{int(data.get('put_signals_count', 0))} / "
                f"{int(data.get('skip_signals_count', 0))} · risk rejections "
                f"{int(data.get('risk_rejections_count', 0))}"
            )
        )
        self.lbl_continuous_feature.configure(
            text=(
                f"{data.get('feature_buffer_status', 'unknown')} "
                f"({int(data.get('feature_buffer_size', 0))} rows)"
            )
        )
        shadow = data.get("desktop_shadow")
        shadow_data = shadow if isinstance(shadow, dict) else {}
        shadow_parts = [
            str(shadow_data.get("status", "DISABLED")),
            f"comparison {shadow_data.get('comparison') or 'none'}",
            f"journal {shadow_data.get('journal_dir', '-')}",
        ]
        if shadow_data.get("capture_running") is not None:
            shadow_parts.append(
                f"capture {'running' if shadow_data['capture_running'] else 'stopped'}"
            )
        if shadow_data.get("adapter"):
            shadow_parts.append(f"adapter {shadow_data['adapter']}")
        if shadow_data.get("recognition_status") is not None:
            shadow_parts.append(
                f"recognition {shadow_data.get('recognition_status')} · "
                f"safety {shadow_data.get('safety_status', 'UNKNOWN')}"
            )
        if shadow_data.get("focus_status") is not None:
            foreground_ok = shadow_data.get("foreground_ok")
            foreground_text = (
                "foreground OK"
                if foreground_ok is True
                else "foreground REQUIRED"
                if foreground_ok is False
                else "foreground unknown"
            )
            shadow_parts.append(f"focus {shadow_data.get('focus_status')} · {foreground_text}")
        if shadow_data.get("reason"):
            shadow_parts.append(str(shadow_data["reason"]))
        rejections = shadow_data.get("rejection_reasons") or shadow_data.get("rejections")
        if rejections:
            shadow_parts.append(f"rejections: {rejections}")
        elif shadow_data.get("warnings"):
            shadow_parts.append(f"rejections/warnings: {shadow_data['warnings']}")
        self.lbl_continuous_shadow.configure(text=" · ".join(shadow_parts))

        config_data = data.get("config")
        config_data = config_data if isinstance(config_data, dict) else {}
        duration = config_data.get("max_runtime_seconds")
        duration_text = "unbounded" if duration is None else f"{float(duration):.0f}s"
        remaining = data.get("time_remaining_seconds")
        remaining_text = "-" if remaining is None else f"{float(remaining):.1f}s"
        uptime = data.get("uptime_seconds")
        uptime_text = "-" if uptime is None else f"{float(uptime):.1f}s"
        self.lbl_continuous_duration.configure(
            text=f"{duration_text} · remaining {remaining_text} · uptime {uptime_text}"
        )
        completed_count = data.get("completed_candles_count", data.get("accepted_candles_count", 0))
        self.lbl_continuous_feed.configure(
            text=(
                f"{data.get('feed_health', 'uninitialized')} · "
                f"gaps {data.get('feed_gaps_count', 0)} · invalid "
                f"{data.get('invalid_candles_count', 0)} · "
                f"completed {completed_count} · "
                f"forming {data.get('forming_candles_count', 0)} · "
                f"recovery {data.get('candle_recovery_stage', 'idle')} · "
                f"paper {data.get('paper_decision_permission', 'ALLOWED')} · "
                f"connection {data.get('connection_status', 'idle')} · "
                f"subscription {data.get('subscription_state', 'inactive')}"
            )
        )
        self.lbl_continuous_last_message.configure(text=str(data.get("last_message_time") or "-"))
        self.lbl_continuous_last_candle.configure(
            text=str(
                data.get("last_completed_candle_time") or data.get("last_valid_candle_time") or "-"
            )
        )
        self.lbl_continuous_reconnects.configure(text=str(data.get("reconnection_attempts", 0)))
        self.lbl_continuous_reconnect_detail.configure(
            text=(
                f"requests {data.get('reconnect_requests_total', 0)} · "
                f"no-ops {data.get('reconnect_noops_total', 0)} · "
                f"exhaustions {data.get('reconnect_exhaustions_total', 0)} · "
                f"last {data.get('last_reconnect_result', 'none')} "
                f"({data.get('last_reconnect_reason') or '-'})"
            )
        )
        halt_ts = data.get("risk_halt_ts")
        halt_suffix = "" if halt_ts is None else f" @ {_fmt_ts(float(halt_ts))}"
        self.lbl_continuous_risk.configure(
            text=(
                f"{data.get('circuit_breaker_state', 'active')} · "
                f"{data.get('risk_halt_reason') or 'no halt reason'}{halt_suffix}"
            )
        )
        self.lbl_continuous_orders.configure(
            text=(f"{data.get('paper_trades_count', 0)} / {data.get('settled_trades_count', 0)}")
        )
        try:
            pnl = float(data.get("session_pnl", 0.0))
        except (TypeError, ValueError):
            pnl = 0.0
        self.lbl_continuous_pnl.configure(text=f"${pnl:+,.2f}")
        safety_age = data.get("safety_verification_age_seconds")
        age_text = "-" if safety_age is None else f"{float(safety_age):.1f}s"
        self.lbl_continuous_safety.configure(
            text=(
                f"{data.get('safety_verdict') or '-'} · age {age_text} · "
                f"original: {data.get('original_rejection_reason') or data.get('safety_block_reason') or '-'}"
            )
        )
        report = data.get("final_report_path")
        self.lbl_continuous_report.configure(text=str(report) if report else "-")
        journal = data.get("final_journal_path")
        self.lbl_continuous_journal.configure(text=str(journal) if journal else "-")
        self.lbl_continuous_auth.configure(text=str(data.get("authentication_status", "UNKNOWN")))
        self.lbl_continuous_read_only.configure(
            text=str(data.get("read_only_market_permission", "NOT_GRANTED"))
        )
        self.lbl_continuous_practice.configure(
            text=str(data.get("practice_wallet_authority", "UNKNOWN"))
        )
        self.lbl_continuous_paper.configure(
            text=str(data.get("local_paper_execution", "LOCAL_PAPER_ONLY"))
        )
        self.lbl_continuous_genuine.configure(
            text=str(data.get("genuine_broker_execution", "DISABLED"))
        )
        termination_reason = data.get("termination_reason")
        self.lbl_continuous_termination.configure(
            text=(
                f"Termination reason: {termination_reason}"
                if termination_reason
                else "Termination reason: none"
            )
        )
        error = data.get("last_error")
        status = f"State: {state}"
        if data.get("termination_reason"):
            status += f" · {data['termination_reason']}"
        if error:
            status += f" · Error: {error}"
        self.lbl_continuous_status.configure(text=status)

        diagnostics_lines = [
            f"State: {state}",
            f"Termination reason: {termination_reason or 'none'}",
            f"Last error: {error or 'none'}",
            f"Last message: {data.get('last_message_time') or '-'}",
            f"Last completed candle: {data.get('last_completed_candle_time') or '-'}",
            f"Feed health: {data.get('feed_health', 'uninitialized')}",
            f"Completed / forming: {completed_count} / {data.get('forming_candles_count', 0)}",
            (
                f"Candle recovery: {data.get('candle_recovery_stage', 'idle')} · "
                f"attempts {data.get('candle_recovery_attempts', 0)} · "
                f"backfill {data.get('candle_recovery_backfill_result', 'none')} · "
                f"paper {data.get('paper_decision_permission', 'ALLOWED')}"
            ),
            f"Reconnect telemetry: {self.lbl_continuous_reconnect_detail.cget('text')}",
            f"Risk: {self.lbl_continuous_risk.cget('text')}",
            f"Original rejection: {self.lbl_continuous_safety.cget('text')}",
            f"Final report: {report or '-'}",
            f"Final journal: {journal or '-'}",
        ]
        shadow_warnings = shadow_data.get("warnings")
        if isinstance(shadow_warnings, (list, tuple)) and shadow_warnings:
            diagnostics_lines.append(
                "Desktop Shadow warnings: " + "; ".join(str(item) for item in shadow_warnings)
            )
        self._set_text(self.txt_continuous_diagnostics, "\n".join(diagnostics_lines))

    @_visible_ui_failure("Start Continuous PAPER", "lbl_continuous_status")
    def on_start_continuous(self) -> None:
        """Start one existing-runtime worker after explicit account/model/token selection."""
        if self.continuous_session.is_active:
            messagebox.showerror(
                "Continuous PAPER",
                "Duplicate Start rejected: a continuous PAPER session is already active.",
                parent=self.dialog_parent,
            )
            return
        conflict = self._incompatible_session_reason()
        if conflict is not None:
            messagebox.showerror("Continuous PAPER", conflict, parent=self.dialog_parent)
            return

        account_id = self._continuous_account_label_to_id.get(self.var_continuous_account.get(), "")
        model = self._continuous_model_label_to_option.get(self.var_continuous_model.get())
        token_value = simpledialog.askstring(
            "Observation authorization",
            (
                "Enter the one-time human authorization token for genuine read-only "
                "broker market data.\nIt is held in memory only and is never persisted."
            ),
            show="*",
            parent=self.dialog_parent,
        )
        if not token_value or not token_value.strip():
            self.lbl_continuous_status.configure(
                text="Start cancelled: explicit observation authorization is required."
            )
            return
        token = ObservationAuthorizationToken(
            token_hash=token_value.strip(), authorized_by="DashboardOperator"
        )
        del token_value

        if model is None:
            return
        try:
            config = ContinuousPaperConfig(
                account_id=account_id,
                model_path=model.path,
                symbol="EURUSD",
                candle_size_seconds=60,
                max_runtime_seconds=parse_duration(self.var_continuous_duration.get()),
                desktop_shadow_enabled=bool(self.var_continuous_shadow.get()),
            )
            if not self._activate_desktop_shadow_for_selection():
                return
            self.continuous_session.start(config, token, preflight=self._preflight)
        except Exception as exc:  # noqa: BLE001 - Tk handler must stay fail-closed
            detail = f"{type(exc).__name__}: {exc}"
            messagebox.showerror(
                "Continuous PAPER Start Rejected",
                (
                    f"{detail}\n\nThe entered authorization token was discarded and no "
                    "runtime worker was started. Correct the reported problem and retry."
                ),
                parent=self.dialog_parent,
            )
            self.lbl_continuous_status.configure(
                text=f"Start rejected: {detail}. No worker started; correct the problem and retry."
            )
        else:
            self.lbl_continuous_status.configure(
                text=(
                    "Continuous PAPER worker starting with genuine broker market data; "
                    "PAPER engine/risk/settlement only; real orders disabled."
                )
            )
        finally:
            self._update_continuous_buttons()

    @_visible_ui_failure("Stop Continuous PAPER", "lbl_continuous_status")
    def on_stop_continuous(self) -> None:
        self.continuous_session.request_stop()
        self.lbl_continuous_status.configure(
            text="Graceful Continuous PAPER stop requested; final report will be persisted."
        )
        self._update_continuous_buttons()

    @_visible_ui_failure("Continuous PAPER emergency stop", "lbl_continuous_status")
    def on_emergency_stop_continuous(self) -> None:
        self.continuous_session.emergency_stop()
        self.lbl_continuous_status.configure(
            text="Continuous PAPER emergency stop latched; worker is shutting down."
        )
        self._update_continuous_buttons()

    @_visible_ui_failure("Inject PAPER signal", "lbl_action_status")
    def on_inject_signal(self) -> None:
        try:
            stake = float(self.var_stake.get())
        except ValueError:
            messagebox.showerror(
                "Invalid Stake",
                "Enter a valid numeric stake amount.",
                parent=self.dialog_parent,
            )
            return
        res = self.controller.inject_test_signal(
            product_type=ProductType(self.var_product.get()),
            symbol=self.var_symbol.get(),
            side=OrderSide(self.var_side.get()),
            stake=stake,
        )
        self.lbl_action_status.configure(
            text=f"{'Opened' if res['permitted'] else 'Rejected'}: {res['order_id']}"
        )
        self.refresh_view()

    @_visible_ui_failure("Advance PAPER candle", "lbl_action_status")
    def on_advance_candle(self) -> None:
        res = self.controller.advance_and_settle(price_delta_pips=4.5)
        self.lbl_action_status.configure(
            text=f"Settled {res['settled_count']} order(s); Balance ${res['balance']:,.2f}"
        )
        self.refresh_view()

    @_visible_ui_failure("Frozen AI replay", "lbl_action_status")
    def on_run_ai_replay(self) -> None:
        rep = self.controller.run_frozen_three_model_replay()
        cand_a = rep["candidates"].get("p48_exp_cand_a_m1_h15_hgb_v1", {})
        self.lbl_action_status.configure(
            text=(
                f"AI Replay ({rep.get('replay_source', 'OFFLINE')}): "
                f"Cand A orders={cand_a.get('accepted_orders_count', 0)}"
            )
        )
        self.refresh_view()

    @_visible_ui_failure("Offline acceptance suite", "lbl_action_status")
    def on_run_full_suite(self) -> None:
        self.controller.run_full_offline_acceptance_suite()
        self.lbl_action_status.configure(text="Offline Acceptance Suite Passed")
        self.refresh_view()

    @_visible_ui_failure("Restart recovery", "lbl_action_status")
    def on_restart_recovery(self) -> None:
        res = self.controller.simulate_restart_recovery()
        self.lbl_action_status.configure(
            text=f"Restart Recovered {res['restored_orders_count']} orders; Bal ${res['restored_balance']:,.2f}"
        )
        self.refresh_view()

    @_visible_ui_failure("Offline PAPER emergency stop", "lbl_action_status")
    def on_emergency_stop(self) -> None:
        rep = self.controller.trigger_emergency_stop()
        self.lbl_action_status.configure(text=f"EMERGENCY STOP ACTIVE ({rep['circuit_state']})")
        self.refresh_view()

    @_visible_ui_failure("Offline PAPER circuit reset", "lbl_action_status")
    def on_reset_stop(self) -> None:
        self.controller.reset_emergency_stop()
        self.lbl_action_status.configure(text="Circuit breaker reset (PAPER Offline)")
        self.refresh_view()

    @_visible_ui_failure("Evidence export", "lbl_action_status")
    def on_export_report(self) -> None:
        chosen = filedialog.asksaveasfilename(
            title="Export Phase 50 Offline Execution Report",
            defaultextension=".json",
            initialfile="phase50_offline_evidence_report.json",
            filetypes=[("JSON files", "*.json")],
            parent=self.dialog_parent,
        )
        if not chosen:
            return
        from pathlib import Path

        out = self.controller.export_evidence_bundle(Path(chosen))
        self.lbl_action_status.configure(text=f"Exported: {out['output_path']}")

    def refresh_view(self) -> None:
        """Synchronize all dashboard cards, order journal, and diagnostics from engine state."""
        eng = self.controller.engine
        readiness = self.controller.evaluate_supervised_readiness()
        summary = self.controller.matrix.summary_counts()
        portfolio = eng.portfolio
        all_orders = eng.state_machine.all_orders
        closed_count = sum(
            1
            for o in all_orders
            if o.state in {OrderState.SETTLED, OrderState.CLOSED, OrderState.SIMULATED_SETTLED}
        )
        pending_uncertain = sum(1 for o in all_orders if o.is_uncertain)

        # Execution mode labels
        self.lbl_mode_paper["practice"].configure(
            text=f"{readiness.boundary_status.value} ({', '.join(readiness.blockers[:2])})"
        )
        self.lbl_mode_paper["broker_verif"].configure(
            text=(
                f"{summary.get('broker_order_verified', 0)} Order Verified / "
                f"{summary.get('settlement_verified', 0)} Settlement Verified / "
                f"{summary.get('read_only_broker_verified', 0)} Read-Only"
            )
        )

        # Account & safety labels
        self.lbl_wallet_authority.configure(
            text=f"{self.controller.observed_wallet_classification} | Layer 5/6 UNVERIFIED"
        )
        self.lbl_broker_conn.configure(
            text=(
                f"{'CONNECTED (SIM)' if eng.is_broker_connected else 'DISCONNECTED'} · "
                f"Circuit: {eng.circuit_state.value}"
            )
        )
        rc = eng.risk_manager.config
        self.lbl_risk_controls.configure(
            text=(
                f"Max=${rc.max_stake_per_trade:.0f} | Conc={rc.max_concurrent_positions} | "
                f"Exp=${rc.max_simultaneous_exposure:.0f} | Int={rc.min_order_interval_seconds:.0f}s"
            )
        )
        if eng.risk_manager.is_halted:
            self.lbl_auth_status.configure(
                text=f"HALTED ({eng.risk_manager.halt_reason[:40]})", foreground="#9c3414"
            )
        else:
            self.lbl_auth_status.configure(
                text="PAPER Offline Permitted · Live NONE", foreground="#17324d"
            )

        # Trading overview labels
        self.lbl_balance.configure(
            text=f"${portfolio.current_balance:,.2f} (Cash ${portfolio.available_cash:,.2f})"
        )
        self.lbl_positions.configure(text=f"{len(eng.open_orders)} / {closed_count}")
        self.lbl_wlt.configure(
            text=f"{portfolio.winning_trades} / {portfolio.losing_trades} / {portfolio.flat_trades}"
        )
        self.lbl_pnl.configure(
            text=f"${portfolio.total_pnl:+,.2f} (Fees ${portfolio.total_fees:.2f})"
        )
        self.lbl_exposure.configure(
            text=f"${eng.state_machine.total_open_exposure:,.2f} / {pending_uncertain} uncertain"
        )

        # Populate Order Journal (includes main engine orders + AI PAPER replay sample orders)
        journal_orders = list(all_orders) + list(self.controller.ai_reference_orders)
        for item in self.tree_orders.get_children():
            self.tree_orders.delete(item)
        for o in reversed(journal_orders[-100:]):
            self.tree_orders.insert(
                "",
                "end",
                values=self._order_row_values(o),
            )

        # Populate Capability Matrix
        for item in self.tree_matrix.get_children():
            self.tree_matrix.delete(item)
        for op in self.controller.matrix.filter_operations():
            self.tree_matrix.insert(
                "",
                "end",
                values=(
                    op.operation_id,
                    op.product_type.value if op.product_type else "Global",
                    op.status.value.upper(),
                    op.evidence_level,
                    "Yes" if op.live_broker_allowed else "No",
                    ", ".join(op.blockers) if op.blockers else "-",
                ),
            )

        # Diagnostics Text Tabs
        proto_payload = {
            "supervised_boundary": readiness.boundary_status.value,
            "blockers": list(readiness.blockers),
            "observed_phase48_classification": self.controller.observed_wallet_classification,
            "capability_counts": summary,
            "last_ai_bridge_summary": self.controller.last_ai_bridge_report,
            "last_supervised_rehearsal": self.controller.last_rehearsal_report,
        }
        self._set_text(self.txt_protocol, json.dumps(proto_payload, indent=2))

        rej_lines = [
            f"{o.order_id} | {o.product_type.value}:{o.symbol} | {o.side.value} | "
            f"${o.stake:.2f} | {o.rejection_reason or 'rejected'}"
            for o in eng.rejected_orders
        ]
        self._set_text(
            self.txt_rejected,
            "\n".join(rej_lines)
            if rej_lines
            else "No rejected orders recorded in current journal.",
        )

        rec_payload = {
            "sqlite_journal_path": str(self.controller.db_path),
            "persisted_orders_count": len(all_orders),
            "uncertain_orders": [o.order_id for o in eng.uncertain_orders],
            "risk_state": eng.risk_manager.to_state_dict(),
            "connection_events": eng.connection_events,
        }
        self._set_text(self.txt_recovery, json.dumps(rec_payload, indent=2))

    @staticmethod
    def _order_row_values(o: PaperOrder) -> tuple[str, ...]:
        source = str(o.metadata.get("signal_source") or o.signal_id)
        broker_ticket = (
            str(o.broker_order_id)
            if o.broker_order_id and not str(o.broker_order_id).startswith("sim_")
            else "NONE (PAPER)"
        )
        settlement_ev = o.close_reason or str(o.metadata.get("candle_direction_outcome") or "-")
        if o.simulated_pnl is not None:
            settlement_ev = f"${o.simulated_pnl:+.2f} | {settlement_ev}"
        return (
            o.order_id,
            source,
            o.product_type.value,
            o.symbol,
            o.side.value.upper(),
            f"${o.stake:.2f}",
            _fmt_ts(o.submitted_ts or o.created_ts),
            _fmt_ts(o.expiry_ts),
            o.state.value.upper(),
            broker_ticket,
            settlement_ev,
            o.rejection_reason or o.reconciliation_reason or "-",
        )

    def tick(self) -> None:
        """Poll cached discovery/telemetry only; never scan, connect, or infer here."""
        if self._preflight_future is not None and self._preflight_future.done():
            future, self._preflight_future = self._preflight_future, None
            try:
                self._apply_preflight(future.result())
            except Exception as exc:  # noqa: BLE001 - discovery failure stays visible
                self._apply_preflight(
                    ContinuousPaperPreflight(
                        accounts=(),
                        models=(),
                        warnings=(f"Discovery failed: {type(exc).__name__}: {exc}",),
                    )
                )
        self._apply_continuous_telemetry()
        self._update_continuous_buttons()

    def busy(self) -> bool:
        """Cheap, non-throwing lifecycle check used by the 500 ms dashboard tick."""
        try:
            return self.continuous_session.is_active
        except Exception:  # noqa: BLE001 - a degraded panel must not block the app
            return False

    def shutdown(self) -> None:
        """Request non-blocking continuous shutdown; release offline SQLite handles."""
        with contextlib.suppress(Exception):
            self.continuous_session.request_stop()
        self.controller.engine.close()
