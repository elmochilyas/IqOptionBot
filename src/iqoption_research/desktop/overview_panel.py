"""Overview workspace: live operational command center backed by real metadata."""

from __future__ import annotations

import json
import math
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk
from typing import Any

from iqoption_research.desktop.theme import COLORS, FONT_SMALL, SPACING
from iqoption_research.desktop.widgets import (
    CardFrame,
    EmptyState,
    KPICard,
    ProgressPanel,
    SectionHeader,
    StatusChip,
    unknown,
)
from iqoption_research.market_data.collection_engine import HistoricalCollectionCoordinator
from iqoption_research.market_data.extended_store import library as load_observation_library
from iqoption_research.research.daily_research import (
    build_daily_research_plan,
    read_research_campaign,
)
from iqoption_research.research.dataset_manager import ResearchDatasetManager
from iqoption_research.research.reservations import (
    ReservationError,
    load_reservations,
    r2_capacity_summary,
    reservation_path,
)


def read_overview_snapshot(root: Path) -> dict[str, Any]:
    """Read real local metadata for Overview without touching R3 outcomes or broker."""
    snapshots = ResearchDatasetManager(root).list_snapshots(exclude_confirmatory=True)
    hist_jobs = HistoricalCollectionCoordinator(root).list_jobs()
    obs_sessions = load_observation_library(root)

    # Designated development reference (never equate largest with recommended)
    dev_ref = next(
        (s for s in snapshots if "dev_filtered" in s.manifest.snapshot_id),
        None,
    )

    # Reservations & R2 expected capacity
    res_manifest = None
    res_err: str | None = None
    res_file = reservation_path(root)
    if res_file.exists():
        try:
            res_manifest = load_reservations(root)
        except Exception as exc:  # noqa: BLE001
            res_err = f"{type(exc).__name__}: {exc}"
    else:
        res_err = "Reservation file missing"

    try:
        r2_cap = int(r2_capacity_summary().get("r2_max_attainable_m1", 14400))
    except Exception:  # noqa: BLE001
        r2_cap = None

    # R2 progress from R2-only registered snapshots (never sum overlapping snapshots)
    r2_snapshots: list[Any] = []
    if res_manifest is not None:
        for snap in snapshots:
            m = snap.manifest
            try:
                info = res_manifest.assert_development_allowed(
                    m.from_ts, m.to_ts, purpose="DEVELOPMENT", snapshot_id=m.snapshot_id
                )
                overlaps = [
                    str(item.get("id", "")) for item in info.get("overlaps", []) if item.get("id")
                ]
                if overlaps == ["R2"]:
                    r2_snapshots.append(snap)
            except ReservationError:
                continue

    r2_eligible: int | str | None
    r2_latest: str | None = None
    r2_provisional = False
    if len(r2_snapshots) == 0:
        r2_eligible = 0
    elif len(r2_snapshots) == 1:
        m = r2_snapshots[0].manifest
        r2_eligible = int(m.total_candles_retained)
        r2_latest = m.to_utc
    else:
        r2_eligible = None
        r2_provisional = True
        r2_latest = max(s.manifest.to_utc for s in r2_snapshots)

    # Recent collection operations (newest first, max 12)
    operations: list[tuple[str, str, str, str]] = []
    for j in hist_jobs[:8]:
        operations.append((
            (j.last_collected_utc or j.requested_to_utc)[:19].replace("T", " "),
            "Historical Backfill",
            f"{j.job_id} ({j.candles_collected_this_session:,} candles, {j.receipt_count} receipts)",
            j.status.value,
        ))
    for obs in obs_sessions[-6:]:
        operations.append((
            str(obs.get("ended_at_utc") or obs.get("started_at_utc") or "Unknown")[:19].replace(
                "T", " "
            ),
            "Continuous Obs",
            f"{obs.get('session_id', 'unknown')} ({obs.get('valid_candles', 0)} valid)",
            str(obs.get("termination_reason") or "UNKNOWN"),
        ))

    # Recent model evaluation metadata (read-only artifacts check; never fabricates)
    eval_summary = "No frozen candidate evaluations recorded"
    reg_dir = root / "artifacts" / "phase42_registry"
    if reg_dir.is_dir():
        eval_files = sorted(reg_dir.glob("*eval*.json"), reverse=True)
        if eval_files:
            try:
                edata = json.loads(eval_files[0].read_text(encoding="utf-8"))
                mid = edata.get("model_id", eval_files[0].stem)
                disp = edata.get("disposition", "NO_DEMONSTRATED_EDGE")
                eval_summary = f"Latest eval: {mid} ({disp})"
            except Exception:  # noqa: BLE001
                eval_summary = f"{len(eval_files)} evaluation artifact(s) on disk"

    r3_meta = "R3 (2026-12-15 → 2026-12-31): Guarded in dev paths"
    if res_manifest is not None:
        r3 = next((r for r in res_manifest.confirmatory), None)
        if r3 is not None:
            r3_meta = (
                f"{r3.id} ({r3.start.strftime('%Y-%m-%d')} → {r3.end.strftime('%Y-%m-%d')}): "
                "Blocked in dev guards (metadata only)"
            )
    elif res_err:
        r3_meta = f"Reservation guard unavailable ({res_err})"

    return {
        "snapshots_count": len(snapshots),
        "dev_ref_id": dev_ref.manifest.snapshot_id if dev_ref is not None else None,
        "dev_ref_candles": dev_ref.manifest.total_candles_retained if dev_ref is not None else None,
        "r2_capacity": r2_cap,
        "r2_eligible": r2_eligible,
        "r2_provisional": r2_provisional,
        "r2_snapshot_count": len(r2_snapshots),
        "r2_latest": r2_latest,
        "r3_meta": r3_meta,
        "eval_summary": eval_summary,
        "daily_research_plan": build_daily_research_plan(root),
        "research_campaign": read_research_campaign(root),
        "operations": operations[:12],
    }


class OverviewPanel(ttk.Frame):
    """Structured dark-theme operator command center backed by real metadata."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        on_navigate: Callable[[str], None] | None = None,
        on_preview_daily: Callable[[], None] | None = None,
        on_run_daily: Callable[[], None] | None = None,
        on_cancel_daily: Callable[[], None] | None = None,
        on_view_evidence: Callable[[], None] | None = None,
        on_export_evidence: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent, style="TFrame", padding=SPACING["m"])
        self._on_navigate = on_navigate
        self._operations: list[tuple[str, str, str, str]] = []
        self._daily_operation_active = False
        self._daily_operation_status: str | None = None

        SectionHeader(
            self,
            "Overview",
            "EURUSD M1 research workstation — NO_DEMONSTRATED_EDGE · Genuine execution DISABLED (Authority: NONE).",
        ).pack(fill="x", pady=(0, SPACING["m"]))

        # --- 1. Four Primary KPI Cards (Compact) ------------------------------
        kpi_row = ttk.Frame(self, style="TFrame")
        kpi_row.pack(fill="x", pady=(0, SPACING["m"]))
        for col_idx in range(4):
            kpi_row.columnconfigure(col_idx, weight=1, uniform="kpi")

        self.kpi_historical = KPICard(
            kpi_row, "Development Reference", icon="⛁", tone="info", compact=True
        )
        self.kpi_historical.set(value="Loading…", note="Scanning snapshots")
        self.kpi_historical.grid(row=0, column=0, sticky="nsew", padx=(0, SPACING["s"]))

        self.kpi_collection = KPICard(
            kpi_row, "Collection Process", icon="◫", tone="neutral", compact=True
        )
        self.kpi_collection.set(value="Idle", note="No active collection")
        self.kpi_collection.grid(row=0, column=1, sticky="nsew", padx=SPACING["xs"])

        self.kpi_research = KPICard(
            kpi_row, "Research Verdict", icon="◈", tone="warning", compact=True
        )
        self.kpi_research.set(value="NO_DEMONSTRATED_EDGE", note="Offline research only")
        self.kpi_research.grid(row=0, column=2, sticky="nsew", padx=SPACING["xs"])

        self.kpi_execution = KPICard(
            kpi_row, "Execution Authority", icon="◉", tone="error", compact=True
        )
        self.kpi_execution.set(value="NONE (Disabled)", note="Genuine orders blocked")
        self.kpi_execution.grid(row=0, column=3, sticky="nsew", padx=(SPACING["s"], 0))

        # --- 2. Middle Split: R2 Progress (left) + System & Governance (right)
        mid = ttk.Frame(self, style="TFrame")
        mid.pack(fill="x", pady=(0, SPACING["m"]))
        mid.columnconfigure(0, weight=3)
        mid.columnconfigure(1, weight=2)

        campaign_card = CardFrame(mid, padding=SPACING["card"])
        campaign_card.grid(row=0, column=0, sticky="nsew", padx=(0, SPACING["s"]))
        cb = campaign_card.body

        camp_hdr = ttk.Frame(cb, style="Surface.TFrame")
        camp_hdr.pack(fill="x", pady=(0, SPACING["xs"]))
        ttk.Label(camp_hdr, text="Fresh R2 Development Data", style="Heading.TLabel").pack(
            side="left"
        )
        self._r2_chip = StatusChip(camp_hdr, "R2 Capacity: Calculating…", state="info")
        self._r2_chip.pack(side="right")

        ttk.Label(
            cb,
            text="R2 window (2026-12-01 → 2026-12-14): regular-market M1 capacity calculated from reservation & market calendar.",
            style="SurfaceSecondary.TLabel",
            wraplength=580,
        ).pack(anchor="w", pady=(0, SPACING["s"]))

        campaign_detail = ttk.Frame(cb, style="Surface.TFrame")
        campaign_detail.pack(fill="x", pady=(0, SPACING["xs"]))
        campaign_text = ttk.Frame(campaign_detail, style="Surface.TFrame")
        campaign_text.pack(side="left", fill="x", expand=True)
        self._research_campaign = tk.Text(
            campaign_text,
            width=50,
            height=5,
            wrap="word",
            font=FONT_SMALL,
            relief="flat",
            borderwidth=0,
            padx=4,
            pady=4,
            background=COLORS["surface"],
            foreground=COLORS["text_secondary"],
            insertbackground=COLORS["text"],
        )
        campaign_scroll = ttk.Scrollbar(
            campaign_text, orient="vertical", command=self._research_campaign.yview
        )
        self._research_campaign.configure(yscrollcommand=campaign_scroll.set, state="disabled")
        self._research_campaign.pack(side="left", fill="x", expand=True)
        campaign_scroll.pack(side="right", fill="y")
        self._research_campaign.configure(state="normal")
        self._research_campaign.insert("1.0", "Research campaign evidence: N/A")
        self._research_campaign.configure(state="disabled")
        self._campaign_chart = tk.Canvas(
            campaign_detail,
            width=180,
            height=83,
            background=COLORS["surface"],
            highlightthickness=0,
        )
        self._campaign_chart.pack(side="right", fill="y", padx=(SPACING["xs"], 0))

        daily_actions = ttk.Frame(cb, style="Surface.TFrame")
        daily_actions.pack(fill="x", pady=(0, SPACING["xs"]))
        for index, (label, callback, style_name) in enumerate((
            ("Preview Daily Update", on_preview_daily, "TButton"),
            ("Run Daily Research Update", on_run_daily, "Primary.TButton"),
            ("Cancel", on_cancel_daily, "TButton"),
            ("View Latest Evidence", on_view_evidence, "TButton"),
            ("Export Evidence", on_export_evidence, "TButton"),
        )):
            button = ttk.Button(
                daily_actions,
                text=label,
                command=callback or (lambda: None),
                style=style_name,
            )
            daily_actions.columnconfigure(index, weight=1, uniform="daily-actions")
            button.grid(row=0, column=index, sticky="ew", padx=(0, SPACING["xs"]))
            if label == "Run Daily Research Update":
                self.btn_run_daily = button
            elif label == "Cancel":
                self.btn_cancel_daily = button
        self.btn_cancel_daily.state(["disabled"])

        stats_row = ttk.Frame(cb, style="Surface.TFrame")
        stats_row.pack(fill="x", pady=(0, SPACING["s"]))
        for i in range(3):
            stats_row.columnconfigure(i, weight=1)

        self._camp_eligible = self._stat_cell(stats_row, 0, "R2 Retained", "Loading…")
        self._camp_target = self._stat_cell(stats_row, 1, "R2 M1 Capacity", "Loading…")
        self._camp_latest = self._stat_cell(stats_row, 2, "Latest R2 Timestamp", "Unknown")

        self.campaign_progress = ProgressPanel(cb)
        self.campaign_progress.configure(style="Surface.TFrame")
        for child in self.campaign_progress.winfo_children():
            if isinstance(child, ttk.Label):
                child.configure(style="SurfaceSecondary.TLabel")
        self.campaign_progress.set("Scanning R2 snapshots…", 0.0)
        self.campaign_progress.pack(fill="x", pady=(0, SPACING["s"]))

        camp_actions = ttk.Frame(cb, style="Surface.TFrame")
        camp_actions.pack(fill="x")
        if on_navigate is not None:
            for idx, (label, target, style_name) in enumerate((
                ("Open Data Collection", "Data Collection", "Primary.TButton"),
                ("Open Data Library", "Data Library", "TButton"),
                ("Open AI Research", "AI Research", "TButton"),
                ("Accounts", "Accounts", "TButton"),
                ("Settings", "Settings", "TButton"),
            )):

                def _nav(t: str = target) -> None:
                    on_navigate(t)

                ttk.Button(
                    camp_actions,
                    text=label,
                    style=style_name,
                    command=_nav,
                ).pack(side="left", padx=(0 if idx == 0 else SPACING["xs"], 0))

        # System Health & Governance Card
        health_card = CardFrame(mid, padding=SPACING["card"])
        health_card.grid(row=0, column=1, sticky="nsew", padx=(SPACING["xs"], 0))
        hb = health_card.body

        ttk.Label(hb, text="Account, Connection & Protection", style="Heading.TLabel").pack(
            anchor="w", pady=(0, SPACING["s"])
        )

        self._health_accounts = self._health_row(hb, "Saved Accounts", "Checking…", "neutral")
        self._health_conn = self._health_row(hb, "Active Connection", "DISCONNECTED", "neutral")
        self._health_collector = self._health_row(
            hb, "Collection Service", "Ready (Offline)", "neutral"
        )
        self._health_protection = self._health_row(
            hb, "R3 Confirmatory", "Guarded (Metadata Only)", "success"
        )
        self._r3_detail_lbl = ttk.Label(
            hb,
            text="R3 protection metadata loading…",
            style="SurfaceSecondary.TLabel",
            wraplength=380,
        )
        self._r3_detail_lbl.pack(anchor="w", pady=(SPACING["xs"], 0))
        self._eval_detail_lbl = ttk.Label(
            hb,
            text="Model evaluations: checking…",
            style="SurfaceSecondary.TLabel",
            wraplength=380,
        )
        self._eval_detail_lbl.pack(anchor="w", pady=(2, 0))

        # --- 3. Recent Collection & Evaluation Activity ----------------------
        activity_card = CardFrame(self, padding=SPACING["card"])
        activity_card.pack(fill="both", expand=True)
        ab = activity_card.body

        act_hdr = ttk.Frame(ab, style="Surface.TFrame")
        act_hdr.pack(fill="x", pady=(0, SPACING["xs"]))
        ttk.Label(
            act_hdr, text="Recent Collection & Evaluation Activity", style="Heading.TLabel"
        ).pack(side="left")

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
            ("time", "UTC Time", 165),
            ("subsystem", "Subsystem", 145),
            ("action", "Operation", 420),
            ("status", "Status", 160),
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
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, style="Surface.TLabel").pack(side="left")
        chip = StatusChip(row, value, state=state)
        chip.pack(side="right")
        return chip

    def apply_snapshot(self, snap: dict[str, Any]) -> None:
        """Apply real backend metadata from read_overview_snapshot()."""
        dev_id = snap.get("dev_ref_id")
        dev_cnt = snap.get("dev_ref_candles")
        if dev_id and isinstance(dev_cnt, int):
            self.kpi_historical.set(value=f"{dev_cnt:,}", note=str(dev_id), tone="info")
        else:
            self.kpi_historical.set(
                value="Not Designated",
                note=f"{snap.get('snapshots_count', 0)} snapshot(s) registered",
                tone="neutral",
            )

        r2_cap = snap.get("r2_capacity")
        r2_cap_str = f"{r2_cap:,}" if isinstance(r2_cap, int) else "Unavailable"
        self._camp_target.configure(text=r2_cap_str)
        self._r2_chip.set(f"R2 Capacity: {r2_cap_str} M1", state="info" if r2_cap else "warning")

        r2_eligible = snap.get("r2_eligible")
        r2_provisional = bool(snap.get("r2_provisional"))
        if r2_provisional:
            cnt = snap.get("r2_snapshot_count", 0)
            self._camp_eligible.configure(text=f"Provisional ({cnt} snapshots)")
            self.campaign_progress.set(
                f"{cnt} overlapping R2 snapshots (not summed; capacity {r2_cap_str} M1)", 0.0
            )
        elif isinstance(r2_eligible, int) and isinstance(r2_cap, int) and r2_cap > 0:
            pct = min(100.0, (r2_eligible / float(r2_cap)) * 100.0)
            self._camp_eligible.configure(text=f"{r2_eligible:,}")
            self.campaign_progress.set(
                f"{r2_eligible:,} / {r2_cap:,} R2 regular-market M1 bars ({pct:.1f}%)", pct
            )
        else:
            self._camp_eligible.configure(text=unknown(r2_eligible))
            self.campaign_progress.set("R2 capacity unavailable", 0.0)

        self._camp_latest.configure(text=str(snap.get("r2_latest") or "None"))
        if snap.get("r3_meta"):
            self._r3_detail_lbl.configure(text=str(snap["r3_meta"]))
        if snap.get("eval_summary"):
            self._eval_detail_lbl.configure(text=str(snap["eval_summary"]))
        campaign = snap.get("research_campaign") or {}
        plan = snap.get("daily_research_plan") or {}
        self._research_campaign.configure(state="normal")
        self._research_campaign.delete("1.0", "end")
        self._research_campaign.insert("1.0", self._format_research_campaign(campaign, plan))
        self._research_campaign.configure(state="disabled")
        self._research_campaign.yview_moveto(0)
        self._draw_research_chart(campaign.get("references", []))

        ops = snap.get("operations") or []
        if ops:
            self._empty_activity.pack_forget()
            self.ops_tree.pack(fill="both", expand=True)
            self.ops_tree.delete(*self.ops_tree.get_children())
            for item in ops:
                self.ops_tree.insert("", "end", values=item)

    @staticmethod
    def _format_research_campaign(campaign: dict[str, Any], plan: dict[str, Any]) -> str:
        def display(value: Any) -> str:
            return "N/A" if value is None else str(value)

        coverage = plan.get("coverage", [])
        latest_boundary = max(
            (
                str(item["latest_verified_boundary_utc"])
                for item in coverage
                if item.get("latest_verified_boundary_utc")
            ),
            default="N/A",
        )
        latest_run = campaign.get("latest_daily_run") or {}
        lines = [
            f"Verdict: {display(campaign.get('verdict'))} · Execution authority: "
            f"{display(campaign.get('execution_authority'))}",
            f"Latest verified market-data boundary: {latest_boundary} · Latest daily update: "
            f"{display(latest_run.get('updated_at_utc'))} "
            f"({display(latest_run.get('status'))})",
        ]
        for reference in campaign.get("references", []):
            model_id = reference.get("frozen_model_id", "N/A")
            objective = reference.get("objective", "N/A")
            if not reference.get("available"):
                lines.append(
                    f"{objective}: {model_id} · Freeze "
                    f"{display(reference.get('actual_freeze_utc'))} · Cutoff "
                    f"{display(reference.get('effective_prospective_cutoff_utc'))} · Metrics: N/A"
                )
                continue
            summary = reference.get("summary", {})
            hgb = summary.get("hgb_metrics", {})
            comparisons = summary.get("benchmark_comparisons", {})
            daily = reference.get("daily_metrics") or {}
            days = int(summary.get("distinct_eval_days", 0))
            non_overlapping = int(summary.get("non_overlapping_observations", 0))
            lines.extend((
                f"{objective}: {model_id} · Freeze "
                f"{display(reference.get('actual_freeze_utc'))} · "
                f"Cutoff {display(reference.get('effective_prospective_cutoff_utc'))}",
                f"  Latest day: {display(daily.get('date'))} n={display(daily.get('count'))} "
                f"RMSE={display(daily.get('rmse'))} MAE={display(daily.get('mae'))} "
                f"R²={display(daily.get('r2'))}",
                f"  Cumulative: dates {days}/10 · non-overlap {non_overlapping}/1,000 · "
                f"RMSE={display(hgb.get('rmse'))} MAE={display(hgb.get('mae'))} "
                f"R²={display(hgb.get('r2'))} "
                f"non-overlap R²={display(hgb.get('non_overlapping_r2'))}",
                f"  Cumulative status: {display(summary.get('status'))}",
            ))
            for benchmark, comparison in comparisons.items():
                lines.append(
                    f"  vs {benchmark}: improvement="
                    f"{display(comparison.get('hgb_non_ov_rmse_reduction_pct'))}% · "
                    f"95% CI={display(comparison.get('drmse_95ci'))} · "
                    f"adjusted p={display(comparison.get('holm_p'))}"
                )
        lines.append(
            "Minimum counts track sufficiency only; they do not establish statistical significance."
        )
        return "\n".join(lines)

    def _draw_research_chart(self, references: list[dict[str, Any]]) -> None:
        canvas = self._campaign_chart
        canvas.delete("all")
        width = max(canvas.winfo_width(), 180)
        height = max(canvas.winfo_height(), 83)
        dates = sorted({
            str(point["date"])
            for reference in references
            for point in reference.get("daily_series", [])
            if point.get("date")
            and isinstance(point.get("rmse"), (int, float))
            and math.isfinite(float(point["rmse"]))
        })
        if not dates:
            canvas.create_text(
                width // 2,
                height // 2,
                text="Daily RMSE: N/A",
                fill=COLORS["muted"],
                font=FONT_SMALL,
            )
            return

        colors = {"VOLATILITY": COLORS["accent_hi"], "MAGNITUDE_ABS": COLORS["warning"]}
        series_by_date = {
            reference.get("objective"): {
                str(point["date"]): float(point["rmse"])
                for point in reference.get("daily_series", [])
                if point.get("date")
                and isinstance(point.get("rmse"), (int, float))
                and math.isfinite(float(point["rmse"]))
            }
            for reference in references
        }
        values = [value for series in series_by_date.values() for value in series.values()]
        low, high = min(values), max(values)
        if high <= low:
            low, high = max(0.0, low * 0.9), high * 1.1 + 1e-12
        left, right, top, bottom = 28, width - 8, 24, height - 16
        x_for = {
            day: left + (right - left) * index / max(1, len(dates) - 1)
            for index, day in enumerate(dates)
        }
        for objective, series in series_by_date.items():
            points = [
                (
                    x_for[day],
                    bottom - (value - low) / (high - low) * (bottom - top),
                )
                for day, value in series.items()
                if day in x_for
            ]
            color = colors.get(str(objective), COLORS["text_secondary"])
            if len(points) > 1:
                flattened = [coord for point in points for coord in point]
                canvas.create_line(*flattened, fill=color, width=2)
            for x, y in points:
                canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline=color)
        canvas.create_text(
            left, 9, text="Daily RMSE", anchor="w", fill=COLORS["text_secondary"], font=FONT_SMALL
        )
        canvas.create_text(
            left, height - 4, text=dates[0], anchor="sw", fill=COLORS["muted"], font=("Segoe UI", 7)
        )
        canvas.create_text(
            right,
            height - 4,
            text=dates[-1],
            anchor="se",
            fill=COLORS["muted"],
            font=("Segoe UI", 7),
        )
        legend_x = max(left + 65, right - 102)
        for offset, objective in enumerate(("VOLATILITY", "MAGNITUDE_ABS")):
            canvas.create_line(
                legend_x + offset * 54,
                9,
                legend_x + offset * 54 + 8,
                9,
                fill=colors[objective],
                width=2,
            )
            canvas.create_text(
                legend_x + offset * 54 + 11,
                9,
                text="VOL" if objective == "VOLATILITY" else "ABS",
                anchor="w",
                fill=COLORS["text_secondary"],
                font=("Segoe UI", 7),
            )

    def set_daily_operation_active(self, active: bool, status: str | None = None) -> None:
        self._daily_operation_active = active
        if status:
            self._daily_operation_status = status
        self.btn_run_daily.state(["disabled"] if active else ["!disabled"])
        self.btn_cancel_daily.state(["!disabled"] if active else ["disabled"])
        if status:
            tone = (
                "warning" if active else "error" if status in {"FAILED", "CANCELLED"} else "success"
            )
            self.kpi_collection.set(
                value=status,
                note="Active daily research operation"
                if active
                else "Latest daily research status",
                tone=tone,
            )

    def update_state(self, state: dict[str, Any]) -> None:
        """Update live account, connection, and active process cards."""
        if "accounts_count" in state:
            cnt = state["accounts_count"]
            sel = state.get("selected_account", "None")
            if isinstance(cnt, int):
                self._health_accounts.set(
                    f"{cnt} Saved ({sel})" if cnt > 0 else "None Saved",
                    state="success" if cnt > 0 and sel != "None" else "warning",
                )
            else:
                self._health_accounts.set(unknown(cnt), state="neutral")

        if "connection" in state:
            conn = str(state["connection"]).upper()
            tone = {
                "CONNECTED": "success",
                "CONNECTING": "warning",
                "RECONNECTING": "warning",
                "STOPPING": "warning",
                "FAILED": "error",
            }.get(conn, "neutral")
            self._health_conn.set(conn, state=tone)

        if "active_job" in state:
            job = state["active_job"]
            job_state = str(state.get("active_job_state", "Idle"))
            if self._daily_operation_active:
                status = self._daily_operation_status or "Running"
                self.kpi_collection.set(
                    value=status, note="Active daily research operation", tone="warning"
                )
            elif job not in (None, "None", "idle"):
                tone = "success" if job_state == "CONNECTED" else "info"
                self.kpi_collection.set(value=job_state, note=f"Active: {job}", tone=tone)
                self._health_collector.set(job_state, state=tone)
            elif self._daily_operation_status:
                status = self._daily_operation_status
                tone = "error" if status in {"FAILED", "CANCELLED"} else "success"
                self.kpi_collection.set(
                    value=status, note="Latest daily research status", tone=tone
                )
                self._health_collector.set("Ready (Offline)", state="neutral")
            else:
                self.kpi_collection.set(value="Idle", note="No active collection", tone="neutral")
                self._health_collector.set("Ready (Offline)", state="neutral")

    def add_operation(self, utc_time: str, subsystem: str, action: str, status: str) -> None:
        if not self._operations:
            self._empty_activity.pack_forget()
            self.ops_tree.pack(fill="both", expand=True)
        self._operations.insert(0, (utc_time, subsystem, action, status))
        self.ops_tree.insert("", 0, values=(utc_time, subsystem, action, status))
        children = self.ops_tree.get_children()
        if len(children) > 50:
            self.ops_tree.delete(children[-1])
