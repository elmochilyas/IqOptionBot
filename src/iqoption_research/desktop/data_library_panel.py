"""Structured dark-theme Data Library workspace (Research Datasets, Collection Sessions, Reservations)."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tkinter as tk
from concurrent.futures import Future
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from iqoption_research.desktop.theme import COLORS, FONT_MONO, SPACING
from iqoption_research.desktop.widgets import (
    CardFrame,
    DataTable,
    EmptyState,
    KPICard,
    ProgressPanel,
    SectionHeader,
    StatusChip,
)
from iqoption_research.market_data.collection_engine import (
    CollectionProgress,
    HistoricalCollectionCoordinator,
)
from iqoption_research.market_data.extended_store import library as load_observation_library
from iqoption_research.ml.partitions import PartitionManifest
from iqoption_research.research.dataset_manager import (
    ResearchDatasetManager,
    ResearchDatasetSnapshot,
)
from iqoption_research.research.reservations import (
    ReservationError,
    ReservationManifest,
    load_reservations,
    reservation_path,
)

logger = logging.getLogger(__name__)


def _human_dataset_name(snapshot: ResearchDatasetSnapshot) -> str:
    """Build a concise human-readable dataset label without hiding the ID."""
    m = snapshot.manifest
    tf_label = (
        f"M{m.candle_size_seconds // 60}"
        if m.candle_size_seconds % 60 == 0
        else f"{m.candle_size_seconds}s"
    )
    if "dev_filtered" in m.snapshot_id:
        return f"{m.symbol} {tf_label} · Filtered Dev Reference"
    date_tag = m.from_utc[:10] if m.from_utc else "unknown"
    return f"{m.symbol} {tf_label} · {date_tag} ({m.total_candles_retained:,})"


def _format_provenance(breakdown: dict[str, int], total: int) -> str:
    if not breakdown or total <= 0:
        return "Unknown"
    legacy = int(breakdown.get("LEGACY_AUTHENTIC_COLLECTION", 0))
    live = int(breakdown.get("EXTENDED_LIVE_COLLECTION", 0))
    if legacy == total:
        return "Catalog (100%)"
    if live == total:
        return "Live Obs (100%)"
    parts: list[str] = []
    if legacy:
        parts.append(f"Catalog {legacy:,}")
    if live:
        parts.append(f"Live {live:,}")
    other = total - legacy - live
    if other > 0:
        parts.append(f"Other {other:,}")
    return " · ".join(parts) if parts else "Mixed"


def _classify_reservation(
    reservations: ReservationManifest | None,
    reservation_err: str | None,
    from_ts: int,
    to_ts: int,
    snapshot_id: str,
) -> tuple[str, str, str]:
    """Return (purpose_label, protection_label, dev_eligibility_detail)."""
    if reservations is None:
        reason = reservation_err or "Reservation metadata unavailable"
        return (
            "Unknown",
            "Unknown (No Reservation)",
            f"UNKNOWN ({reason})",
        )
    try:
        info = reservations.assert_development_allowed(
            from_ts, to_ts, purpose="DEVELOPMENT", snapshot_id=snapshot_id
        )
        overlaps = [str(item.get("id", "")) for item in info.get("overlaps", [])]
        overlap_str = "/".join(x for x in overlaps if x) or "Development"
        return (
            f"{overlap_str} Dev",
            "Development Allowed",
            f"ELIGIBLE ({overlap_str} Development)",
        )
    except ReservationError as exc:
        return (
            "Confirmatory (R3)",
            "BLOCKED (R3 Confirmatory)",
            f"BLOCKED FOR DEVELOPMENT ({exc})",
        )


def _find_matching_partition_manifest(
    root: Path, snapshot_manifest: Any
) -> PartitionManifest | None:
    """Return the PartitionManifest bound to the exact snapshot ID and SHA-256."""
    p_dir = root / "data" / "partitions"
    if not p_dir.is_dir():
        return None
    expected_sha = (
        getattr(snapshot_manifest, "parquet_sha256", None) or snapshot_manifest.sha256_checksum
    )
    for p_file in sorted(p_dir.glob("*.json"), reverse=True):
        try:
            part = PartitionManifest.load(p_file)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed reading partition manifest %s: %s", p_file, exc)
            continue
        if (
            part.snapshot_id == snapshot_manifest.snapshot_id
            and part.snapshot_sha256 == expected_sha
        ):
            return part
    return None


def _read_library_state(root: Path) -> dict[str, Any]:
    """Load snapshots, collection jobs, observation sessions, and reservations off-thread."""
    snapshots = ResearchDatasetManager(root).list_snapshots()
    hist_jobs = HistoricalCollectionCoordinator(root).list_jobs()
    obs_sessions = load_observation_library(root)

    res_path = reservation_path(root)
    reservations: ReservationManifest | None = None
    reservation_err: str | None = None
    if not res_path.exists():
        reservation_err = f"Reservation file missing: {res_path.name}"
    else:
        try:
            reservations = load_reservations(root)
        except Exception as exc:  # noqa: BLE001
            reservation_err = f"{type(exc).__name__}: {exc}"

    partitions_by_snapshot: dict[str, PartitionManifest | None] = {}
    for snap in snapshots:
        partitions_by_snapshot[snap.manifest.snapshot_id] = _find_matching_partition_manifest(
            root, snap.manifest
        )

    return {
        "snapshots": snapshots,
        "hist_jobs": hist_jobs,
        "obs_sessions": obs_sessions,
        "reservations": reservations,
        "reservation_err": reservation_err,
        "partitions_by_snapshot": partitions_by_snapshot,
    }


class DataLibraryPanel(ttk.Frame):
    """Structured Data Library workspace with Datasets, Sessions, and Reservations."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        dashboard: Any = None,
        root: Path | None = None,
    ) -> None:
        super().__init__(parent, style="TFrame", padding=SPACING["l"])
        self.dashboard = dashboard
        self.root = Path(root if root is not None else dashboard.root)

        self._snapshots: list[ResearchDatasetSnapshot] = []
        self._snapshots_by_id: dict[str, ResearchDatasetSnapshot] = {}
        self._integrity_cache: dict[str, str] = {}
        self._partitions_by_snapshot: dict[str, PartitionManifest | None] = {}
        self._hist_jobs_by_id: dict[str, CollectionProgress] = {}
        self._obs_sessions_by_id: dict[str, dict[str, Any]] = {}
        self._reservations: ReservationManifest | None = None
        self._reservation_err: str | None = None

        self._selected_snapshot_id: str | None = None
        self._selected_session_key: str | None = None
        self._pending_select_snapshot_id: str | None = None

        self._refresh_future: Future[dict[str, Any]] | None = None
        self._verify_future: Future[tuple[str, bool]] | None = None
        self._poll_after_id: str | None = None

        self._build_header()
        self._build_kpis()
        self._build_sections()
        self.refresh()

    # --- Layout Construction -----------------------------------------------
    def _build_header(self) -> None:
        hdr_row = ttk.Frame(self, style="TFrame")
        hdr_row.pack(fill="x", pady=(0, SPACING["m"]))

        SectionHeader(
            hdr_row,
            "Data Library",
            "Registered research snapshots, collection sessions, and chronological reservations — offline metadata only.",
        ).pack(side="left", fill="x", expand=True)

        actions = ttk.Frame(hdr_row, style="TFrame")
        actions.pack(side="right", anchor="ne")
        self.status_chip = StatusChip(actions, "Ready", state="neutral")
        self.status_chip.pack(side="left", padx=(0, SPACING["s"]))
        self.btn_refresh = ttk.Button(actions, text="Refresh Library", command=self.refresh)
        self.btn_refresh.pack(side="left")

        self.progress = ProgressPanel(self)
        self.progress.pack(fill="x", pady=(0, SPACING["s"]))
        self.progress.pack_forget()

    def _build_kpis(self) -> None:
        kpi_row = ttk.Frame(self, style="TFrame")
        kpi_row.pack(fill="x", pady=(0, SPACING["m"]))
        for col_idx in range(4):
            kpi_row.columnconfigure(col_idx, weight=1, uniform="dl_kpi")

        self.kpi_snapshots = KPICard(kpi_row, "Registered Snapshots", icon="⛁", tone="info")
        self.kpi_snapshots.grid(row=0, column=0, sticky="nsew", padx=(0, SPACING["s"]))

        self.kpi_reference = KPICard(kpi_row, "Largest Snapshot", icon="◈", tone="neutral")
        self.kpi_reference.grid(row=0, column=1, sticky="nsew", padx=SPACING["xs"])

        self.kpi_sessions = KPICard(kpi_row, "Collection Activity", icon="◫", tone="neutral")
        self.kpi_sessions.grid(row=0, column=2, sticky="nsew", padx=SPACING["xs"])

        self.kpi_reservations = KPICard(kpi_row, "Reservation Policy", icon="▣", tone="success")
        self.kpi_reservations.grid(row=0, column=3, sticky="nsew", padx=(SPACING["s"], 0))

    def _build_sections(self) -> None:
        self.section_notebook = ttk.Notebook(self)
        self.section_notebook.pack(fill="both", expand=True)

        self.datasets_tab = ttk.Frame(self.section_notebook, style="TFrame", padding=SPACING["m"])
        self.sessions_tab = ttk.Frame(self.section_notebook, style="TFrame", padding=SPACING["m"])
        self.reservations_tab = ttk.Frame(
            self.section_notebook, style="TFrame", padding=SPACING["m"]
        )

        self.section_notebook.add(self.datasets_tab, text="Research Datasets")
        self.section_notebook.add(self.sessions_tab, text="Collection Sessions")
        self.section_notebook.add(self.reservations_tab, text="Data Reservations")

        self._build_datasets_tab()
        self._build_sessions_tab()
        self._build_reservations_tab()

    def _build_datasets_tab(self) -> None:
        self.datasets_tab.columnconfigure(0, weight=1)
        self.datasets_tab.rowconfigure(0, weight=3)
        self.datasets_tab.rowconfigure(1, weight=2)

        self.datasets_table = DataTable(
            self.datasets_tab,
            columns=[
                ("name", "Dataset", 220),
                ("asset", "Asset", 68),
                ("tf", "TF", 48),
                ("date_range", "Date Range (UTC)", 175),
                ("retained", "Candles", 80),
                ("provenance", "Provenance", 130),
                ("integrity", "Integrity", 110),
                ("purpose", "Purpose", 95),
                ("protection", "Protection", 125),
            ],
            searchable=True,
            empty_title="No registered research snapshots found",
            empty_hint="Register a snapshot from Historical Backfill or Model Laboratory, then click Refresh Library.",
            on_select=self._on_dataset_selected,
        )
        self.datasets_table.grid(row=0, column=0, sticky="nsew", pady=(0, SPACING["m"]))

        detail_card = CardFrame(self.datasets_tab, padding=SPACING["card"])
        detail_card.grid(row=1, column=0, sticky="nsew")
        body = detail_card.body

        hdr = ttk.Frame(body, style="Surface.TFrame")
        hdr.pack(fill="x", pady=(0, SPACING["s"]))
        self.ds_detail_title = ttk.Label(
            hdr, text="Select a research snapshot to inspect", style="Heading.TLabel"
        )
        self.ds_detail_title.pack(side="left")

        btn_bar = ttk.Frame(hdr, style="Surface.TFrame")
        btn_bar.pack(side="right")
        self.btn_verify_integrity = ttk.Button(
            btn_bar,
            text="Verify Integrity",
            command=self._verify_selected_snapshot,
            state="disabled",
        )
        self.btn_verify_integrity.pack(side="left", padx=(0, SPACING["xs"]))
        self.btn_open_ai = ttk.Button(
            btn_bar,
            text="Open in AI Research",
            command=self._open_selected_in_ai_research,
            state="disabled",
        )
        self.btn_open_ai.pack(side="left", padx=(0, SPACING["xs"]))
        self.btn_open_folder = ttk.Button(
            btn_bar,
            text="Open Storage Folder",
            command=self._open_selected_folder,
            state="disabled",
        )
        self.btn_open_folder.pack(side="left", padx=(0, SPACING["xs"]))
        self.btn_view_manifest = ttk.Button(
            btn_bar,
            text="View Advanced Manifest",
            command=self._open_advanced_manifest_modal,
            state="disabled",
        )
        self.btn_view_manifest.pack(side="left")

        self.ds_empty = EmptyState(
            body,
            "No dataset selected",
            "Choose a snapshot row above to inspect provenance, reservation protection, and matching partition status.",
        )
        self.ds_empty.pack(fill="both", expand=True)

        self.ds_detail_grid = ttk.Frame(body, style="Surface.TFrame")
        self.ds_detail_grid.columnconfigure(0, weight=1)
        self.ds_detail_grid.columnconfigure(1, weight=1)
        self.ds_detail_grid.columnconfigure(2, weight=1)

        self._ds_fields: dict[str, ttk.Label] = {}
        field_specs = [
            ("snapshot_id", "Snapshot ID", 0, 0),
            ("asset_tf", "Asset / Timeframe", 0, 1),
            ("created_at", "Created (UTC)", 0, 2),
            ("date_range", "Historical Range", 1, 0),
            ("counts", "Discovered / Retained", 1, 1),
            ("quality", "Duplicates / Conflicts", 1, 2),
            ("gaps", "Missing Boundaries / Closures", 2, 0),
            ("provenance", "Provenance Breakdown", 2, 1),
            ("sources", "Contributing Sources", 2, 2),
            ("integrity", "Integrity Status", 3, 0),
            ("sufficiency", "Training Sufficiency", 3, 1),
            ("protection", "Development & Reservation", 3, 2),
        ]
        for key, title, r, c in field_specs:
            cell = ttk.Frame(self.ds_detail_grid, style="Surface.TFrame")
            cell.grid(row=r, column=c, sticky="nw", padx=(0, SPACING["m"]), pady=(0, SPACING["s"]))
            ttk.Label(cell, text=title, style="CardTitle.TLabel").pack(anchor="w")
            val_lbl = ttk.Label(cell, text="—", style="Surface.TLabel", wraplength=340)
            val_lbl.pack(anchor="w")
            self._ds_fields[key] = val_lbl

        part_box = ttk.Frame(self.ds_detail_grid, style="Elevated.TFrame", padding=SPACING["s"])
        part_box.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(SPACING["xs"], 0))
        ttk.Label(
            part_box, text="4-Way Chronological Partition Binding", style="Elevated.TLabel"
        ).pack(anchor="w")
        self.ds_partition_label = ttk.Label(
            part_box,
            text="No partition registered for this dataset.",
            style="Elevated.TLabel",
            wraplength=980,
        )
        self.ds_partition_label.pack(anchor="w", pady=(2, 0))

    def _build_sessions_tab(self) -> None:
        self.sessions_tab.columnconfigure(0, weight=1)
        self.sessions_tab.rowconfigure(0, weight=3)
        self.sessions_tab.rowconfigure(1, weight=2)

        self.sessions_table = DataTable(
            self.sessions_tab,
            columns=[
                ("session_id", "Session / Job ID", 205),
                ("collection_type", "Type", 145),
                ("requested", "Requested", 140),
                ("actual_range", "Actual Range", 160),
                ("retained", "Retained", 75),
                ("eligible", "Research Eligible", 130),
                ("integrity", "Integrity", 95),
                ("missing", "Gaps", 60),
                ("termination", "Termination / Status", 150),
            ],
            searchable=True,
            empty_title="No collection jobs or observation sessions found",
            empty_hint="Historical backfill jobs and continuous observation sessions will appear here when created.",
            on_select=self._on_session_selected,
        )
        self.sessions_table.grid(row=0, column=0, sticky="nsew", pady=(0, SPACING["m"]))

        detail_card = CardFrame(self.sessions_tab, padding=SPACING["card"])
        detail_card.grid(row=1, column=0, sticky="nsew")
        body = detail_card.body

        hdr = ttk.Frame(body, style="Surface.TFrame")
        hdr.pack(fill="x", pady=(0, SPACING["s"]))
        self.sess_detail_title = ttk.Label(
            hdr, text="Select a collection job or observation session", style="Heading.TLabel"
        )
        self.sess_detail_title.pack(side="left")

        self.btn_open_collection_center = ttk.Button(
            hdr,
            text="Open in Collection Center",
            command=self._open_selected_in_collection_center,
            state="disabled",
        )
        self.btn_open_collection_center.pack(side="right")

        self.sess_empty = EmptyState(
            body,
            "No session selected",
            "Choose a historical job or continuous observation session above to inspect eligibility, wallet evidence, and termination details.",
        )
        self.sess_empty.pack(fill="both", expand=True)

        self.sess_detail_grid = ttk.Frame(body, style="Surface.TFrame")
        self.sess_detail_grid.columnconfigure(0, weight=1)
        self.sess_detail_grid.columnconfigure(1, weight=1)
        self.sess_detail_grid.columnconfigure(2, weight=1)

        self._sess_fields: dict[str, ttk.Label] = {}
        sess_specs = [
            ("id", "Session / Job ID", 0, 0),
            ("type", "Collection Type", 0, 1),
            ("requested", "Requested Window / Duration", 0, 2),
            ("actual", "Actual Collected Range", 1, 0),
            ("retained", "Retained / Rejected / Duplicates", 1, 1),
            ("eligible", "Research Eligibility", 1, 2),
            ("integrity", "Integrity & Receipts", 2, 0),
            ("wallet", "Wallet Classification", 2, 1),
            ("termination", "Termination / Failure Detail", 2, 2),
        ]
        for key, title, r, c in sess_specs:
            cell = ttk.Frame(self.sess_detail_grid, style="Surface.TFrame")
            cell.grid(row=r, column=c, sticky="nw", padx=(0, SPACING["m"]), pady=(0, SPACING["s"]))
            ttk.Label(cell, text=title, style="CardTitle.TLabel").pack(anchor="w")
            val_lbl = ttk.Label(cell, text="—", style="Surface.TLabel", wraplength=340)
            val_lbl.pack(anchor="w")
            self._sess_fields[key] = val_lbl

    def _build_reservations_tab(self) -> None:
        self.reservations_tab.columnconfigure(0, weight=1)
        self.reservations_tab.rowconfigure(0, weight=2)
        self.reservations_tab.rowconfigure(1, weight=1)

        self.reservations_table = DataTable(
            self.reservations_tab,
            columns=[
                ("id", "Interval", 110),
                ("purpose", "Intended Purpose", 135),
                ("start_utc", "Start (UTC)", 185),
                ("end_utc", "End (UTC)", 185),
                ("protection", "Actual Protection Status", 210),
                ("notes", "Notes", 300),
            ],
            searchable=False,
            empty_title="Reservation metadata unavailable",
            empty_hint="Expected persisted reservation file in data/research_partitions/.",
        )
        self.reservations_table.grid(row=0, column=0, sticky="nsew", pady=(0, SPACING["m"]))

        info_card = CardFrame(self.reservations_tab, padding=SPACING["card"])
        info_card.grid(row=1, column=0, sticky="nsew")
        body = info_card.body
        ttk.Label(
            body, text="Reservation Governance & Protection Enforcement", style="Heading.TLabel"
        ).pack(anchor="w", pady=(0, SPACING["xs"]))
        self.res_summary_label = ttk.Label(
            body,
            text="Loading reservation metadata...",
            style="SurfaceSecondary.TLabel",
            wraplength=980,
            justify="left",
        )
        self.res_summary_label.pack(anchor="w")

    # --- Refresh & Background Execution ------------------------------------
    def refresh(self, select_snapshot_id: str | None = None) -> None:
        if select_snapshot_id is not None:
            self._pending_select_snapshot_id = select_snapshot_id
        if self._refresh_future is not None and not self._refresh_future.done():
            return
        self.status_chip.set("Refreshing...", state="info")
        self.progress.pack(fill="x", pady=(0, SPACING["s"]))
        self.progress.set("Scanning snapshots, collection sessions, and reservations...", None)
        self.btn_refresh.state(["disabled"])

        executor = getattr(self.dashboard, "executor", None)
        if executor is not None:
            self._refresh_future = executor.submit(_read_library_state, self.root)
            self._schedule_poll()
        else:
            payload = _read_library_state(self.root)
            self._apply_library_state(payload)

    def _schedule_poll(self) -> None:
        if self._poll_after_id is not None:
            return
        try:
            self._poll_after_id = self.after(60, self._poll_futures)
        except tk.TclError:
            self._poll_after_id = None

    def _poll_futures(self) -> None:
        self._poll_after_id = None
        if self._refresh_future is not None and self._refresh_future.done():
            fut = self._refresh_future
            self._refresh_future = None
            try:
                self._apply_library_state(fut.result())
            except Exception as exc:  # noqa: BLE001
                logger.debug("DataLibraryPanel refresh failed: %s", exc)
                self.status_chip.set("Refresh Failed", state="error")
                self.progress.pack_forget()
                self.btn_refresh.state(["!disabled"])

        if self._verify_future is not None and self._verify_future.done():
            vfut = self._verify_future
            self._verify_future = None
            try:
                snap_id, ok = vfut.result()
                self._integrity_cache[snap_id] = "Verified" if ok else "Failed"
                self._render_datasets_table()
                self.status_chip.set(
                    "Integrity Verified" if ok else "Integrity Failed",
                    state="success" if ok else "error",
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Integrity verification failed: %s", exc)
                self.status_chip.set("Verify Error", state="error")
            self.progress.pack_forget()
            self.btn_verify_integrity.state(["!disabled"])

        if self._refresh_future is not None or self._verify_future is not None:
            self._schedule_poll()

    def _apply_library_state(self, payload: dict[str, Any]) -> None:
        self._snapshots = list(payload.get("snapshots", []))
        self._snapshots_by_id = {s.manifest.snapshot_id: s for s in self._snapshots}
        self._partitions_by_snapshot = dict(payload.get("partitions_by_snapshot", {}))
        self._hist_jobs_by_id = {j.job_id: j for j in payload.get("hist_jobs", [])}
        self._obs_sessions_by_id = {
            str(s.get("session_id", "")): s
            for s in payload.get("obs_sessions", [])
            if s.get("session_id")
        }
        self._reservations = payload.get("reservations")
        self._reservation_err = payload.get("reservation_err")

        self._update_kpis()
        self._render_datasets_table()
        self._render_sessions_table()
        self._render_reservations_table()

        self.status_chip.set("Ready", state="success")
        self.progress.pack_forget()
        self.btn_refresh.state(["!disabled"])

    # --- KPI & Table Rendering ---------------------------------------------
    def _update_kpis(self) -> None:
        snap_count = len(self._snapshots)
        self.kpi_snapshots.set(
            value=f"{snap_count}",
            note="Distinct manifests (not summed)",
            tone="info" if snap_count > 0 else "neutral",
        )
        if self._snapshots:
            largest = max(self._snapshots, key=lambda s: s.manifest.total_candles_retained)
            self.kpi_reference.set(
                value=f"{largest.manifest.total_candles_retained:,}",
                note=largest.manifest.snapshot_id,
                tone="neutral",
            )
        else:
            self.kpi_reference.set(value="0", note="No snapshots registered", tone="neutral")

        self.kpi_sessions.set(
            value=f"{len(self._hist_jobs_by_id) + len(self._obs_sessions_by_id)}",
            note=f"{len(self._hist_jobs_by_id)} historical · {len(self._obs_sessions_by_id)} observation",
            tone="neutral",
        )
        if self._reservations is not None:
            self.kpi_reservations.set(
                value="Enforced",
                note="R1/R2 Dev · R3 Confirmatory Blocked",
                tone="success",
            )
        else:
            self.kpi_reservations.set(
                value="Unavailable",
                note=self._reservation_err or "Reservation metadata missing",
                tone="warning",
            )

    def _render_datasets_table(self) -> None:
        rows: list[dict[str, Any]] = []
        for snap in self._snapshots:
            m = snap.manifest
            tf_str = (
                f"M{m.candle_size_seconds // 60}"
                if m.candle_size_seconds % 60 == 0
                else f"{m.candle_size_seconds}s"
            )
            purpose, protection, _ = _classify_reservation(
                self._reservations,
                self._reservation_err,
                m.from_ts,
                m.to_ts,
                m.snapshot_id,
            )
            integrity = self._integrity_cache.get(m.snapshot_id, "Manifest Cached")
            rows.append({
                "snapshot_id": m.snapshot_id,
                "name": _human_dataset_name(snap),
                "asset": m.symbol,
                "tf": tf_str,
                "date_range": f"{m.from_utc[:10]} → {m.to_utc[:10]}",
                "retained": f"{m.total_candles_retained:,}",
                "_retained_sort": m.total_candles_retained,
                "provenance": _format_provenance(m.provenance_breakdown, m.total_candles_retained),
                "integrity": integrity,
                "purpose": purpose,
                "protection": protection,
                "_search_blob": f"{m.snapshot_id} {m.sha256_checksum} {purpose} {protection}",
            })

        target_id = self._pending_select_snapshot_id or self._selected_snapshot_id
        self._pending_select_snapshot_id = None
        self.datasets_table.set_rows(rows)
        if target_id and self.datasets_table.select_row("snapshot_id", target_id):
            return
        if not target_id and rows:
            self.datasets_table.select_row("snapshot_id", rows[0]["snapshot_id"])
            return
        self._selected_snapshot_id = None
        self._show_dataset_empty()

    def _render_sessions_table(self) -> None:
        rows: list[dict[str, Any]] = []
        for job in self._hist_jobs_by_id.values():
            rows.append({
                "session_key": f"hist:{job.job_id}",
                "session_id": job.job_id,
                "collection_type": "Historical Backfill",
                "requested": f"{job.requested_from_utc[:10]} → {job.requested_to_utc[:10]}",
                "actual_range": (
                    f"{job.requested_from_utc[:10]} → {(job.last_collected_utc or job.requested_to_utc)[:10]}"
                ),
                "retained": f"{job.existing_coverage_candles:,}",
                "_retained_sort": job.existing_coverage_candles,
                "eligible": f"{job.existing_coverage_candles:,} (Catalog)"
                if job.existing_coverage_candles > 0
                else "0",
                "integrity": f"{job.receipt_count} receipts",
                "missing": str(job.missing_intervals_count),
                "_missing_sort": job.missing_intervals_count,
                "termination": job.status.value,
                "_search_blob": f"{job.job_id} {job.symbol} {job.status.value}",
            })

        for sess in self._obs_sessions_by_id.values():
            sid = str(sess.get("session_id", ""))
            req_min = sess.get("requested_minutes")
            req_str = f"{req_min} min" if req_min is not None else "Until Stopped"
            start_utc = str(sess.get("started_at_utc") or "")[:16]
            end_utc = str(sess.get("ended_at_utc") or "")[:16]
            actual_str = f"{start_utc} → {end_utc}" if start_utc and end_utc else (start_utc or "—")
            valid_c = int(sess.get("valid_candles", 0) or 0)
            missing_list = sess.get("missing_boundaries") or []
            missing_cnt = len(missing_list) if isinstance(missing_list, list) else 0
            wallet_cls = str(sess.get("wallet_classification") or "UNKNOWN")
            term = str(sess.get("termination_reason") or "UNKNOWN")
            rows.append({
                "session_key": f"obs:{sid}",
                "session_id": sid,
                "collection_type": "Continuous Observation",
                "requested": req_str,
                "actual_range": actual_str,
                "retained": f"{valid_c:,}",
                "_retained_sort": valid_c,
                "eligible": "Not Established (Live)",
                "integrity": str(sess.get("integrity") or "UNKNOWN"),
                "missing": str(missing_cnt),
                "_missing_sort": missing_cnt,
                "termination": term,
                "_search_blob": f"{sid} {wallet_cls} {term}",
            })

        prev_key = self._selected_session_key
        self.sessions_table.set_rows(rows)
        if prev_key and self.sessions_table.select_row("session_key", prev_key):
            return
        if rows:
            self.sessions_table.select_row("session_key", rows[0]["session_key"])
            return
        self._selected_session_key = None
        self._show_session_empty()

    def _render_reservations_table(self) -> None:
        if self._reservations is None:
            self.reservations_table.set_rows([])
            self.res_summary_label.configure(
                text=(
                    f"Reservation metadata unavailable: {self._reservation_err or 'missing file'}.\n"
                    "Development operations fail closed when the reservation file is missing or corrupt."
                )
            )
            return

        rows: list[dict[str, Any]] = []
        for r in self._reservations.reservations:
            if r.purpose == "CONFIRMATORY":
                prot = "ENFORCED (Blocked for Development)"
            else:
                prot = "Development Allowed (Audited)"
            rows.append({
                "id": r.id,
                "purpose": r.purpose,
                "start_utc": r.start.isoformat(),
                "end_utc": r.end.isoformat(),
                "protection": prot,
                "notes": r.description,
            })
        for gap in self._reservations.uncovered_intervals:
            bars = gap.get("m1_bar_count", "?")
            rows.append({
                "id": "UNCOVERED (Nov 30)",
                "purpose": "EXCLUDED GAP",
                "start_utc": str(gap.get("start_utc", "")),
                "end_utc": str(gap.get("end_utc", "")),
                "protection": f"Explicitly Uncovered ({bars} M1 bars)",
                "notes": str(gap.get("note", "")),
            })
        self.reservations_table.set_rows(rows)
        rules = " · ".join(self._reservations.document.get("isolation_rules", []))
        self.res_summary_label.configure(
            text=(
                "Backend guards active in ResearchDatasetManager, ExperimentRunner, "
                "ExperimentMatrixRunner, Phase45Runner, and freeze_and_evaluate_candidate.\n"
                f"Confirmatory R3 candle outcomes are never opened here. {rules}"
            )
        )

    # --- Selection Handlers ------------------------------------------------
    def _show_dataset_empty(self) -> None:
        self.ds_detail_title.configure(text="Select a research snapshot to inspect")
        self.ds_detail_grid.pack_forget()
        self.ds_empty.pack(fill="both", expand=True)
        for btn in (
            self.btn_verify_integrity,
            self.btn_open_ai,
            self.btn_open_folder,
            self.btn_view_manifest,
        ):
            btn.state(["disabled"])

    def _on_dataset_selected(self, row: dict[str, Any]) -> None:
        snap_id = str(row.get("snapshot_id", ""))
        snap = self._snapshots_by_id.get(snap_id)
        if snap is None:
            self._show_dataset_empty()
            return
        self._selected_snapshot_id = snap_id
        m = snap.manifest

        self.ds_empty.pack_forget()
        self.ds_detail_grid.pack(fill="both", expand=True)
        for btn in (
            self.btn_verify_integrity,
            self.btn_open_ai,
            self.btn_open_folder,
            self.btn_view_manifest,
        ):
            btn.state(["!disabled"])

        self.ds_detail_title.configure(text=f"{_human_dataset_name(snap)}  —  {m.snapshot_id}")
        tf_str = f"{m.candle_size_seconds}s (M{m.candle_size_seconds // 60})"
        _, _, dev_detail = _classify_reservation(
            self._reservations, self._reservation_err, m.from_ts, m.to_ts, m.snapshot_id
        )
        sufficiency = (
            f"SUFFICIENT ({m.total_candles_retained:,} >= 20,000 rows)"
            if m.total_candles_retained >= 20000
            else f"INSUFFICIENT FOR STANDALONE TRAINING ({m.total_candles_retained:,} < 20,000 rows)"
        )
        integrity_status = self._integrity_cache.get(m.snapshot_id, "Manifest Cached (unverified)")

        self._ds_fields["snapshot_id"].configure(text=m.snapshot_id)
        self._ds_fields["asset_tf"].configure(text=f"{m.symbol} / {tf_str}")
        self._ds_fields["created_at"].configure(text=m.created_at_utc)
        self._ds_fields["date_range"].configure(text=f"{m.from_utc}\n→ {m.to_utc}")
        self._ds_fields["counts"].configure(
            text=f"{m.total_candles_discovered:,} discovered / {m.total_candles_retained:,} retained"
        )
        self._ds_fields["quality"].configure(
            text=f"{m.duplicate_boundaries_deduplicated:,} duplicates / {m.conflicts_quarantined_count:,} conflicts"
        )
        self._ds_fields["gaps"].configure(
            text=f"{m.unscheduled_gaps_count:,} unscheduled gaps / {m.scheduled_closures_count:,} closures"
        )
        self._ds_fields["provenance"].configure(text=str(m.provenance_breakdown))
        self._ds_fields["sources"].configure(text=f"{len(m.source_files)} contributing source(s)")
        self._ds_fields["integrity"].configure(text=integrity_status)
        self._ds_fields["sufficiency"].configure(text=sufficiency)
        self._ds_fields["protection"].configure(text=dev_detail)

        part = self._partitions_by_snapshot.get(m.snapshot_id)
        if part is not None:
            inspected = (
                "YES (PRIOR INSPECTED)" if part.is_holdout_previously_inspected else "NO (PRISTINE)"
            )
            self.ds_partition_label.configure(
                text=(
                    f"Manifest {part.manifest_id}  |  Train: {part.train_partition.candle_count:,}  |  "
                    f"Val: {part.val_partition.candle_count:,}  |  "
                    f"Cal: {part.calibration_partition.candle_count:,}  |  "
                    f"Test: {part.protected_test_partition.candle_count:,}  |  "
                    f"Purge/Embargo: {part.purging_horizon_bars}/{part.embargo_bars}  |  "
                    f"Prior Inspected: {inspected}"
                )
            )
        else:
            self.ds_partition_label.configure(text="No partition registered for this dataset.")

    def _show_session_empty(self) -> None:
        self.sess_detail_title.configure(text="Select a collection job or observation session")
        self.sess_detail_grid.pack_forget()
        self.sess_empty.pack(fill="both", expand=True)
        self.btn_open_collection_center.state(["disabled"])

    def _on_session_selected(self, row: dict[str, Any]) -> None:
        key = str(row.get("session_key", ""))
        self._selected_session_key = key
        self.sess_empty.pack_forget()
        self.sess_detail_grid.pack(fill="both", expand=True)

        if key.startswith("hist:"):
            job_id = key.removeprefix("hist:")
            job = self._hist_jobs_by_id.get(job_id)
            if job is None:
                self._show_session_empty()
                return
            self.sess_detail_title.configure(text=f"Historical Backfill Job — {job.job_id}")
            self.btn_open_collection_center.state(["!disabled"])
            self._sess_fields["id"].configure(text=job.job_id)
            self._sess_fields["type"].configure(text=f"Historical Backfill ({job.symbol})")
            self._sess_fields["requested"].configure(
                text=f"{job.requested_from_utc}\n→ {job.requested_to_utc}"
            )
            self._sess_fields["actual"].configure(
                text=f"Cursor: {job.collection_cursor_utc or job.last_collected_utc or '—'}"
            )
            self._sess_fields["retained"].configure(
                text=(
                    f"{job.existing_coverage_candles:,} existing / "
                    f"{job.candles_collected_this_session:,} session / "
                    f"{job.duplicates_detected:,} dup"
                )
            )
            self._sess_fields["eligible"].configure(
                text=f"{job.existing_coverage_candles:,} catalog-backed (snapshot required for ML)"
            )
            self._sess_fields["integrity"].configure(
                text=f"{job.receipt_count} receipt(s) · {job.verified_interval_percent:.1f}% verified"
            )
            self._sess_fields["wallet"].configure(text="Historical Catalog Backfill")
            self._sess_fields["termination"].configure(
                text=f"{job.status.value}"
                + (f" ({job.failure_reason})" if job.failure_reason else "")
            )
            return

        if key.startswith("obs:"):
            sid = key.removeprefix("obs:")
            sess = self._obs_sessions_by_id.get(sid)
            if sess is None:
                self._show_session_empty()
                return
            self.sess_detail_title.configure(text=f"Continuous Observation Session — {sid}")
            self.btn_open_collection_center.state(["disabled"])
            req_min = sess.get("requested_minutes")
            req_str = f"{req_min} minutes" if req_min is not None else "Until Stopped"
            self._sess_fields["id"].configure(text=sid)
            self._sess_fields["type"].configure(
                text=f"Continuous Observation ({sess.get('symbol', 'EURUSD')})"
            )
            self._sess_fields["requested"].configure(text=req_str)
            self._sess_fields["actual"].configure(
                text=f"{sess.get('started_at_utc', '—')}\n→ {sess.get('ended_at_utc', '—')}"
            )
            self._sess_fields["retained"].configure(
                text=(
                    f"{sess.get('valid_candles', 0)} valid / "
                    f"{sess.get('rejected_candles', 0)} rejected / "
                    f"{sess.get('duplicate_boundaries', 0)} dup"
                )
            )
            self._sess_fields["eligible"].configure(
                text=(
                    "NOT ESTABLISHED FOR STANDALONE RESEARCH — live streaming observation "
                    "is not automatically promoted even when integrity is OK."
                )
            )
            self._sess_fields["integrity"].configure(
                text=f"{sess.get('integrity', 'UNKNOWN')} ({sess.get('receipts', 0)} receipts)"
            )
            self._sess_fields["wallet"].configure(
                text=str(sess.get("wallet_classification") or "UNKNOWN")
            )
            self._sess_fields["termination"].configure(
                text=str(sess.get("termination_reason") or "UNKNOWN")
            )
            return

        self._show_session_empty()

    # --- Actions -----------------------------------------------------------
    def _verify_selected_snapshot(self) -> None:
        if self._selected_snapshot_id is None:
            return
        snap = self._snapshots_by_id.get(self._selected_snapshot_id)
        if snap is None:
            return
        if self._verify_future is not None and not self._verify_future.done():
            return

        self.status_chip.set("Verifying...", state="info")
        self.progress.pack(fill="x", pady=(0, SPACING["s"]))
        self.progress.set(f"Verifying SHA-256 integrity for {snap.manifest.snapshot_id}...", None)
        self.btn_verify_integrity.state(["disabled"])

        executor = getattr(self.dashboard, "executor", None)
        if executor is not None:
            self._verify_future = executor.submit(
                lambda s=snap: (s.manifest.snapshot_id, bool(s.verify_integrity()))
            )
            self._schedule_poll()
        else:
            ok = bool(snap.verify_integrity())
            self._integrity_cache[snap.manifest.snapshot_id] = "Verified" if ok else "Failed"
            self._render_datasets_table()
            self.status_chip.set(
                "Integrity Verified" if ok else "Integrity Failed",
                state="success" if ok else "error",
            )
            self.progress.pack_forget()
            self.btn_verify_integrity.state(["!disabled"])

    def _open_selected_in_ai_research(self) -> None:
        if self._selected_snapshot_id is None or self.dashboard is None:
            return
        nav = getattr(self.dashboard, "navigate", None)
        if callable(nav):
            nav("AI Research")
        lab = getattr(self.dashboard, "laboratory", None)
        if lab is not None:
            if hasattr(lab, "sub_notebook"):
                with contextlib.suppress(Exception):
                    lab.sub_notebook.select(0)
            if hasattr(lab, "refresh"):
                lab.refresh(select_snapshot_id=self._selected_snapshot_id)

    def _open_selected_folder(self) -> None:
        if self._selected_snapshot_id is None:
            return
        snap = self._snapshots_by_id.get(self._selected_snapshot_id)
        if snap is None:
            return
        folder = Path(snap.path)
        parent_win = getattr(self.dashboard, "window", None) or self
        if not folder.exists():
            messagebox.showwarning(
                "Storage Folder Missing",
                f"Snapshot folder does not exist:\n{folder}",
                parent=parent_win,
            )
            return
        if hasattr(os, "startfile"):
            os.startfile(str(folder))  # noqa: S606
        else:
            messagebox.showinfo(
                "Snapshot Folder",
                str(folder),
                parent=parent_win,
            )

    def _open_advanced_manifest_modal(self) -> None:
        if self._selected_snapshot_id is None:
            return
        snap = self._snapshots_by_id.get(self._selected_snapshot_id)
        if snap is None:
            return

        parent_win = getattr(self.dashboard, "window", self)
        win = tk.Toplevel(parent_win)
        win.title(f"Advanced Manifest — {snap.manifest.snapshot_id}")
        win.geometry("860x600")
        win.configure(bg=COLORS["bg"])

        frame = ttk.Frame(win, style="TFrame", padding=SPACING["m"])
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text=f"Raw Snapshot Manifest: {snap.manifest.snapshot_id}",
            style="Heading.TLabel",
        ).pack(anchor="w", pady=(0, SPACING["s"]))

        text = tk.Text(
            frame,
            wrap="word",
            font=FONT_MONO,
            bg=COLORS["elevated"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            padx=10,
            pady=10,
        )
        text.pack(fill="both", expand=True)
        manifest_file = Path(snap.manifest_path)
        if manifest_file.exists():
            raw_text = manifest_file.read_text(encoding="utf-8")
        else:
            raw_text = json.dumps(snap.manifest.to_dict(), indent=2, sort_keys=True)
        text.insert("1.0", raw_text)
        text.configure(state="disabled")

    def _open_selected_in_collection_center(self) -> None:
        if not self._selected_session_key or not self._selected_session_key.startswith("hist:"):
            return
        if self.dashboard is None:
            return
        job_id = self._selected_session_key.removeprefix("hist:")
        nav = getattr(self.dashboard, "navigate", None)
        if callable(nav):
            nav("Data Collection")
        col_nb = getattr(self.dashboard, "collection_notebook", None)
        if col_nb is not None:
            with contextlib.suppress(Exception):
                col_nb.select(0)
        cc = getattr(self.dashboard, "collection_center", None)
        if cc is not None and hasattr(cc, "select_job"):
            cc.select_job(job_id)
