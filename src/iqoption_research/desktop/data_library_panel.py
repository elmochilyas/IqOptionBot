"""Structured dark-theme Data Library workspace (Research Datasets, Collection Sessions, Reservations)."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tkinter as tk
from concurrent.futures import Future
from datetime import UTC, datetime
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
    CollectionCheckpoint,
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


def _format_utc(value: str | int | float | None, *, include_time: bool = True) -> str:
    """Format an ISO timestamp or epoch seconds as 'YYYY-MM-DD HH:MM UTC' (or 'Unknown')."""
    if value is None or value == "":
        return "Unknown"
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(float(value), UTC)
        else:
            text = str(value).strip()
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
            dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return dt.strftime("%Y-%m-%d %H:%M UTC" if include_time else "%Y-%m-%d")
    except Exception:  # noqa: BLE001
        return str(value)


def _format_range(start: str | int | float | None, end: str | int | float | None) -> str:
    """Format a UTC range, preserving intraday time while keeping multi-day ranges compact."""
    s_fmt = _format_utc(start, include_time=True)
    e_fmt = _format_utc(end, include_time=True)
    if s_fmt == "Unknown" and e_fmt == "Unknown":
        return "Unknown"
    return f"{s_fmt} → {e_fmt}"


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
        return "Authentic Catalog (100%)"
    if live == total:
        return "Extended Live (100%)"
    parts: list[str] = []
    if legacy:
        parts.append(f"Catalog {legacy:,}")
    if live:
        parts.append(f"Live {live:,}")
    other = total - legacy - live
    if other > 0:
        parts.append(f"Other {other:,}")
    return " · ".join(parts) if parts else "Mixed"


def _format_provenance_lines(breakdown: dict[str, int]) -> str:
    """Render provenance breakdown as readable label-value lines instead of raw dict repr."""
    if not breakdown:
        return "Unknown"
    label_map = {
        "LEGACY_AUTHENTIC_COLLECTION": "Authentic catalog",
        "EXTENDED_LIVE_COLLECTION": "Extended live",
    }
    lines: list[str] = []
    for key, count in breakdown.items():
        label = label_map.get(key, key.replace("_", " ").title())
        lines.append(f"{label}: {int(count):,} candles")
    return "\n".join(lines)


def _classify_reservation(
    reservations: ReservationManifest | None,
    reservation_err: str | None,
    from_ts: int,
    to_ts: int,
    snapshot_id: str,
) -> tuple[str, str, str, list[str]]:
    """Return (purpose_label, protection_label, dev_eligibility_detail, overlap_ids)."""
    if reservations is None:
        reason = reservation_err or "Reservation metadata unavailable"
        return (
            "Unknown",
            "Unknown (No Reservation)",
            f"UNKNOWN ({reason})",
            [],
        )
    try:
        info = reservations.assert_development_allowed(
            from_ts, to_ts, purpose="DEVELOPMENT", snapshot_id=snapshot_id
        )
        overlaps = [str(item.get("id", "")) for item in info.get("overlaps", []) if item.get("id")]
        overlap_str = "/".join(overlaps) or "Development"
        return (
            f"{overlap_str} Dev",
            "Dev Allowed (Guarded)",
            f"ELIGIBLE ({overlap_str} Development)",
            overlaps,
        )
    except ReservationError as exc:
        return (
            "Confirmatory (R3)",
            "Blocked in Dev Guards (R3)",
            f"BLOCKED FOR DEVELOPMENT ({exc})",
            ["R3"],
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


def _read_job_receipt_metadata(
    coord: HistoricalCollectionCoordinator, job: CollectionProgress
) -> dict[str, Any]:
    """Read authoritative receipt timestamps and checkpoint presence for a historical job."""
    ckpt_file = coord.checkpoints_dir / f"{job.job_id}.json"
    if not ckpt_file.is_file():
        return {
            "has_checkpoint": False,
            "actual_from_ts": None,
            "actual_to_ts": None,
            "receipt_candles": None,
        }
    try:
        ckpt = CollectionCheckpoint.load(ckpt_file)
    except Exception:  # noqa: BLE001
        return {
            "has_checkpoint": False,
            "actual_from_ts": None,
            "actual_to_ts": None,
            "receipt_candles": None,
        }

    r_starts: list[int] = []
    r_ends: list[int] = []
    r_candles = 0
    r_found = 0
    for rid in ckpt.receipt_ids:
        rf = coord.receipts_dir / f"{rid}.json"
        if not rf.is_file():
            continue
        try:
            rd = json.loads(rf.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping unreadable receipt %s: %s", rf, exc)
            continue
        r_found += 1
        if rd.get("from_ts") is not None:
            r_starts.append(int(rd["from_ts"]))
        if rd.get("to_ts") is not None:
            r_ends.append(int(rd["to_ts"]))
        if rd.get("candle_count") is not None:
            r_candles += int(rd["candle_count"])

    return {
        "has_checkpoint": True,
        "actual_from_ts": min(r_starts) if r_starts else None,
        "actual_to_ts": max(r_ends) if r_ends else None,
        "receipt_candles": r_candles if r_found > 0 else None,
        "receipts_on_disk": r_found,
    }


def _read_library_state(root: Path) -> dict[str, Any]:
    """Load snapshots, collection jobs, observation sessions, and reservations off-thread."""
    snapshots = ResearchDatasetManager(root).list_snapshots()
    coord = HistoricalCollectionCoordinator(root)
    hist_jobs = coord.list_jobs()
    hist_meta = {j.job_id: _read_job_receipt_metadata(coord, j) for j in hist_jobs}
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
        "hist_meta": hist_meta,
        "obs_sessions": obs_sessions,
        "reservations": reservations,
        "reservation_err": reservation_err,
        "partitions_by_snapshot": partitions_by_snapshot,
    }


class _ScrollableBody(ttk.Frame):
    """Scrollable surface container so detail panels never clip at smaller heights."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, style="Surface.TFrame")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(self, bg=COLORS["surface"], highlightthickness=0, bd=0)
        self._scroll_y = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=self._scroll_y.set)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        self._scroll_y.grid(row=0, column=1, sticky="ns")

        self.inner = ttk.Frame(self._canvas, style="Surface.TFrame")
        self._win_id = self._canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)

    def _on_inner_configure(self, _event: object = None) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event[tk.Canvas]) -> None:
        self._canvas.itemconfigure(self._win_id, width=event.width)


class DataLibraryPanel(ttk.Frame):
    """Structured Data Library workspace with Datasets, Sessions, and Reservations."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        dashboard: Any = None,
        root: Path | None = None,
    ) -> None:
        super().__init__(parent, style="TFrame", padding=SPACING["m"])
        self.dashboard = dashboard
        self.root = Path(root if root is not None else dashboard.root)

        self._snapshots: list[ResearchDatasetSnapshot] = []
        self._snapshots_by_id: dict[str, ResearchDatasetSnapshot] = {}
        self._integrity_cache: dict[str, str] = {}
        self._partitions_by_snapshot: dict[str, PartitionManifest | None] = {}
        self._hist_jobs_by_id: dict[str, CollectionProgress] = {}
        self._hist_meta_by_id: dict[str, dict[str, Any]] = {}
        self._obs_sessions_by_id: dict[str, dict[str, Any]] = {}
        self._reservations: ReservationManifest | None = None
        self._reservation_err: str | None = None
        self._reservation_rows_by_id: dict[str, dict[str, Any]] = {}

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
        hdr_row.pack(fill="x", pady=(0, SPACING["s"]))

        SectionHeader(
            hdr_row,
            "Data Library",
            "Registered snapshots, collection sessions, and data reservations — offline metadata only.",
        ).pack(side="left", fill="x", expand=True)

        actions = ttk.Frame(hdr_row, style="TFrame")
        actions.pack(side="right", anchor="ne")
        self.status_chip = StatusChip(actions, "Ready", state="neutral")
        self.status_chip.pack(side="left", padx=(0, SPACING["s"]))
        self.btn_refresh = ttk.Button(actions, text="Refresh Library", command=self.refresh)
        self.btn_refresh.pack(side="left")

        self.progress = ProgressPanel(self)
        self.progress.pack(fill="x", pady=(0, SPACING["xs"]))
        self.progress.pack_forget()

    def _build_kpis(self) -> None:
        kpi_row = ttk.Frame(self, style="TFrame")
        kpi_row.pack(fill="x", pady=(0, SPACING["s"]))
        for col_idx in range(4):
            kpi_row.columnconfigure(col_idx, weight=1, uniform="dl_kpi")

        self.kpi_snapshots = KPICard(
            kpi_row, "Registered Snapshots", icon="⛁", tone="info", compact=True
        )
        self.kpi_snapshots.grid(row=0, column=0, sticky="nsew", padx=(0, SPACING["s"]))

        self.kpi_reference = KPICard(
            kpi_row, "Development Reference", icon="◈", tone="neutral", compact=True
        )
        self.kpi_reference.grid(row=0, column=1, sticky="nsew", padx=SPACING["xs"])

        self.kpi_r2 = KPICard(
            kpi_row, "Fresh R2 Registered", icon="✦", tone="neutral", compact=True
        )
        self.kpi_r2.grid(row=0, column=2, sticky="nsew", padx=SPACING["xs"])

        self.kpi_sessions = KPICard(
            kpi_row, "Collection Records", icon="◫", tone="neutral", compact=True
        )
        self.kpi_sessions.grid(row=0, column=3, sticky="nsew", padx=(SPACING["s"], 0))

    def _build_sections(self) -> None:
        self.section_notebook = ttk.Notebook(self)
        self.section_notebook.pack(fill="both", expand=True)

        self.datasets_tab = ttk.Frame(self.section_notebook, style="TFrame", padding=SPACING["s"])
        self.sessions_tab = ttk.Frame(self.section_notebook, style="TFrame", padding=SPACING["s"])
        self.reservations_tab = ttk.Frame(
            self.section_notebook, style="TFrame", padding=SPACING["s"]
        )

        self.section_notebook.add(self.datasets_tab, text="Research Datasets")
        self.section_notebook.add(self.sessions_tab, text="Collection Sessions")
        self.section_notebook.add(self.reservations_tab, text="Data Reservations")

        self._build_datasets_tab()
        self._build_sessions_tab()
        self._build_reservations_tab()

    def _build_datasets_tab(self) -> None:
        pane = ttk.PanedWindow(self.datasets_tab, orient="vertical")
        pane.pack(fill="both", expand=True)

        top_wrap = ttk.Frame(pane, style="TFrame")
        self.datasets_table = DataTable(
            top_wrap,
            columns=[
                ("name", "Dataset", 220),
                ("asset", "Asset", 68),
                ("tf", "TF", 48),
                ("date_range", "Date Range (UTC)", 245),
                ("retained", "Candles", 85),
                ("provenance", "Provenance", 155),
                ("integrity", "Integrity", 115),
                ("purpose", "Purpose", 115),
                ("protection", "Protection", 160),
            ],
            searchable=True,
            search_label="Search:",
            filter_column="purpose",
            filter_label="Purpose:",
            show_count=True,
            row_height=24,
            horizontal_scroll=True,
            empty_title="No registered research snapshots found",
            empty_hint="Register a snapshot from Historical Backfill or Model Laboratory, then click Refresh Library.",
            on_select=self._on_dataset_selected,
        )
        self.datasets_table.pack(fill="both", expand=True)
        pane.add(top_wrap, weight=3)

        detail_card = CardFrame(pane, padding=SPACING["m"])
        pane.add(detail_card, weight=2)
        body = detail_card.body

        hdr = ttk.Frame(body, style="Surface.TFrame")
        hdr.pack(fill="x", pady=(0, SPACING["s"]))
        self.ds_detail_title = ttk.Label(
            hdr, text="Select a research snapshot", style="Heading.TLabel"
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
            text="Advanced Details",
            command=self._open_advanced_manifest_modal,
            state="disabled",
        )
        self.btn_view_manifest.pack(side="left", padx=(0, SPACING["xs"]))
        self.btn_align_multi_asset = ttk.Button(
            btn_bar,
            text="Align Multi-Asset",
            command=self._align_selected_multi_asset,
            state="normal",
        )
        self.btn_align_multi_asset.pack(side="left")

        self.ds_empty = EmptyState(
            body,
            "No dataset selected",
            "Choose a snapshot row above to inspect provenance, reservation protection, and matching partition status.",
        )
        self.ds_empty.pack(fill="both", expand=True)

        self.ds_scroll = _ScrollableBody(body)
        self.ds_detail_grid = self.ds_scroll.inner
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
            if key == "snapshot_id":
                id_row = ttk.Frame(cell, style="Surface.TFrame")
                id_row.pack(anchor="w", fill="x")
                val_lbl = ttk.Label(id_row, text="—", style="Surface.TLabel", wraplength=280)
                val_lbl.pack(side="left", anchor="w")
                self.btn_copy_snapshot_id = ttk.Button(
                    id_row, text="Copy", width=6, command=self._copy_selected_snapshot_id
                )
                self.btn_copy_snapshot_id.pack(side="left", padx=(SPACING["xs"], 0))
            else:
                val_lbl = ttk.Label(cell, text="—", style="Surface.TLabel", wraplength=330)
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
            wraplength=960,
        )
        self.ds_partition_label.pack(anchor="w", pady=(2, 0))

    def _build_sessions_tab(self) -> None:
        pane = ttk.PanedWindow(self.sessions_tab, orient="vertical")
        pane.pack(fill="both", expand=True)

        top_wrap = ttk.Frame(pane, style="TFrame")
        self.sessions_table = DataTable(
            top_wrap,
            columns=[
                ("session_id", "Session / Job ID", 225),
                ("collection_type", "Type", 150),
                ("requested", "Requested", 225),
                ("actual_range", "Actual Collected Range", 225),
                ("retained", "Retained", 85),
                ("eligible", "Research Eligible", 185),
                ("integrity", "Integrity", 150),
                ("missing", "Gaps", 70),
                ("termination", "Termination / Status", 165),
            ],
            searchable=True,
            search_label="Search:",
            filter_column="collection_type",
            filter_label="Type:",
            show_count=True,
            row_height=24,
            horizontal_scroll=True,
            empty_title="No collection jobs or observation sessions found",
            empty_hint="Historical backfill jobs and continuous observation sessions will appear here when created.",
            on_select=self._on_session_selected,
        )
        self.sessions_table.pack(fill="both", expand=True)
        pane.add(top_wrap, weight=3)

        detail_card = CardFrame(pane, padding=SPACING["m"])
        pane.add(detail_card, weight=2)
        body = detail_card.body

        hdr = ttk.Frame(body, style="Surface.TFrame")
        hdr.pack(fill="x", pady=(0, SPACING["s"]))
        self.sess_detail_title = ttk.Label(
            hdr, text="Select a collection session", style="Heading.TLabel"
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

        self.sess_scroll = _ScrollableBody(body)
        self.sess_detail_grid = self.sess_scroll.inner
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
            ("termination", "Termination / Progress Detail", 2, 2),
        ]
        for key, title, r, c in sess_specs:
            cell = ttk.Frame(self.sess_detail_grid, style="Surface.TFrame")
            cell.grid(row=r, column=c, sticky="nw", padx=(0, SPACING["m"]), pady=(0, SPACING["s"]))
            ttk.Label(cell, text=title, style="CardTitle.TLabel").pack(anchor="w")
            val_lbl = ttk.Label(cell, text="—", style="Surface.TLabel", wraplength=330)
            val_lbl.pack(anchor="w")
            self._sess_fields[key] = val_lbl

    def _build_reservations_tab(self) -> None:
        pane = ttk.PanedWindow(self.reservations_tab, orient="vertical")
        pane.pack(fill="both", expand=True)

        top_wrap = ttk.Frame(pane, style="TFrame")
        self.reservations_table = DataTable(
            top_wrap,
            columns=[
                ("id", "Interval", 140),
                ("purpose", "Intended Purpose", 130),
                ("start_utc", "Start (UTC)", 165),
                ("end_utc", "End (UTC)", 165),
                ("protection", "Guard Status", 215),
                ("notes", "Notes", 320),
            ],
            searchable=False,
            show_count=False,
            row_height=24,
            height=5,
            horizontal_scroll=True,
            empty_title="Reservation metadata unavailable",
            empty_hint="Expected persisted reservation file in data/research_partitions/.",
            on_select=self._on_reservation_selected,
        )
        self.reservations_table.pack(fill="both", expand=True)
        pane.add(top_wrap, weight=1)

        info_card = CardFrame(pane, padding=SPACING["m"])
        pane.add(info_card, weight=2)
        scroll = _ScrollableBody(info_card.body)
        scroll.pack(fill="both", expand=True)
        body = scroll.inner

        ttk.Label(body, text="Selected Interval Details", style="Heading.TLabel").pack(
            anchor="w", pady=(0, SPACING["xs"])
        )
        self.res_selected_label = ttk.Label(
            body,
            text="Select a reservation or uncovered interval above to read full notes.",
            style="Surface.TLabel",
            wraplength=960,
            justify="left",
        )
        self.res_selected_label.pack(anchor="w", pady=(0, SPACING["m"]))

        ttk.Label(
            body, text="Reservation Guard Scope (Backend Paths)", style="Heading.TLabel"
        ).pack(anchor="w", pady=(0, SPACING["xs"]))
        self.res_summary_label = ttk.Label(
            body,
            text="Loading reservation metadata...",
            style="SurfaceSecondary.TLabel",
            wraplength=960,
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
        self.progress.pack(fill="x", pady=(0, SPACING["xs"]))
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
        self._hist_meta_by_id = dict(payload.get("hist_meta", {}))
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

        # Designated development reference (never equate largest snapshot with recommended)
        dev_ref = next(
            (s for s in self._snapshots if "dev_filtered" in s.manifest.snapshot_id),
            None,
        )
        if dev_ref is not None:
            self.kpi_reference.set(
                value=f"{dev_ref.manifest.total_candles_retained:,}",
                note=dev_ref.manifest.snapshot_id,
                tone="info",
            )
        else:
            self.kpi_reference.set(
                value="Not Designated",
                note="No filtered dev reference found",
                tone="neutral",
            )

        # Fresh R2 registered snapshots (never double-count overlapping snapshots)
        r2_only: list[ResearchDatasetSnapshot] = []
        for s in self._snapshots:
            m = s.manifest
            _, _, _, overlaps = _classify_reservation(
                self._reservations, self._reservation_err, m.from_ts, m.to_ts, m.snapshot_id
            )
            if overlaps == ["R2"]:
                r2_only.append(s)
        if len(r2_only) == 1:
            self.kpi_r2.set(
                value=f"{r2_only[0].manifest.total_candles_retained:,}",
                note="1 R2 snapshot (insufficient < 20k)"
                if r2_only[0].manifest.total_candles_retained < 20000
                else "1 R2 snapshot",
                tone="warning" if r2_only[0].manifest.total_candles_retained < 20000 else "success",
            )
        elif len(r2_only) > 1:
            self.kpi_r2.set(
                value=f"{len(r2_only)} snapshots",
                note="Overlapping R2 snapshots not summed",
                tone="info",
            )
        else:
            self.kpi_r2.set(value="0", note="No R2-only snapshot registered", tone="neutral")

        self.kpi_sessions.set(
            value=f"{len(self._hist_jobs_by_id) + len(self._obs_sessions_by_id)}",
            note=f"{len(self._hist_jobs_by_id)} historical · {len(self._obs_sessions_by_id)} observation",
            tone="neutral",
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
            purpose, protection, _, _ = _classify_reservation(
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
                "date_range": _format_range(m.from_utc, m.to_utc),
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
            meta = self._hist_meta_by_id.get(job.job_id, {})
            has_ckpt = bool(meta.get("has_checkpoint", True))
            actual_from = meta.get("actual_from_ts")
            actual_to = meta.get("actual_to_ts") or job.last_collected_utc

            if actual_from is not None:
                actual_range = _format_range(actual_from, actual_to)
            elif job.last_collected_utc:
                actual_range = f"Unknown start → {_format_utc(job.last_collected_utc)}"
            else:
                actual_range = "Unknown"

            if not has_ckpt:
                retained_str = "Unknown"
                retained_sort = -1
            else:
                retained_val = int(job.candles_collected_this_session)
                if retained_val == 0 and meta.get("receipt_candles"):
                    retained_val = int(meta["receipt_candles"])
                retained_str = f"{retained_val:,}"
                retained_sort = retained_val

            # Unresolved open-market gaps (never use missing_intervals_count, which is planned intervals)
            if job.coverage_classification is not None or job.status.value in (
                "COMPLETED_VERIFIED",
                "PARTIALLY_COLLECTED",
                "COMPLETED_WITH_UNRESOLVED_GAPS",
            ):
                gaps_str = str(job.unresolved_open_bars)
                gaps_sort = int(job.unresolved_open_bars)
            else:
                gaps_str = "Unknown"
                gaps_sort = -1

            if job.status.value == "COMPLETED_VERIFIED":
                integrity_str = f"Verified ({job.receipt_count} receipts)"
            elif job.status.value == "PARTIALLY_COLLECTED":
                integrity_str = f"Partial ({job.receipt_count} receipts)"
            elif job.receipt_count > 0:
                integrity_str = f"Unverified ({job.receipt_count} receipts)"
            else:
                integrity_str = "Unknown"

            rows.append({
                "session_key": f"hist:{job.job_id}",
                "session_id": job.job_id,
                "collection_type": "Historical Backfill",
                "requested": _format_range(job.requested_from_utc, job.requested_to_utc),
                "actual_range": actual_range,
                "retained": retained_str,
                "_retained_sort": retained_sort,
                "eligible": "Not Established (Snapshot Req.)",
                "integrity": integrity_str,
                "missing": gaps_str,
                "_missing_sort": gaps_sort,
                "termination": job.status.value,
                "_search_blob": f"{job.job_id} {job.symbol} {job.status.value}",
            })

        for sess in self._obs_sessions_by_id.values():
            sid = str(sess.get("session_id", ""))
            req_min = sess.get("requested_minutes")
            req_str = f"{req_min} min" if req_min is not None else "Until Stopped"
            actual_str = _format_range(sess.get("started_at_utc"), sess.get("ended_at_utc"))
            valid_raw = sess.get("valid_candles")
            if valid_raw is None:
                retained_str = "Unknown"
                retained_sort = -1
            else:
                valid_c = int(valid_raw)
                retained_str = f"{valid_c:,}"
                retained_sort = valid_c

            missing_list = sess.get("missing_boundaries")
            if isinstance(missing_list, list):
                missing_str = str(len(missing_list))
                missing_sort = len(missing_list)
            else:
                missing_str = "Unknown"
                missing_sort = -1

            wallet_cls = str(sess.get("wallet_classification") or "UNKNOWN")
            term = str(sess.get("termination_reason") or "UNKNOWN")
            rows.append({
                "session_key": f"obs:{sid}",
                "session_id": sid,
                "collection_type": "Continuous Observation",
                "requested": req_str,
                "actual_range": actual_str,
                "retained": retained_str,
                "_retained_sort": retained_sort,
                "eligible": "Not Established (Live)",
                "integrity": str(sess.get("integrity") or "Unknown"),
                "missing": missing_str,
                "_missing_sort": missing_sort,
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
        self._reservation_rows_by_id.clear()
        if self._reservations is None:
            self.reservations_table.set_rows([])
            self.res_selected_label.configure(text="No reservation interval selected.")
            self.res_summary_label.configure(
                text=(
                    f"Reservation metadata unavailable: {self._reservation_err or 'missing file'}.\n"
                    "Development operations fail closed in guarded services when the reservation file is missing or corrupt."
                )
            )
            return

        rows: list[dict[str, Any]] = []
        for r in self._reservations.reservations:
            if r.purpose == "CONFIRMATORY":
                prot = "Blocked in Dev Guards"
            else:
                prot = "Allowed in Dev Guards"
            row = {
                "id": r.id,
                "purpose": r.purpose,
                "start_utc": _format_utc(r.start.isoformat()),
                "end_utc": _format_utc(r.end.isoformat()),
                "protection": prot,
                "notes": r.description,
                "_raw_start": r.start.isoformat(),
                "_raw_end": r.end.isoformat(),
            }
            rows.append(row)
            self._reservation_rows_by_id[r.id] = row

        for gap in self._reservations.uncovered_intervals:
            bars = gap.get("m1_bar_count", "Unknown")
            row = {
                "id": "UNCOVERED (Nov 30)",
                "purpose": "EXCLUDED GAP",
                "start_utc": _format_utc(gap.get("start_utc")),
                "end_utc": _format_utc(gap.get("end_utc")),
                "protection": f"Uncovered ({bars} M1 bars)",
                "notes": str(gap.get("note", "")),
                "_raw_start": str(gap.get("start_utc", "")),
                "_raw_end": str(gap.get("end_utc", "")),
            }
            rows.append(row)
            self._reservation_rows_by_id["UNCOVERED (Nov 30)"] = row

        self.reservations_table.set_rows(rows)
        if rows:
            self.reservations_table.select_row("id", rows[0]["id"])
        rules = " · ".join(self._reservations.document.get("isolation_rules", []))
        self.res_summary_label.configure(
            text=(
                "Service-boundary guards are implemented in ResearchDatasetManager.prepare_dataset, "
                "ExperimentRunner, ExperimentMatrixRunner, Phase45Runner, and freeze_and_evaluate_candidate. "
                "Confirmatory R3 candle outcomes are never opened here.\n"
                f"Documented rules: {rules}"
            )
        )

    # --- Selection Handlers ------------------------------------------------
    def _show_dataset_empty(self) -> None:
        self.ds_detail_title.configure(text="Select a research snapshot")
        self.ds_scroll.pack_forget()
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
        self.ds_scroll.pack(fill="both", expand=True)
        for btn in (
            self.btn_verify_integrity,
            self.btn_open_ai,
            self.btn_open_folder,
            self.btn_view_manifest,
        ):
            btn.state(["!disabled"])

        self.ds_detail_title.configure(text=_human_dataset_name(snap))
        tf_str = f"{m.candle_size_seconds}s (M{m.candle_size_seconds // 60})"
        _, _, dev_detail, _ = _classify_reservation(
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
        self._ds_fields["created_at"].configure(text=_format_utc(m.created_at_utc))
        self._ds_fields["date_range"].configure(text=_format_range(m.from_utc, m.to_utc))
        self._ds_fields["counts"].configure(
            text=f"{m.total_candles_discovered:,} discovered / {m.total_candles_retained:,} retained"
        )
        self._ds_fields["quality"].configure(
            text=f"{m.duplicate_boundaries_deduplicated:,} duplicates / {m.conflicts_quarantined_count:,} conflicts"
        )
        self._ds_fields["gaps"].configure(
            text=f"{m.unscheduled_gaps_count:,} unscheduled gaps / {m.scheduled_closures_count:,} closures"
        )
        self._ds_fields["provenance"].configure(
            text=_format_provenance_lines(m.provenance_breakdown)
        )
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
        self.sess_detail_title.configure(text="Select a collection session")
        self.sess_scroll.pack_forget()
        self.sess_empty.pack(fill="both", expand=True)
        self.btn_open_collection_center.state(["disabled"])

    def _on_session_selected(self, row: dict[str, Any]) -> None:
        key = str(row.get("session_key", ""))
        self._selected_session_key = key
        self.sess_empty.pack_forget()
        self.sess_scroll.pack(fill="both", expand=True)

        if key.startswith("hist:"):
            job_id = key.removeprefix("hist:")
            job = self._hist_jobs_by_id.get(job_id)
            if job is None:
                self._show_session_empty()
                return
            meta = self._hist_meta_by_id.get(job_id, {})
            self.sess_detail_title.configure(text=f"Historical Backfill · {job.symbol}")
            self.btn_open_collection_center.state(["!disabled"])
            self._sess_fields["id"].configure(text=job.job_id)
            self._sess_fields["type"].configure(text=f"Historical Backfill ({job.symbol})")
            self._sess_fields["requested"].configure(
                text=_format_range(job.requested_from_utc, job.requested_to_utc)
            )
            self._sess_fields["actual"].configure(text=str(row.get("actual_range", "Unknown")))
            self._sess_fields["retained"].configure(
                text=(
                    f"{row.get('retained', 'Unknown')} retained / "
                    f"{job.duplicates_detected:,} dup / "
                    f"{job.conflicts_quarantined:,} conflicts"
                )
            )
            self._sess_fields["eligible"].configure(
                text=(
                    "Not established per job — research eligibility is established only after "
                    "registering an immutable ResearchDatasetSnapshot."
                )
            )
            self._sess_fields["integrity"].configure(
                text=(
                    f"{row.get('integrity', 'Unknown')} · "
                    f"{job.completed_intervals_count}/{job.total_intervals_count} intervals completed · "
                    f"Unresolved open gaps: {row.get('missing', 'Unknown')}"
                )
            )
            self._sess_fields["wallet"].configure(text="Historical Catalog Backfill")
            self._sess_fields["termination"].configure(
                text=f"{job.status.value}"
                + (f" ({job.failure_reason})" if job.failure_reason else "")
                + (
                    f" · {meta.get('receipts_on_disk', job.receipt_count)} receipts on disk"
                    if meta.get("has_checkpoint")
                    else ""
                )
            )
            return

        if key.startswith("obs:"):
            sid = key.removeprefix("obs:")
            sess = self._obs_sessions_by_id.get(sid)
            if sess is None:
                self._show_session_empty()
                return
            self.sess_detail_title.configure(
                text=f"Continuous Observation · {sess.get('symbol', 'EURUSD')}"
            )
            self.btn_open_collection_center.state(["disabled"])
            req_min = sess.get("requested_minutes")
            req_str = f"{req_min} minutes" if req_min is not None else "Until Stopped"
            self._sess_fields["id"].configure(text=sid)
            self._sess_fields["type"].configure(
                text=f"Continuous Observation ({sess.get('symbol', 'EURUSD')})"
            )
            self._sess_fields["requested"].configure(text=req_str)
            self._sess_fields["actual"].configure(
                text=_format_range(sess.get("started_at_utc"), sess.get("ended_at_utc"))
            )
            self._sess_fields["retained"].configure(
                text=(
                    f"{row.get('retained', 'Unknown')} valid / "
                    f"{sess.get('rejected_candles', 'Unknown')} rejected / "
                    f"{sess.get('duplicate_boundaries', 'Unknown')} dup"
                )
            )
            self._sess_fields["eligible"].configure(
                text=(
                    "NOT ESTABLISHED FOR STANDALONE RESEARCH — live streaming observation "
                    "is not automatically promoted even when integrity is OK."
                )
            )
            self._sess_fields["integrity"].configure(
                text=f"{sess.get('integrity', 'Unknown')} ({sess.get('receipts', 'Unknown')} receipts)"
            )
            self._sess_fields["wallet"].configure(
                text=str(sess.get("wallet_classification") or "UNKNOWN")
            )
            self._sess_fields["termination"].configure(
                text=str(sess.get("termination_reason") or "UNKNOWN")
            )
            return

        self._show_session_empty()

    def _on_reservation_selected(self, row: dict[str, Any]) -> None:
        rid = str(row.get("id", ""))
        full = self._reservation_rows_by_id.get(rid, row)
        self.res_selected_label.configure(
            text=(
                f"{full.get('id', '')} ({full.get('purpose', '')}) — "
                f"{full.get('start_utc', '')} → {full.get('end_utc', '')}\n"
                f"Guard Status: {full.get('protection', '')}\n"
                f"Notes: {full.get('notes', '')}"
            )
        )

    # --- Actions -----------------------------------------------------------
    def _copy_selected_snapshot_id(self) -> None:
        if not self._selected_snapshot_id:
            return
        with contextlib.suppress(tk.TclError):
            self.clipboard_clear()
            self.clipboard_append(self._selected_snapshot_id)
            self.status_chip.set("Snapshot ID Copied", state="info")

    def _verify_selected_snapshot(self) -> None:
        if self._selected_snapshot_id is None:
            return
        snap = self._snapshots_by_id.get(self._selected_snapshot_id)
        if snap is None:
            return
        if self._verify_future is not None and not self._verify_future.done():
            return

        self.status_chip.set("Verifying...", state="info")
        self.progress.pack(fill="x", pady=(0, SPACING["xs"]))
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

        parent_win = getattr(self.dashboard, "window", None) or self
        win = tk.Toplevel(parent_win)
        win.title(f"Advanced Details — {snap.manifest.snapshot_id}")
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

    def _align_selected_multi_asset(self) -> None:
        """Align the selected target snapshot with compatible non-OTC auxiliary snapshots."""
        from iqoption_research.research.multi_asset_dataset import (
            build_synchronized_multi_asset_dataset,
        )

        selected_id = self._selected_snapshot_id
        if not selected_id:
            messagebox.showinfo(
                "Select Target Snapshot",
                "Select a primary EURUSD research snapshot first, then click Align Multi-Asset.",
            )
            return
        target_snap = next(
            (s for s in self._snapshots if s.manifest.snapshot_id == selected_id), None
        )
        if target_snap is None:
            return
        tf_sec = int(target_snap.manifest.candle_size_seconds)
        target_sym = target_snap.manifest.symbol.upper()
        # Pick the most recent compatible non-OTC snapshot per auxiliary symbol
        aux_by_sym: dict[str, str] = {}
        for snap in self._snapshots:
            sym = snap.manifest.symbol.upper()
            if sym == target_sym or "OTC" in sym:
                continue
            if int(snap.manifest.candle_size_seconds) != tf_sec:
                continue
            if sym not in aux_by_sym:
                aux_by_sym[sym] = snap.manifest.snapshot_id
        if not aux_by_sym:
            messagebox.showwarning(
                "No Auxiliary Snapshots",
                f"No verified regular-market auxiliary snapshots with timeframe {tf_sec}s were found.",
            )
            return
        try:
            bundle = build_synchronized_multi_asset_dataset(
                self.workspace_root,
                target_snap.manifest.snapshot_id,
                list(aux_by_sym.values()),
                purpose="DEVELOPMENT",
                save=True,
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Multi-Asset Alignment Error", str(exc))
            return
        cov_lines = "\n".join(
            f"- {c.symbol}: {c.aligned_matched_candles}/{bundle.manifest.target_candle_count} "
            f"({c.coverage_ratio * 100:.1f}%)"
            for c in bundle.manifest.asset_coverages
        )
        messagebox.showinfo(
            "Multi-Asset Dataset Aligned",
            f"ID: {bundle.manifest.aligned_dataset_id}\n"
            f"Common eligible bars: {bundle.manifest.common_eligible_count}\n"
            f"Missing boundaries: {bundle.manifest.missing_boundary_count}\n\n{cov_lines}",
        )
