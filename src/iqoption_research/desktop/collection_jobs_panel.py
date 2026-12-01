"""Collection Jobs tab inside Data Collection: unified searchable job & session history."""

from __future__ import annotations

import contextlib
import tkinter as tk
from concurrent.futures import Future
from pathlib import Path
from tkinter import ttk
from typing import Any

from iqoption_research.desktop.data_library_panel import (
    _format_range,
    _read_job_receipt_metadata,
)
from iqoption_research.desktop.theme import SPACING
from iqoption_research.desktop.widgets import (
    CardFrame,
    DataTable,
    EmptyState,
    SectionHeader,
    StatusChip,
)
from iqoption_research.market_data.collection_engine import (
    CollectionProgress,
    HistoricalCollectionCoordinator,
)
from iqoption_research.market_data.extended_store import library as load_observation_library

RESUMABLE_HISTORICAL_STATUSES = {
    "PENDING",
    "PAUSED",
    "PARTIALLY_COLLECTED",
    "INTERRUPTED",
    "FAILED",
}


def _read_jobs_payload(root: Path) -> dict[str, Any]:
    coord = HistoricalCollectionCoordinator(root)
    hist_jobs = coord.list_jobs()
    hist_meta = {j.job_id: _read_job_receipt_metadata(coord, j) for j in hist_jobs}
    obs_sessions = load_observation_library(root)
    return {
        "hist_jobs": hist_jobs,
        "hist_meta": hist_meta,
        "obs_sessions": obs_sessions,
    }


class CollectionJobsPanel(ttk.Frame):
    """Searchable history of Historical Backfill jobs and Continuous Observation sessions."""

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

        self._hist_jobs_by_id: dict[str, CollectionProgress] = {}
        self._hist_meta_by_id: dict[str, dict[str, Any]] = {}
        self._obs_sessions_by_id: dict[str, dict[str, Any]] = {}
        self._selected_key: str | None = None
        self._future: Future[dict[str, Any]] | None = None
        self._poll_id: str | None = None

        hdr = ttk.Frame(self, style="TFrame")
        hdr.pack(fill="x", pady=(0, SPACING["s"]))
        SectionHeader(
            hdr,
            "Collection Jobs",
            "Unified history of historical backfill jobs and continuous observation sessions. Resuming is enabled only when supported.",
        ).pack(side="left", fill="x", expand=True)

        right = ttk.Frame(hdr, style="TFrame")
        right.pack(side="right", anchor="ne")
        self.status_chip = StatusChip(right, "Ready", state="neutral")
        self.status_chip.pack(side="left", padx=(0, SPACING["s"]))
        self.btn_refresh = ttk.Button(right, text="Refresh Jobs", command=self.refresh)
        self.btn_refresh.pack(side="left")

        pane = ttk.PanedWindow(self, orient="vertical")
        pane.pack(fill="both", expand=True)

        top = ttk.Frame(pane, style="TFrame")
        self.jobs_table = DataTable(
            top,
            columns=[
                ("session_id", "Job / Session ID", 230),
                ("collection_type", "Type", 150),
                ("actual_range", "Actual Collected Range", 220),
                ("retained", "Retained", 85),
                ("integrity", "Integrity", 145),
                ("gaps", "Gaps", 70),
                ("status", "Status / Termination", 160),
            ],
            searchable=True,
            search_label="Search:",
            filter_column="collection_type",
            filter_label="Type:",
            show_count=True,
            row_height=24,
            horizontal_scroll=True,
            empty_title="No collection jobs or sessions recorded",
            empty_hint="Plan a Historical Backfill job or run a Continuous Observation session to inspect it here.",
            on_select=self._on_selected,
        )
        self.jobs_table.pack(fill="both", expand=True)
        pane.add(top, weight=3)

        detail_card = CardFrame(pane, padding=SPACING["m"])
        pane.add(detail_card, weight=2)
        body = detail_card.body

        d_hdr = ttk.Frame(body, style="Surface.TFrame")
        d_hdr.pack(fill="x", pady=(0, SPACING["s"]))
        self.detail_title = ttk.Label(
            d_hdr, text="Select a job or observation session", style="Heading.TLabel"
        )
        self.detail_title.pack(side="left")

        btn_bar = ttk.Frame(d_hdr, style="Surface.TFrame")
        btn_bar.pack(side="right")
        self.btn_open_backfill = ttk.Button(
            btn_bar,
            text="Load in Historical Backfill",
            command=self._open_in_backfill,
            state="disabled",
        )
        self.btn_open_backfill.pack(side="left", padx=(0, SPACING["xs"]))
        self.btn_open_library = ttk.Button(
            btn_bar,
            text="Inspect in Data Library",
            command=self._open_in_data_library,
            state="disabled",
        )
        self.btn_open_library.pack(side="left")

        self.empty = EmptyState(
            body,
            "No job selected",
            "Choose a row above to inspect range, retained candles, receipts, and whether resume is supported.",
        )
        self.empty.pack(fill="both", expand=True)

        self.detail_label = ttk.Label(
            body,
            text="",
            style="Surface.TLabel",
            wraplength=980,
            justify="left",
        )
        self.refresh()

    def refresh(self, select_key: str | None = None) -> None:
        if select_key is not None:
            self._selected_key = select_key
        if self._future is not None and not self._future.done():
            return
        self.status_chip.set("Refreshing…", state="info")
        executor = getattr(self.dashboard, "executor", None)
        if executor is not None:
            self._future = executor.submit(_read_jobs_payload, self.root)
            self._schedule_poll()
        else:
            self._apply(_read_jobs_payload(self.root))

    def _schedule_poll(self) -> None:
        if self._poll_id is not None:
            return
        with contextlib.suppress(tk.TclError):
            self._poll_id = self.after(60, self._poll)

    def _poll(self) -> None:
        self._poll_id = None
        if self._future is not None and self._future.done():
            fut = self._future
            self._future = None
            try:
                self._apply(fut.result())
            except Exception:  # noqa: BLE001
                self.status_chip.set("Refresh Failed", state="error")
        elif self._future is not None:
            self._schedule_poll()

    def _apply(self, payload: dict[str, Any]) -> None:
        self._hist_jobs_by_id = {j.job_id: j for j in payload.get("hist_jobs", [])}
        self._hist_meta_by_id = dict(payload.get("hist_meta", {}))
        self._obs_sessions_by_id = {
            str(s.get("session_id", "")): s
            for s in payload.get("obs_sessions", [])
            if s.get("session_id")
        }

        rows: list[dict[str, Any]] = []
        for j in self._hist_jobs_by_id.values():
            meta = self._hist_meta_by_id.get(j.job_id, {})
            has_ckpt = bool(meta.get("has_checkpoint", True))
            actual_from = meta.get("actual_from_ts")
            actual_to = meta.get("actual_to_ts") or j.last_collected_utc
            actual_range = (
                _format_range(actual_from, actual_to) if actual_from is not None else "Unknown"
            )
            retained_val = int(j.candles_collected_this_session)
            if retained_val == 0 and meta.get("receipt_candles"):
                retained_val = int(meta["receipt_candles"])
            retained_str = f"{retained_val:,}" if has_ckpt else "Unknown"
            gaps_str = (
                str(j.unresolved_open_bars)
                if (
                    j.coverage_classification is not None
                    or j.status.value
                    in (
                        "COMPLETED_VERIFIED",
                        "PARTIALLY_COLLECTED",
                        "COMPLETED_WITH_UNRESOLVED_GAPS",
                    )
                )
                else "Unknown"
            )
            integrity_str = (
                f"Verified ({j.receipt_count} receipts)"
                if j.status.value == "COMPLETED_VERIFIED"
                else (
                    f"Partial ({j.receipt_count} receipts)"
                    if j.status.value == "PARTIALLY_COLLECTED"
                    else (f"Unverified ({j.receipt_count})" if j.receipt_count > 0 else "Unknown")
                )
            )
            rows.append({
                "session_key": f"hist:{j.job_id}",
                "session_id": j.job_id,
                "collection_type": "Historical Backfill",
                "actual_range": actual_range,
                "retained": retained_str,
                "_retained_sort": retained_val if has_ckpt else -1,
                "integrity": integrity_str,
                "gaps": gaps_str,
                "status": j.status.value,
                "_search_blob": f"{j.job_id} {j.symbol} {j.status.value}",
            })

        for s in self._obs_sessions_by_id.values():
            sid = str(s.get("session_id", ""))
            valid_raw = s.get("valid_candles")
            retained_str = f"{int(valid_raw):,}" if valid_raw is not None else "Unknown"
            missing_list = s.get("missing_boundaries")
            gaps_str = str(len(missing_list)) if isinstance(missing_list, list) else "Unknown"
            rows.append({
                "session_key": f"obs:{sid}",
                "session_id": sid,
                "collection_type": "Continuous Observation",
                "actual_range": _format_range(s.get("started_at_utc"), s.get("ended_at_utc")),
                "retained": retained_str,
                "_retained_sort": int(valid_raw) if valid_raw is not None else -1,
                "integrity": str(s.get("integrity") or "Unknown"),
                "gaps": gaps_str,
                "status": str(s.get("termination_reason") or "UNKNOWN"),
                "_search_blob": f"{sid} {s.get('wallet_classification', '')} {s.get('termination_reason', '')}",
            })

        prev = self._selected_key
        self.jobs_table.set_rows(rows)
        if prev and self.jobs_table.select_row("session_key", prev):
            pass
        elif rows:
            self.jobs_table.select_row("session_key", rows[0]["session_key"])
        else:
            self._selected_key = None
            self.detail_label.pack_forget()
            self.empty.pack(fill="both", expand=True)
            self.btn_open_backfill.state(["disabled"])
            self.btn_open_library.state(["disabled"])
        self.status_chip.set("Ready", state="success")

    def _on_selected(self, row: dict[str, Any]) -> None:
        key = str(row.get("session_key", ""))
        self._selected_key = key
        self.empty.pack_forget()
        self.detail_label.pack(anchor="w", fill="x")
        self.btn_open_library.state(["!disabled"])

        if key.startswith("hist:"):
            job_id = key.removeprefix("hist:")
            job = self._hist_jobs_by_id.get(job_id)
            if job is None:
                return
            resumable = job.status.value in RESUMABLE_HISTORICAL_STATUSES
            self.btn_open_backfill.state(["!disabled"])
            self.btn_open_backfill.configure(
                text="Resume / Inspect in Backfill" if resumable else "Inspect in Backfill"
            )
            self.detail_title.configure(text=f"Historical Backfill · {job.job_id}")
            self.detail_label.configure(
                text=(
                    f"Status: {job.status.value}  |  Resumable: {'YES' if resumable else 'NO'}\n"
                    f"Requested: {_format_range(job.requested_from_utc, job.requested_to_utc)}\n"
                    f"Actual Collected: {row.get('actual_range', 'Unknown')}  |  "
                    f"Retained: {row.get('retained', 'Unknown')}  |  "
                    f"Intervals: {job.completed_intervals_count}/{job.total_intervals_count}  |  "
                    f"Unresolved Open Gaps: {row.get('gaps', 'Unknown')}\n"
                    "Research Eligibility: Not established per job (requires registered ResearchDatasetSnapshot)."
                )
            )
            return

        if key.startswith("obs:"):
            sid = key.removeprefix("obs:")
            sess = self._obs_sessions_by_id.get(sid)
            if sess is None:
                return
            self.btn_open_backfill.state(["disabled"])
            self.detail_title.configure(text=f"Continuous Observation · {sid}")
            self.detail_label.configure(
                text=(
                    f"Termination: {sess.get('termination_reason', 'UNKNOWN')}  |  "
                    f"Resume Supported: NO (start a new operator-controlled session)\n"
                    f"Actual Range: {row.get('actual_range', 'Unknown')}  |  "
                    f"Valid Candles: {row.get('retained', 'Unknown')}  |  "
                    f"Integrity: {row.get('integrity', 'Unknown')}\n"
                    f"Wallet Classification: {sess.get('wallet_classification', 'UNKNOWN')}  |  "
                    "Research Eligibility: NOT ESTABLISHED (Live)"
                )
            )

    def _open_in_backfill(self) -> None:
        if (
            not self._selected_key
            or not self._selected_key.startswith("hist:")
            or self.dashboard is None
        ):
            return
        job_id = self._selected_key.removeprefix("hist:")
        col_nb = getattr(self.dashboard, "collection_notebook", None)
        if col_nb is not None:
            with contextlib.suppress(Exception):
                col_nb.select(0)
        cc = getattr(self.dashboard, "collection_center", None)
        if cc is not None and hasattr(cc, "select_job"):
            cc.select_job(job_id)

    def _open_in_data_library(self) -> None:
        if not self._selected_key or self.dashboard is None:
            return
        nav = getattr(self.dashboard, "navigate", None)
        if callable(nav):
            nav("Data Library")
        dl = getattr(self.dashboard, "data_library", None)
        if dl is not None:
            with contextlib.suppress(Exception):
                dl.section_notebook.select(1)
                dl.sessions_table.select_row("session_key", self._selected_key)
