"""Desktop acceptance: Collection Center operation lifecycle and narrow layout.

Every scenario drives the real panel callbacks. The only substitutions are
offline fixtures: the broker connection seam, the diagnostic probe coroutines,
the multi-asset runner, and the evidence writers. No broker connection,
credentials, collection, or network access occurs.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import tkinter as tk
from collections.abc import Callable, Iterator
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.desktop import collection_center_panel as panel_module
from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel
from iqoption_research.market_data.multi_asset_backfill import (
    AssetBackfillReport,
    MultiAssetBackfillResult,
)

pytestmark = pytest.mark.desktop

ACCOUNT_LABEL = "Offline Account (test)"
ACCOUNT_ID = "offline-account"
IN_PROGRESS_TITLE = "Operation in Progress"


class _OfflineClient:
    """Minimal read-only stand-in for the broker client used by the workers."""

    async def discover_instruments(self) -> dict[str, Any]:
        return {
            "status": "DISCOVERY_VERIFIED",
            "count": 1,
            "instruments": [],
            "diagnostics": {
                "response_name": "get-initialization-data",
                "msg_keys": [],
                "total_actives_scanned": 0,
                "rejection_reasons": {},
                "broker_error": None,
            },
        }

    def assert_read_only(self) -> None:
        return None


def _patch_dialogs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Auto-confirm operator dialogs and record everything that was shown."""
    messages: list[tuple[str, str]] = []

    def _capture(title: Any, message: Any, **_kwargs: Any) -> None:
        messages.append((str(title), str(message)))

    monkeypatch.setattr(panel_module.messagebox, "askyesno", lambda *_a, **_k: True)
    for name in ("showwarning", "showerror", "showinfo"):
        monkeypatch.setattr(panel_module.messagebox, name, _capture)
    return messages


def _patch_broker_seam(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the single live-connection seam; nothing leaves the machine."""

    async def _connect(*_args: Any, **_kwargs: Any) -> tuple[_OfflineClient, Any]:
        async def _cleanup() -> None:
            return None

        return _OfflineClient(), _cleanup

    monkeypatch.setattr(
        "iqoption_research.cli.commands.backfill_cmd._connect_live_client", _connect
    )


def _patch_evidence_sinks(monkeypatch: pytest.MonkeyPatch) -> None:
    def _save(_root: Path, _payload: dict[str, Any], *, prefix: str = "evidence", **_: Any) -> Path:
        return Path(f"offline_evidence/{prefix}.json")

    monkeypatch.setattr(
        "iqoption_research.market_data.high_res_diagnostics.save_high_res_evidence", _save
    )
    monkeypatch.setattr(
        "iqoption_research.market_data.instrument_discovery.save_discovery_evidence", _save
    )


def _pump(
    panel: CollectionCenterPanel,
    predicate: Callable[[], bool],
    timeout: float = 20.0,
) -> bool:
    """Drive the panel's real UI queue until the predicate holds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        panel._poll_ui_queue()
        if predicate():
            return True
        time.sleep(0.01)
    panel._poll_ui_queue()
    return predicate()


def _find_canvas(widget: tk.Misc) -> tk.Canvas | None:
    for child in widget.winfo_children():
        if isinstance(child, tk.Canvas):
            return child
        found = _find_canvas(child)
        if found is not None:
            return found
    return None


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    root: tk.Tk | None = None
    last_error: Exception | None = None
    for _ in range(20):
        try:
            root = tk.Tk()
            break
        except tk.TclError as exc:  # pragma: no cover - platform timing
            last_error = exc
            time.sleep(0.05)
    if root is None:  # pragma: no cover - platform timing
        raise last_error  # type: ignore[misc]
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture()
def make_panel(tmp_path: Path, tk_root: tk.Tk) -> Iterator[Callable[..., CollectionCenterPanel]]:
    created: list[tuple[CollectionCenterPanel, ttk.Notebook]] = []

    def _factory(*, pack: bool = False) -> CollectionCenterPanel:
        notebook = ttk.Notebook(tk_root)
        if pack:
            notebook.pack(fill="both", expand=True)
        panel = CollectionCenterPanel(SimpleNamespace(root=tmp_path, window=tk_root), notebook)
        panel._accounts_map[ACCOUNT_LABEL] = ACCOUNT_ID
        panel.combo_account["values"] = [ACCOUNT_LABEL]
        panel.combo_account.current(0)
        created.append((panel, notebook))
        return panel

    yield _factory

    for panel, notebook in created:
        panel.shutdown()
        with contextlib.suppress(tk.TclError):
            notebook.destroy()


def test_idle_state_label_releases_the_operation_slot(
    make_panel: Callable[..., CollectionCenterPanel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = make_panel()
    messages = _patch_dialogs(monkeypatch)

    # The defect: completion callbacks passed the UI label "idle" into the state
    # setter, which stored it as the active operation.
    panel._begin_operation("collection")
    assert panel._active_operation == "collection"
    panel._set_controls_state("idle")
    assert panel._active_operation is None

    generation = panel._begin_operation("collection")
    assert generation is not None
    # Protection against genuinely concurrent operations is preserved.
    assert panel._begin_operation("collection") is None
    assert [msg for title, msg in messages if title == IN_PROGRESS_TITLE]

    # A superseded completion cannot release the newer operation's slot.
    assert panel._finish_operation(generation - 1) is False
    assert panel._active_operation == "collection"
    assert panel._finish_operation(generation) is True
    assert panel._active_operation is None


def test_completed_depth_probes_do_not_block_multi_asset_backfill(
    make_panel: Callable[..., CollectionCenterPanel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = make_panel()
    messages = _patch_dialogs(monkeypatch)
    _patch_broker_seam(monkeypatch)
    _patch_evidence_sinks(monkeypatch)

    async def _depth_probes(_client: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"status": "PROBES_COMPLETED", "results": []}

    async def _run_backfill(_self: Any, **kwargs: Any) -> MultiAssetBackfillResult:
        return MultiAssetBackfillResult(
            start_utc=kwargs["start_utc"],
            end_utc=kwargs["end_utc"],
            timeframe_seconds=kwargs["timeframe_seconds"],
            asset_reports=(
                AssetBackfillReport(
                    symbol="EURUSD", status="COMPLETED_VERIFIED", retained_candles=42
                ),
            ),
        )

    monkeypatch.setattr(
        "iqoption_research.market_data.high_res_diagnostics.run_5s_depth_probes",
        _depth_probes,
    )
    monkeypatch.setattr(
        "iqoption_research.market_data.multi_asset_backfill.MultiAssetBackfillCoordinator.run_backfill",
        _run_backfill,
    )

    # The reported sequence: 5s Depth Probes, then the 5s Pilot preset, then Run.
    panel._apply_5s_pilot_preset()
    panel._probe_5s_depth()
    assert panel._active_operation == "collection"
    assert _pump(panel, lambda: panel._active_operation is None), "depth probes left the slot busy"

    panel._start_multi_asset_backfill()
    assert panel._active_operation == "collection", "multi-asset backfill never started"
    assert _pump(panel, lambda: panel._active_operation is None), "backfill left the slot busy"

    assert [msg for title, msg in messages if title == IN_PROGRESS_TITLE] == []
    assert str(panel.lbl_status_badge.cget("text")).startswith("BATCH COMPLETE")


def test_discovery_collection_and_verification_each_release_the_slot(
    make_panel: Callable[..., CollectionCenterPanel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = make_panel()
    messages = _patch_dialogs(monkeypatch)
    _patch_broker_seam(monkeypatch)
    _patch_evidence_sinks(monkeypatch)

    job_id, _missing, _progress = panel.coordinator.plan_collection(
        symbol="EURUSD",
        start_utc="2026-11-23T10:00:00+00:00",
        end_utc="2026-11-23T11:00:00+00:00",
        timeframe_seconds=60,
    )

    async def _execute(**kwargs: Any) -> Any:
        return panel.coordinator.get_progress(kwargs["job_id"])

    monkeypatch.setattr(panel.coordinator, "execute_collection", _execute)
    monkeypatch.setattr(
        panel.coordinator,
        "verify_job_integrity",
        lambda *_a, **_k: {
            "job_id": job_id,
            "status": "INCOMPLETE",
            "verified": False,
            "errors": ["offline fixture"],
            "completed_intervals": 0,
            "total_intervals": 1,
        },
    )

    # Instrument discovery -> Historical Backfill.
    panel._discover_market_instruments()
    assert panel._active_operation == "discovery"
    assert _pump(panel, lambda: panel._active_operation is None), "discovery left the slot busy"

    panel.current_job_id = job_id
    panel._start_collection()
    assert panel._active_operation == "collection"
    assert _pump(panel, lambda: panel._active_operation is None), "collection left the slot busy"

    # Historical Backfill -> Verify Integrity & Snapshot.
    panel._verify_and_snapshot()
    assert panel._active_operation == "verification"
    assert _pump(panel, lambda: panel._active_operation is None), "verification left the slot busy"

    assert [msg for title, msg in messages if title == IN_PROGRESS_TITLE] == []


def test_failed_and_cancelled_operations_release_the_slot(
    make_panel: Callable[..., CollectionCenterPanel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = make_panel()
    messages = _patch_dialogs(monkeypatch)
    _patch_broker_seam(monkeypatch)
    _patch_evidence_sinks(monkeypatch)
    state = {"fail": True}

    async def _depth_probes(_client: Any, **_kwargs: Any) -> dict[str, Any]:
        if state["fail"]:
            raise RuntimeError("offline probe failure")
        return {"status": "PROBES_COMPLETED", "results": []}

    async def _observe(_client: Any, **kwargs: Any) -> dict[str, Any]:
        cancel = kwargs.get("cancel_check") or (lambda: False)
        for _ in range(4000):
            if cancel():
                break
            await asyncio.sleep(0.005)
        return {
            "status": "CANCELLED",
            "total_updates": 0,
            "partial_updates_count": 0,
            "completed_updates_count": 0,
            "price_change_updates_count": 0,
            "genuine_bid_ask_updates_count": 0,
            "chunk_files": [],
        }

    monkeypatch.setattr(
        "iqoption_research.market_data.high_res_diagnostics.run_5s_depth_probes",
        _depth_probes,
    )
    monkeypatch.setattr(
        "iqoption_research.market_data.high_res_diagnostics.observe_live_candle_updates",
        _observe,
    )

    # Failed operation -> Retry.
    panel._probe_5s_depth()
    assert _pump(panel, lambda: panel._active_operation is None), "failed probe left the slot busy"
    assert [title for title, _msg in messages if title == "5s Depth Probe Error"]

    state["fail"] = False
    panel._probe_5s_depth()
    assert panel._active_operation == "collection", "retry was blocked after a failure"
    assert _pump(panel, lambda: panel._active_operation is None)

    # Live observation -> cancelled by the operator -> new operation.
    panel._observe_live_candle_updates()
    assert panel._active_operation == "collection"
    time.sleep(0.05)
    panel._stop_clicked()
    assert _pump(panel, lambda: panel._active_operation is None), "cancel left the slot busy"

    panel._probe_5s_depth()
    assert panel._active_operation == "collection", "new operation was blocked after a cancel"
    assert _pump(panel, lambda: panel._active_operation is None)

    assert [msg for title, msg in messages if title == IN_PROGRESS_TITLE] == []


def test_narrow_window_keeps_long_controls_reachable(
    make_panel: Callable[..., CollectionCenterPanel],
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = tk_root
    window.geometry("1366x768")
    window.deiconify()
    panel = make_panel(pack=True)
    panel.frame.master.select(panel.frame)
    _patch_dialogs(monkeypatch)
    window.update()
    try:
        canvas = _find_canvas(panel.frame)
        assert canvas is not None
        left = canvas.winfo_rootx()
        right = left + canvas.winfo_width()
        for name in (
            "btn_multi_asset_backfill",
            "btn_pilot_preset",
            "btn_full_r1_preset",
            "btn_5s_pilot_preset",
            "btn_discover_instruments",
            "btn_bounded_probes",
            "btn_hr_probe",
            "btn_hr_5s_depth",
            "btn_hr_live",
            "btn_hr_cross_res",
            "btn_hr_view",
            "btn_hr_export",
        ):
            control = getattr(panel, name)
            assert control.winfo_ismapped(), f"{name} is not visible"
            assert control.winfo_width() >= control.winfo_reqwidth(), f"{name} is squeezed"
            assert control.winfo_rootx() >= left, f"{name} is clipped on the left"
            assert control.winfo_rootx() + control.winfo_width() <= right + 1, (
                f"{name} is clipped on the right at 1366x768"
            )
    finally:
        window.withdraw()
