"""Startup failure isolation tests for Research Workstation V2."""

from __future__ import annotations

import contextlib
import time
import tkinter as tk
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from iqoption_research.desktop import app
from iqoption_research.desktop_observation import windows_adapter
from iqoption_research.desktop_observation.contracts import (
    AccountMode,
    RecognitionStatus,
    SafetyStatus,
)
from iqoption_research.desktop_observation.service import unavailable_snapshot
from iqoption_research.research.prospective_eval import UnverifiedOutcomeProvenanceError

pytestmark = pytest.mark.desktop


@pytest.fixture
def tk_root() -> Iterator[Any]:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter unavailable: {exc}")
    root.withdraw()
    yield root
    # Dashboard.close() may already have destroyed the top-level Tk interpreter.
    with contextlib.suppress(tk.TclError):
        root.destroy()


def _failed_refresh(_root: Path) -> dict[str, Any]:
    raise UnverifiedOutcomeProvenanceError(
        "Outcome candle for boundary 1795200360 lacks verifiable broker acquisition evidence "
        "(provenance='UNVERIFIED')"
    )


def _wait_for_audit(dashboard: Any) -> None:
    deadline = time.monotonic() + 10
    while dashboard.pending is not None and not dashboard.pending.done():
        assert time.monotonic() < deadline, "offline audit future did not settle"
        time.sleep(0.01)
    dashboard.tick()


class _FakeShadowAdapter:
    """Read-only adapter fixture; no capture, OCR or broker interaction."""

    def __init__(self, *, stop_file: Path) -> None:
        self.stop_file = stop_file

    def observe(self) -> Any:
        return replace(
            unavailable_snapshot("fixture"),
            evidence_class="GENUINE_WINDOWS_OBSERVATION",
            is_genuine_observation=True,
            app_available=True,
            identity_ok=True,
            account_mode=AccountMode.DEMO,
            recognition_status=RecognitionStatus.OK,
            safety_status=SafetyStatus.SAFE,
            readiness="OK",
        )


def test_provenance_failure_renders_blocked_status_instead_of_blank_overview(
    tmp_path: Path, tk_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("IQRESEARCH_DESKTOP_SHADOW", raising=False)
    monkeypatch.setattr(app, "refresh", _failed_refresh)
    dashboard = app.Dashboard(tk_root, tmp_path)
    _wait_for_audit(dashboard)

    overview = dashboard.overview.get("1.0", "end")
    status = dashboard.subsystem_status.cget("text")
    assert dashboard.snapshot is None
    assert "Research preflight FAILED / BLOCKED" in status
    assert "Desktop Shadow" in status
    assert "DIAGNOSTICS" in status
    assert "UnverifiedOutcomeProvenanceError" in overview
    assert "1795200360" in overview
    assert "ACTION:" in overview
    assert "No candle, receipt or validation rule was changed or bypassed" in overview
    assert "OUTCOME EVALUATION      BLOCKED" in dashboard.details.get("1.0", "end")
    assert "BLOCKED" in dashboard.schedule.get("1.0", "end")
    assert "disabled" in dashboard.start_button.state()
    assert dashboard.model_diagnostics is not None
    assert dashboard.execution_center is not None
    shadow = dashboard.desktop_observation.latest()
    assert dashboard.desktop_observation.is_running is False
    assert shadow.recognition_status == RecognitionStatus.UNAVAILABLE
    assert shadow.safety_status == SafetyStatus.REJECTED
    assert shadow.account_mode == AccountMode.UNKNOWN
    dashboard.close()


def test_one_panel_tick_failure_does_not_block_unaffected_tabs(
    tmp_path: Path, tk_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("IQRESEARCH_DESKTOP_SHADOW", raising=False)
    monkeypatch.setattr(app, "refresh", _failed_refresh)
    dashboard = app.Dashboard(tk_root, tmp_path)
    _wait_for_audit(dashboard)

    calls: list[str] = []

    def _raise() -> None:
        raise RuntimeError("isolated panel failure")

    monkeypatch.setattr(dashboard.workstation, "tick", _raise)
    monkeypatch.setattr(dashboard.model_diagnostics, "tick", lambda: calls.append("diagnostics"))
    dashboard.tick()

    assert calls == ["diagnostics"]
    assert "workstation" in dashboard.degraded_panels
    assert "DEGRADED PANELS" in dashboard.subsystem_status.cget("text")
    dashboard.close()


def test_desktop_shadow_stays_read_only_and_independent_when_research_is_blocked(
    tmp_path: Path, tk_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IQRESEARCH_DESKTOP_SHADOW", "1")
    stop_file = tmp_path / "data/desktop_observation/STOP"
    monkeypatch.setattr(
        windows_adapter,
        "WindowsDesktopAdapter",
        lambda **_kwargs: _FakeShadowAdapter(stop_file=stop_file),
    )
    monkeypatch.setattr(app, "refresh", _failed_refresh)
    dashboard = app.Dashboard(tk_root, tmp_path)
    _wait_for_audit(dashboard)

    assert dashboard.snapshot is None
    assert "BLOCKED" in dashboard.overview.get("1.0", "end")
    assert "disabled" in dashboard.start_button.state()
    assert dashboard.desktop_observation.is_running is True

    observed = dashboard.desktop_observation.latest()
    assert observed.recognition_status == RecognitionStatus.OK
    assert observed.account_mode == AccountMode.DEMO
    assert observed.safety_status == SafetyStatus.SAFE
    assert observed.evidence_class == "GENUINE_WINDOWS_OBSERVATION"

    stop_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.write_text("stop", encoding="utf-8")
    stopped = dashboard.desktop_observation.latest()
    assert stopped.recognition_status == RecognitionStatus.STALE
    assert stopped.safety_status == SafetyStatus.REJECTED
    assert stopped.stop_file_present is True
    assert stopped.readiness == "STOPPED"
    dashboard.close()
