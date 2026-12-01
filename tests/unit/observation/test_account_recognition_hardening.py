"""Fail-closed multi-frame account recognition from calibrated balance colour."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from iqoption_research.desktop_observation.account import (
    AccountFrameEvidence,
    AccountStateTracker,
    classify_balance_roi,
)
from iqoption_research.desktop_observation.calibration import load_calibration
from iqoption_research.desktop_observation.contracts import AccountMode
from iqoption_research.desktop_observation.windows_adapter import (
    WindowsDesktopAdapter,
)

pytestmark = pytest.mark.unit


def _evidence(label: AccountMode, reason: str = "orange balance text") -> AccountFrameEvidence:
    return AccountFrameEvidence(label, 500, 0, 5000, reason)


def test_two_fresh_agreeing_frames_are_required() -> None:
    tracker = AccountStateTracker(min_agree=2)
    assert tracker.submit(100.0, _evidence(AccountMode.DEMO)) is AccountMode.UNKNOWN
    assert tracker.submit(102.0, _evidence(AccountMode.DEMO)) is AccountMode.DEMO
    assert "2 fresh frames" in tracker.reason


def test_green_agreement_reports_real_ui_state() -> None:
    tracker = AccountStateTracker(min_agree=2)
    green = AccountFrameEvidence(AccountMode.REAL, 0, 500, 5000, "green balance text")
    assert tracker.submit(10.0, green) is AccountMode.UNKNOWN
    assert tracker.submit(12.0, green) is AccountMode.REAL


def test_conflicting_frames_reject_and_do_not_carry_forward() -> None:
    tracker = AccountStateTracker(min_agree=2)
    assert tracker.submit(1.0, _evidence(AccountMode.DEMO)) is AccountMode.UNKNOWN
    assert tracker.submit(2.0, _evidence(AccountMode.REAL)) is AccountMode.UNKNOWN
    assert "conflicting" in tracker.reason
    assert tracker.submit(3.0, _evidence(AccountMode.DEMO)) is AccountMode.UNKNOWN


def test_stale_gap_and_insufficient_evidence_reset_agreement() -> None:
    tracker = AccountStateTracker(min_agree=2, max_gap_seconds=3.0)
    assert tracker.submit(0.0, _evidence(AccountMode.DEMO)) is AccountMode.UNKNOWN
    assert tracker.submit(5.0, _evidence(AccountMode.DEMO)) is AccountMode.UNKNOWN
    assert tracker.submit(6.0, _evidence(AccountMode.DEMO)) is AccountMode.DEMO
    insufficient = AccountFrameEvidence(
        AccountMode.UNKNOWN, 1, 1, 5000, "insufficient balance colour evidence"
    )
    assert tracker.submit(7.0, insufficient) is AccountMode.UNKNOWN
    assert tracker.submit(8.0, _evidence(AccountMode.DEMO)) is AccountMode.UNKNOWN


def test_calibrated_roi_colours_and_conflicts_fail_closed() -> None:
    pytest.importorskip("cv2")
    calibration = load_calibration()
    orange = np.zeros((991, 1920, 3), dtype=np.uint8)
    orange[20:70, 1546:1700] = (20, 150, 200)
    green = np.zeros((991, 1920, 3), dtype=np.uint8)
    green[20:70, 1546:1700] = (20, 200, 90)
    mixed = np.zeros((991, 1920, 3), dtype=np.uint8)
    mixed[20:50, 1546:1700] = (20, 150, 200)
    mixed[50:70, 1546:1700] = (20, 200, 90)
    assert classify_balance_roi(orange, calibration).label is AccountMode.DEMO
    assert classify_balance_roi(green, calibration).label is AccountMode.REAL
    assert classify_balance_roi(mixed, calibration).label is AccountMode.UNKNOWN


def test_adapter_agreement_is_invalidated_by_stop_and_recovery(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(sys, "platform", "win32")
    stop = tmp_path / "STOP"
    adapter = WindowsDesktopAdapter(stop_file=stop)
    image = np.zeros((991, 1920, 3), dtype=np.uint8)
    image[20:70, 1546:1700] = (20, 150, 200)
    identity = {
        "hwnd": 42,
        "title": "IQ Option",
        "class": "IQ_OPTION",
        "pid": 42,
        "executable_name": "IQ Option.exe",
        "dpi": 120,
        "foreground_ok": True,
    }
    monkeypatch.setattr(adapter, "_window_identity", lambda: identity.copy())
    monkeypatch.setattr(adapter, "_capture_frame", lambda _: image)
    monkeypatch.setattr(adapter, "_client_image", lambda frame: frame)
    monkeypatch.setattr(adapter, "_ocr", lambda _: [])
    try:
        assert adapter.observe().account_mode is AccountMode.UNKNOWN
        assert adapter.observe().account_mode is AccountMode.DEMO
        stop.touch()
        failed = adapter.observe()
        assert failed.account_mode is AccountMode.UNKNOWN
        assert failed.stop_file_present
        stop.unlink()
        assert adapter.observe().account_mode is AccountMode.UNKNOWN
        assert adapter.observe().account_mode is AccountMode.DEMO
    finally:
        stop.unlink(missing_ok=True)
        monkeypatch.undo()
