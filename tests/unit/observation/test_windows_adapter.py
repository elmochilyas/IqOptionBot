"""Offline Windows-adapter tests with injected frames and no broker interaction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from iqoption_research.desktop_observation.contracts import (
    AccountMode,
    ExpirationKind,
    InstrumentClass,
)
from iqoption_research.desktop_observation.windows_adapter import (
    WindowsDesktopAdapter,
)

pytestmark = pytest.mark.unit


def test_non_windows_platform_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "test-platform")
    snapshot = WindowsDesktopAdapter().observe()
    assert snapshot.recognition_status.value == "UNAVAILABLE"
    assert snapshot.safety_status.value == "REJECTED"
    assert snapshot.is_genuine_observation is False


def test_stop_file_fails_closed_before_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = tmp_path / "STOP"
    stop.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "platform", "win32")
    snapshot = WindowsDesktopAdapter(stop_file=stop).observe()
    assert snapshot.stop_file_present is True
    assert any("stop file" in warning for warning in snapshot.warnings)


def test_layout_mismatch_fails_closed_without_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = WindowsDesktopAdapter()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        adapter,
        "_window_identity",
        lambda: {
            "hwnd": 1,
            "title": "IQ Option",
            "class": "IQ_OPTION",
            "pid": 1,
            "executable_name": "IQ Option.exe",
            "dpi": 120,
            "foreground_ok": True,
        },
    )
    monkeypatch.setattr(adapter, "_capture_frame", lambda _: np.zeros((100, 100, 3)))
    monkeypatch.setattr(adapter, "_client_image", lambda frame: frame)
    snapshot = adapter.observe()
    assert snapshot.recognition_status.value == "UNAVAILABLE"
    assert any("layout" in warning for warning in snapshot.warnings)


def test_field_parsers_are_ambiguous_and_product_aware() -> None:
    parse = WindowsDesktopAdapter._parse_field
    assert parse("investment_amount", ["100.00"])[0] == 100.0
    assert parse("investment_amount", ["100.00", "200.00"])[1] == "ambiguous"
    assert parse("payout_percentage", ["+85%"])[0] == 85.0
    assert parse("payout_percentage", ["980/0"])[0] == 98.0
    assert parse("potential_profit", ["+$9,807.84"])[0] == 9807.84
    assert parse("instrument_family", ["OTC"])[0] is None
    assert parse("instrument_family", ["Digital"])[0] == InstrumentClass.DIGITAL.value
    expiration = parse("expiration", ["1:30"])[0]
    assert expiration.kind is ExpirationKind.RELATIVE_DURATION
    assert expiration.duration_seconds == 90.0
    assert parse("selected_asset", ["EUR/USD OTC"])[0] == "EURUSD"
    assert parse("selected_asset", ["EUR/USD..."])[1] == "ambiguous"
    assert parse("payout_percentage", ["1980"])[0] is None


def test_header_color_heuristic_classifies_visible_demo_state() -> None:
    from iqoption_research.desktop_observation.calibration import load_calibration

    pytest.importorskip("cv2")
    image = np.zeros((991, 1920, 3), dtype=np.uint8)
    image[20:70, 1546:1700] = (20, 150, 200)
    assert WindowsDesktopAdapter._account_mode(image, load_calibration()) is AccountMode.DEMO


def test_adapter_source_contains_no_input_or_account_controls() -> None:
    package_dir = (
        Path(__file__).resolve().parents[3] / "src" / "iqoption_research" / "desktop_observation"
    )
    text = "\n".join(path.read_text(encoding="utf-8") for path in sorted(package_dir.glob("*.py")))
    for forbidden in (
        "SendInput",
        "SetCursorPos",
        "mouse_event",
        "SetForegroundWindow",
        "DÉPOT",
        "deposit",
    ):
        assert forbidden not in text
    assert "parse_otc_status" in text


def test_native_callback_registration_and_frame_crop(monkeypatch, tmp_path):
    from types import SimpleNamespace

    class Capture:
        def __init__(self, **kwargs):
            self.handlers = {}

        def event(self, handler):
            assert handler.__name__ in {"on_frame_arrived", "on_closed"}
            self.handlers[handler.__name__] = handler
            return handler

        def start_free_threaded(self):
            control = SimpleNamespace(stop=lambda: None)
            frame = np.zeros((120, 100, 4), dtype=np.uint8)
            frame[:10] = 255
            self.handlers["on_frame_arrived"](SimpleNamespace(frame_buffer=frame), control)
            return control

    monkeypatch.setitem(sys.modules, "windows_capture", SimpleNamespace(WindowsCapture=Capture))
    adapter = WindowsDesktopAdapter(stop_file=tmp_path / "STOP")
    frame = adapter._capture_frame(42)
    assert adapter._client_image(frame).shape == (110, 100, 3)


def test_stop_and_focus_change_during_recognition_reject(monkeypatch, tmp_path):
    from iqoption_research.desktop_observation.calibration import load_calibration

    monkeypatch.setattr(sys, "platform", "win32")
    pytest.importorskip("cv2")
    stop = tmp_path / "STOP"
    adapter = WindowsDesktopAdapter(
        stop_file=stop, frame_provider=lambda _: np.zeros((991, 1920, 3), dtype=np.uint8)
    )
    identity = {"hwnd": 42, "dpi": 120, "foreground_ok": True}
    monkeypatch.setattr(adapter, "_window_identity", lambda: identity.copy())

    def ocr(image):
        stop.touch()
        return []

    monkeypatch.setattr(adapter, "_ocr", ocr)
    snapshot = adapter.observe()
    assert snapshot.stop_file_present
    assert snapshot.safety_status.value == "REJECTED"
    stop.unlink()
    identities = iter([identity, {**identity, "foreground_ok": False}])
    monkeypatch.setattr(adapter, "_window_identity", lambda: next(identities))
    monkeypatch.setattr(adapter, "_ocr", lambda _: [])
    assert adapter.observe().safety_status.value == "REJECTED"
    assert load_calibration()["dpi"] == 120


def test_calibration_rejects_rect_outside_frame(tmp_path):
    import json

    from iqoption_research.desktop_observation.calibration import CalibrationError, load_calibration

    calibration = load_calibration()
    calibration["fields"]["balance"] = [1910, 0, 100, 20]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(calibration))
    with pytest.raises(CalibrationError):
        load_calibration(path)


def test_panel_diagnostic_rejects_conflicting_evidence(monkeypatch):
    pytest.importorskip("cv2")
    from iqoption_research.desktop_observation import diagnostics
    from iqoption_research.desktop_observation.windows_adapter import TextLine

    image = np.zeros((991, 1920, 3), dtype=np.uint8)
    monkeypatch.setattr(diagnostics, "_panel_geometry", lambda _: {"geom_state": "closed"})
    assert diagnostics.classify_panel(image, []) == "CLOSED"
    lines = [TextLine("HISTORIQUE", (100, 100, 80, 20)), TextLine("X", (200, 100, 20, 20))]
    assert diagnostics.classify_panel(image, lines) == "UNKNOWN"
    monkeypatch.setattr(diagnostics, "_panel_geometry", lambda _: {"geom_state": "open"})
    assert diagnostics.classify_panel(image, lines) == "OPEN"
    assert diagnostics.classify_panel(image, []) == "UNKNOWN"


def test_unexpected_native_failure_is_sanitized_and_fail_closed(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    adapter = WindowsDesktopAdapter()

    def failure():
        raise RuntimeError("private exception payload")

    monkeypatch.setattr(adapter, "_window_identity", failure)
    snapshot = adapter.observe()
    assert snapshot.safety_status.value == "REJECTED"
    assert snapshot.recognition_status.value == "UNAVAILABLE"
    assert "private exception payload" not in str(snapshot.to_dict())
