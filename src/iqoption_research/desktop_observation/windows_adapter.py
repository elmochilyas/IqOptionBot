"""Optional, lazily imported Windows read-only observation adapter.

This module never imports Windows-only packages at import time.  When any
required dependency, identity check, calibration, layout, or recognition step is
unavailable, it returns a fail-closed snapshot rather than guessing.  It never
clicks, focuses, moves, or otherwise interacts with the IQ Option window.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from iqoption_research.desktop_observation.account import (
    AccountStateTracker,
    classify_balance_roi,
)
from iqoption_research.desktop_observation.calibration import (
    CalibrationError,
    field_rect,
    layout_matches,
    load_calibration,
)
from iqoption_research.desktop_observation.contracts import (
    AccountMode,
    DesktopObservationSnapshot,
    ExpirationKind,
    ExpirationObservation,
    InstrumentClass,
    OtcStatus,
    PaperDirection,
    PayoutStatus,
    RecognitionStatus,
    SafetyStatus,
    new_id,
    normalize_asset_symbol,
    parse_expiration,
    parse_instrument_class,
    parse_money,
    parse_otc_status,
    parse_payout_percent,
)
from iqoption_research.desktop_observation.journal import (
    DEFAULT_DESKTOP_OBSERVATION_DIR,
    SidecarJournal,
)

EXPECTED_TITLE = "IQ Option"
EXPECTED_CLASS = "IQ_OPTION"
EXPECTED_EXECUTABLE = "iq option.exe"
EXPECTED_INSTALL_FOLDER = "iq option"
DEFAULT_STOP_FILE = DEFAULT_DESKTOP_OBSERVATION_DIR / "STOP"


@dataclass(frozen=True, slots=True)
class TextLine:
    """OCR line with bounding box in the supplied image's pixel coordinates."""

    text: str
    rect: tuple[int, int, int, int]


class WindowsDesktopAdapter:
    """Capture one verified IQ Option window frame and normalize visible fields."""

    def __init__(
        self,
        *,
        calibration_path: Path | None = None,
        stop_file: Path | None = None,
        journal: SidecarJournal | None = None,
        frame_provider: Callable[[int], Any] | None = None,
        ocr_provider: Callable[[Any], Sequence[TextLine]] | None = None,
        account_tracker: AccountStateTracker | None = None,
    ) -> None:
        self.calibration_path = calibration_path
        self.journal = journal or SidecarJournal()
        self.stop_file = stop_file or self.journal.directory / "STOP"
        self._frame_provider = frame_provider
        self._ocr_provider = ocr_provider
        self._genuine = frame_provider is None and ocr_provider is None
        self._account_tracker = account_tracker or AccountStateTracker()

    @property
    def account_min_frames(self) -> int:
        """Number of fresh agreeing frames required before reporting a mode."""
        return self._account_tracker.min_agree

    def observe(self) -> DesktopObservationSnapshot:
        """Return one snapshot, failing closed on every uncertainty."""
        try:
            snapshot = self._observe()
        except Exception as exc:  # noqa: BLE001
            snapshot = _fail(time.time(), f"observer failed: {type(exc).__name__}")
        if not snapshot.app_available:
            # Any capture, identity or stop failure invalidates prior account frames.
            self._account_tracker.reset()
        return snapshot

    def _observe(self) -> DesktopObservationSnapshot:
        now = time.time()
        if sys.platform != "win32":
            return _fail(now, "Windows desktop capture is unavailable on this platform")
        if self.stop_file.exists():
            return _fail(now, "operator stop file is present", stop_file_present=True)
        try:
            calibration = load_calibration(self.calibration_path)
        except CalibrationError as exc:
            return _fail(now, str(exc))

        identity = self._window_identity()
        if "error" in identity:
            return _fail(now, str(identity["error"]))

        try:
            frame = self._capture_frame(int(identity["hwnd"]))
        except Exception as exc:  # noqa: BLE001
            return _fail(now, f"frame capture failed: {type(exc).__name__}")

        image = self._client_image(frame)
        if image is None:
            return _fail(now, "client image could not be derived from frame")
        image_size = (int(image.shape[1]), int(image.shape[0]))
        if not layout_matches(
            calibration,
            image_size=image_size,
            dpi=int(identity["dpi"]),
        ):
            return _fail(
                now,
                "calibrated layout does not match the observed window size/DPI",
            )

        try:
            lines = self._ocr(image)
        except Exception as exc:  # noqa: BLE001
            return _fail(now, f"OCR unavailable: {type(exc).__name__}")

        fields = self._read_fields(image, calibration, lines)
        current_identity = self._window_identity()
        if current_identity != identity or self.stop_file.exists():
            return _fail(
                now,
                "window/focus changed or emergency stop during capture",
                stop_file_present=self.stop_file.exists(),
            )
        warnings = [f"{name}: {status}" for name, (_, status) in fields.items() if status != "ok"]
        warnings.append("Selected direction is not read; HAUT/BAS are never targeted or clicked.")

        observed_payout = fields["payout_percentage"][0]
        calculated_payout = self._calculated_payout(fields)
        payout_status = PayoutStatus.UNKNOWN
        if observed_payout is not None and calculated_payout is not None:
            if abs(float(observed_payout) - float(calculated_payout)) > 2.0:
                payout_status = PayoutStatus.CONFLICT
                warnings.append("payout conflict: observed and calculated values disagree")
            else:
                payout_status = PayoutStatus.OK
        elif observed_payout is not None:
            payout_status = PayoutStatus.OK

        from iqoption_research.desktop_observation.diagnostics import classify_panel

        panel_state = classify_panel(image, lines)
        account_mode = self._observed_account_mode(now, image, calibration)
        if account_mode is AccountMode.UNKNOWN:
            warnings.append(f"account recognition: {self._account_tracker.reason}")
        if account_mode is AccountMode.REAL:
            warnings.append("visible UI account mode is REAL; verification is still required")

        essential_ok = all(
            fields[name][1] == "ok"
            for name in (
                "selected_asset",
                "investment_amount",
                "expiration",
                "payout_percentage",
            )
        )
        foreground_ok = bool(identity["foreground_ok"])
        safety_status = (
            SafetyStatus.SAFE
            if account_mode is AccountMode.DEMO and foreground_ok
            else SafetyStatus.WARNING
        )
        if payout_status is PayoutStatus.CONFLICT:
            safety_status = SafetyStatus.REJECTED
        recognition_status = (
            RecognitionStatus.OK
            if essential_ok and account_mode is not AccountMode.UNKNOWN
            else RecognitionStatus.AMBIGUOUS
        )
        readiness = (
            "OBSERVATION_READY - UI state only"
            if essential_ok and foreground_ok and account_mode is AccountMode.DEMO
            else "PARTIAL - evidence is insufficient for shadow comparison"
        )

        expiration_raw = fields["expiration"][0]
        expiration = (
            parse_expiration(str(expiration_raw))
            if expiration_raw is not None and not isinstance(expiration_raw, ExpirationObservation)
            else expiration_raw
            if isinstance(expiration_raw, ExpirationObservation)
            else ExpirationObservation(ExpirationKind.UNKNOWN, raw="")
        )
        asset_value = fields["selected_asset"][0]
        family_value = fields["instrument_family"][0]
        evidence_class = (
            "GENUINE_WINDOWS_OBSERVATION" if self._genuine else "INJECTED_FRAME_UNVERIFIED"
        )
        return DesktopObservationSnapshot(
            snapshot_id=new_id("desktop_obs"),
            captured_at_utc=datetime.fromtimestamp(now, tz=UTC).isoformat(),
            captured_at_epoch=now,
            evidence_class=evidence_class,
            is_genuine_observation=self._genuine,
            app_available=True,
            identity_ok=True,
            window_title=str(identity["title"]),
            window_class=str(identity["class"]),
            pid=int(identity["pid"]),
            executable_name=str(identity["executable_name"]),
            account_mode=account_mode,
            balance=fields["balance"][0] if isinstance(fields["balance"][0], float) else None,
            asset=str(asset_value) if asset_value is not None else None,
            instrument_family=str(family_value) if family_value is not None else None,
            instrument_class=(
                parse_instrument_class(str(family_value))
                if family_value is not None
                else InstrumentClass.UNKNOWN
            ),
            otc_status=fields["otc_status"][0],
            observed_direction=PaperDirection.ABSTAIN,
            investment_amount=(
                fields["investment_amount"][0]
                if isinstance(fields["investment_amount"][0], float)
                else None
            ),
            expiration=expiration,
            observed_payout_pct=(float(observed_payout) if observed_payout is not None else None),
            calculated_payout_pct=(
                float(calculated_payout) if calculated_payout is not None else None
            ),
            payout_status=payout_status,
            recognition_status=recognition_status,
            safety_status=safety_status,
            readiness=readiness,
            foreground_ok=foreground_ok,
            focus_status="FOREGROUND" if foreground_ok else "BACKGROUND",
            stop_file_present=False,
            non_trading_panel_state=panel_state,
            warnings=tuple(warnings),
        )

    def _window_identity(self) -> dict[str, Any]:
        import ctypes
        import ctypes.wintypes as wt

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:  # noqa: BLE001
            try:
                ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
            except Exception:  # noqa: BLE001
                user32.SetProcessDpiAwareness()

        user32.GetWindowTextLengthW.argtypes = [wt.HWND]
        user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
        user32.GetForegroundWindow.restype = wt.HWND
        user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
        user32.GetWindowThreadProcessId.restype = wt.DWORD
        user32.GetDpiForWindow.argtypes = [wt.HWND]
        user32.GetDpiForWindow.restype = wt.UINT
        kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        kernel32.OpenProcess.restype = wt.HANDLE
        kernel32.CloseHandle.argtypes = [wt.HANDLE]
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wt.HANDLE,
            wt.DWORD,
            wt.LPWSTR,
            ctypes.POINTER(wt.DWORD),
        ]

        matches: list[int] = []

        @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def _enum(hwnd: int, _: int) -> bool:
            length = user32.GetWindowTextLengthW(hwnd)
            title_buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title_buffer, length + 1)
            class_buffer = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, class_buffer, 256)
            if (
                title_buffer.value.strip() == EXPECTED_TITLE
                and class_buffer.value == EXPECTED_CLASS
            ):
                matches.append(int(hwnd))
            return True

        user32.EnumWindows(_enum, 0)
        if len(matches) != 1:
            return {"error": f"expected exactly one IQ Option window, found {len(matches)}"}
        hwnd = matches[0]
        user32.IsWindowVisible.argtypes = [wt.HWND]
        user32.IsIconic.argtypes = [wt.HWND]
        user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return {"error": "IQ Option window is hidden or minimized"}
        rect = wt.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return {"error": "window geometry unavailable"}
        process_id = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        pid = int(process_id.value)
        process = kernel32.OpenProcess(0x1000, False, pid)
        executable_path: str | None = None
        if process:
            try:
                buffer = ctypes.create_unicode_buffer(1024)
                size = wt.DWORD(len(buffer))
                if kernel32.QueryFullProcessImageNameW(process, 0, buffer, ctypes.byref(size)):
                    executable_path = buffer.value
            finally:
                kernel32.CloseHandle(process)
        if not executable_path:
            return {"error": "process executable could not be verified"}
        path = Path(executable_path)
        trusted_paths = {
            (Path(root) / "IQ Option" / "IQ Option.exe").resolve()
            for key in ("ProgramFiles", "ProgramFiles(x86)")
            if (root := os.environ.get(key))
        }
        if (
            path.resolve() not in trusted_paths
            or path.name.casefold() != EXPECTED_EXECUTABLE
            or path.parent.name.casefold() != EXPECTED_INSTALL_FOLDER
        ):
            return {"error": "process executable is not the expected IQ Option desktop binary"}
        return {
            "hwnd": hwnd,
            "rect": (rect.left, rect.top, rect.right, rect.bottom),
            "title": EXPECTED_TITLE,
            "class": EXPECTED_CLASS,
            "pid": pid,
            "executable_name": path.name,
            "dpi": int(user32.GetDpiForWindow(hwnd)),
            "foreground_ok": int(user32.GetForegroundWindow() or 0) == hwnd,
        }

    def _capture_frame(self, hwnd: int) -> Any:
        if self._frame_provider is not None:
            return self._frame_provider(hwnd)
        try:
            import numpy as np
            from windows_capture import WindowsCapture
        except ImportError as exc:
            raise RuntimeError("Windows capture dependency is unavailable") from exc
        state: dict[str, Any] = {"frame": None}

        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, draw_border=False)

        @capture.event
        def on_frame_arrived(frame: Any, controller: Any) -> None:
            arr = np.asarray(frame.frame_buffer)
            if arr.ndim == 1:
                arr = arr.reshape((frame.height, frame.width, 4))
            state["frame"] = arr[:, :, :3].copy()
            controller.stop()

        @capture.event
        def on_closed() -> None:
            return None

        import threading

        ready = threading.Event()
        # Native callback registration requires the exact callback names above.
        control = capture.start_free_threaded()
        deadline = time.monotonic() + 5.0
        try:
            while state["frame"] is None and time.monotonic() < deadline:
                if self.stop_file.exists():
                    raise RuntimeError("operator stop during capture")
                ready.wait(0.05)
        finally:
            control.stop()
        if state["frame"] is None:
            raise RuntimeError("no Windows Graphics Capture frame was received")
        return state["frame"]

    @staticmethod
    def _client_image(frame: Any) -> Any:
        """Strip the light title bar using a dark-row heuristic (no screenshot)."""
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("numpy is unavailable") from exc
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] < 3:
            return None
        gray = (array[:, :, 0] * 0.114 + array[:, :, 1] * 0.587 + array[:, :, 2] * 0.299).mean(
            axis=1
        )
        limit = min(len(gray) - 20, int(array.shape[0] * 0.15))
        top = 0
        for y in range(max(limit, 0)):
            if gray[y] < 110 and gray[y : y + 12].mean() < 110:
                top = y
                break
        return array[top:, :, :3]

    def _ocr(self, image: Any) -> list[TextLine]:
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("numpy is unavailable") from exc
        if self._ocr_provider is not None:
            return list(self._ocr_provider(image))
        try:
            from PIL import Image
            from winsdk.windows.globalization import Language
            from winsdk.windows.graphics.imaging import BitmapDecoder
            from winsdk.windows.media.ocr import OcrEngine
            from winsdk.windows.storage.streams import DataWriter, InMemoryRandomAccessStream
        except ImportError as exc:
            raise RuntimeError("Windows Media OCR dependencies are unavailable") from exc

        engine = OcrEngine.try_create_from_language(Language("en-US"))
        if engine is None:
            engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            raise RuntimeError("no Windows OCR language engine is available")

        scale = 1
        if max(image.shape[:2]) > int(OcrEngine.max_image_dimension):
            raise RuntimeError("image exceeds OCR dimensions")
        enhanced = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
        rgb = enhanced[:, :, ::-1]
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")

        async def _recognize() -> list[TextLine]:
            stream: Any = InMemoryRandomAccessStream()
            writer: Any = DataWriter(stream)
            writer.write_bytes(buffer.getvalue())
            await writer.store_async()
            await writer.flush_async()
            stream.seek(0)
            decoder = await BitmapDecoder.create_async(stream)
            bitmap = await decoder.get_software_bitmap_async()
            result = await engine.recognize_async(bitmap)
            lines: list[TextLine] = []
            for line in result.lines or ():
                words = []
                for word in line.words or ():
                    rect = word.bounding_rect
                    words.append((int(rect.x), int(rect.y), int(rect.width), int(rect.height)))
                if not words:
                    continue
                x0 = max(min(w[0] for w in words), 0) // scale
                y0 = max(min(w[1] for w in words), 0) // scale
                x1 = int(max(w[0] + w[2] for w in words)) // scale
                y1 = int(max(w[1] + w[3] for w in words)) // scale
                lines.append(TextLine(str(line.text), (x0, y0, max(x1 - x0, 1), max(y1 - y0, 1))))
            return lines

        return asyncio.run(_recognize())

    def _read_fields(
        self,
        image: Any,
        calibration: dict[str, Any],
        lines: Sequence[TextLine],
    ) -> dict[str, tuple[Any, str]]:
        result: dict[str, tuple[Any, str]] = {}
        for name in (
            "investment_amount",
            "expiration",
            "payout_percentage",
            "potential_profit",
            "balance",
            "selected_asset",
            "instrument_family",
        ):
            x, y, width, height = field_rect(calibration, name)
            crop = image[y : y + height, x : x + width]
            if crop.size == 0:
                result[name] = (None, "missing")
                continue
            if self._ocr_provider is not None:
                crop_texts = [line.text for line in self._ocr(crop)]
            else:
                import cv2

                from iqoption_research.desktop_observation.image_processing import (
                    preprocess_variants,
                )

                crop_texts = [
                    line.text
                    for variant in preprocess_variants(crop, name).values()
                    for line in self._ocr(cv2.cvtColor(variant, cv2.COLOR_GRAY2BGR))
                ]
            result[name] = self._parse_field(name, crop_texts)
        result["otc_status"] = (self._otc_status(lines, calibration), "ok")
        return result

    @staticmethod
    def _parse_field(name: str, texts: Sequence[str]) -> tuple[Any, str]:
        candidates: list[Any]
        if not texts:
            return None, "missing"
        if name in {"investment_amount", "potential_profit", "balance"}:
            money_values = [parse_money(text) for text in texts]
            candidates = [value for value in money_values if value is not None]
            if not candidates:
                return None, "unrecognized"
            if any(value != candidates[0] for value in candidates):
                return None, "ambiguous"
            return candidates[0], "ok"
        if name == "payout_percentage":
            payout_values = [parse_payout_percent(text) for text in texts]
            candidates = [value for value in payout_values if value is not None]
            if not candidates:
                return None, "unrecognized"
            if any(abs(value - candidates[0]) > 1.0 for value in candidates):
                return None, "ambiguous"
            return candidates[0], "ok"
        if name == "expiration":
            expiration_values = [parse_expiration(text) for text in texts]
            candidates = [
                value for value in expiration_values if value.kind is not ExpirationKind.UNKNOWN
            ]
            if not candidates:
                return None, "unrecognized"
            first = candidates[0]
            if any(
                value.kind is not first.kind
                or value.duration_seconds != first.duration_seconds
                or value.absolute_ts != first.absolute_ts
                for value in candidates
            ):
                return None, "ambiguous"
            return first, "ok"
        if name == "selected_asset":
            if any("..." in text or "\u2026" in text for text in texts):
                return None, "ambiguous"
            asset_values = [normalize_asset_symbol(text) for text in texts]
            candidates = [value for value in asset_values if value is not None]
            if not candidates or any(value != candidates[0] for value in candidates):
                return None, "ambiguous"
            return candidates[0], "ok"
        if name == "instrument_family":
            family_values = [parse_instrument_class(text) for text in texts]
            candidates = [value for value in family_values if value is not InstrumentClass.UNKNOWN]
            if not candidates:
                return None, "unrecognized"
            if any(value != candidates[0] for value in candidates):
                return None, "ambiguous"
            return candidates[0].value, "ok"
        return None, "unrecognized"

    @staticmethod
    def _otc_status(
        lines: Sequence[TextLine],
        calibration: dict[str, Any],
    ) -> OtcStatus:
        x, y, width, height = field_rect(calibration, "selected_asset")
        texts = [
            line.text
            for line in lines
            if x - 4 <= line.rect[0] <= x + width + 4 and y - 4 <= line.rect[1] <= y + height + 4
        ]
        joined = " ".join(texts)
        return parse_otc_status(joined)

    @staticmethod
    def _calculated_payout(fields: dict[str, tuple[Any, str]]) -> float | None:
        investment = fields["investment_amount"][0]
        profit = fields["potential_profit"][0]
        if not isinstance(investment, float) or not isinstance(profit, float) or investment <= 0:
            return None
        return round((profit / investment) * 100.0, 2)

    @staticmethod
    def _account_mode(image: Any, calibration: dict[str, Any]) -> AccountMode:
        """Raw single-frame evidence only; the adapter reports agreed state."""
        return classify_balance_roi(image, calibration).label

    def _observed_account_mode(
        self,
        now: float,
        image: Any,
        calibration: dict[str, Any],
    ) -> AccountMode:
        """Apply PoC-style fresh-frame agreement before reporting a mode."""
        evidence = classify_balance_roi(image, calibration)
        return self._account_tracker.submit(now, evidence)


def _fail(
    captured_at_epoch: float,
    reason: str,
    *,
    stop_file_present: bool = False,
) -> DesktopObservationSnapshot:
    from iqoption_research.desktop_observation.service import unavailable_snapshot

    snapshot = unavailable_snapshot(reason)
    return replace(
        snapshot,
        captured_at_epoch=captured_at_epoch,
        captured_at_utc=datetime.fromtimestamp(captured_at_epoch, tz=UTC).isoformat(),
        stop_file_present=stop_file_present,
        warnings=(reason,),
    )


__all__ = ["TextLine", "WindowsDesktopAdapter"]
