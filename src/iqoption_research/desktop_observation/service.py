"""Background, fail-closed desktop observation service.

Capture and OCR happen only on this service's daemon worker thread.  Readers get
an immutable cached snapshot and never trigger capture themselves.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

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
)
from iqoption_research.desktop_observation.journal import (
    SidecarJournal,
)

logger = logging.getLogger(__name__)

OPT_IN_ENV = "IQRESEARCH_DESKTOP_SHADOW"


def desktop_shadow_opted_in() -> bool:
    """Return whether the operator explicitly enabled passive capture."""
    return os.environ.get(OPT_IN_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


@runtime_checkable
class DesktopObservationAdapter(Protocol):
    """A source of timestamped, normalized desktop observations."""

    def observe(self) -> DesktopObservationSnapshot:
        """Return one snapshot; failures must fail closed as UNAVAILABLE."""
        ...


class NullAdapter:
    """Adapter used when desktop shadow validation is not opted in."""

    def observe(self) -> DesktopObservationSnapshot:
        return unavailable_snapshot("desktop shadow validation is not enabled")


def unavailable_snapshot(reason: str) -> DesktopObservationSnapshot:
    """Create a minimal, honest, fail-closed snapshot."""
    now = time.time()
    return DesktopObservationSnapshot(
        snapshot_id=new_id("desktop_unavailable"),
        captured_at_utc=datetime.now(UTC).isoformat(),
        captured_at_epoch=now,
        evidence_class="UNAVAILABLE",
        is_genuine_observation=False,
        app_available=False,
        identity_ok=False,
        window_title=None,
        window_class=None,
        pid=None,
        executable_name=None,
        account_mode=AccountMode.UNKNOWN,
        balance=None,
        asset=None,
        instrument_family=None,
        instrument_class=InstrumentClass.UNKNOWN,
        otc_status=OtcStatus.UNKNOWN,
        observed_direction=PaperDirection.ABSTAIN,
        investment_amount=None,
        expiration=ExpirationObservation(kind=ExpirationKind.UNKNOWN, raw=""),
        observed_payout_pct=None,
        calculated_payout_pct=None,
        payout_status=PayoutStatus.UNKNOWN,
        recognition_status=RecognitionStatus.UNAVAILABLE,
        safety_status=SafetyStatus.REJECTED,
        readiness="UNAVAILABLE",
        foreground_ok=False,
        focus_status="UNKNOWN",
        stop_file_present=False,
        warnings=(reason,),
    )


class DesktopObservationService:
    """Owns the observation worker and the cached latest snapshot."""

    def __init__(
        self,
        adapter: DesktopObservationAdapter | None = None,
        *,
        journal: SidecarJournal | None = None,
        interval_seconds: float = 2.0,
        auto_start: bool = False,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        self.adapter = adapter or NullAdapter()
        self.journal = journal or SidecarJournal()
        self.interval_seconds = float(interval_seconds)
        self._latest = unavailable_snapshot("observation worker has not produced a snapshot")
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        if auto_start:
            self.start()

    @classmethod
    def from_environment(
        cls,
        *,
        enabled: bool | None = None,
        journal: SidecarJournal | None = None,
        interval_seconds: float = 2.0,
        auto_start: bool = True,
    ) -> DesktopObservationService:
        """Create a service that captures only when explicitly opted in.

        The default dashboard and bot commands remain unchanged: without the
        opt-in environment variable or an explicit caller override this returns
        a stopped NullAdapter service.
        """
        is_enabled = desktop_shadow_opted_in() if enabled is None else enabled
        service = cls(journal=journal, interval_seconds=interval_seconds)
        if not is_enabled:
            return service
        try:
            service.install_windows_adapter()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Desktop observation adapter unavailable: %s", exc)
            return service
        if auto_start:
            service.start()
        return service

    def install_windows_adapter(self) -> None:
        """Install the real capture adapter; fail closed if it cannot be loaded."""
        if not isinstance(self.adapter, NullAdapter):
            return
        from iqoption_research.desktop_observation.windows_adapter import (
            WindowsDesktopAdapter,
        )

        self.adapter = WindowsDesktopAdapter(journal=self.journal)

    def activate(self) -> None:
        """Explicitly enable this dashboard-owned service without creating another worker."""
        if self.is_running:
            if not isinstance(self.adapter, NullAdapter):
                return
            self.stop()
        self.install_windows_adapter()
        self.start()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the passive capture worker; safe to call more than once."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._work,
                name="desktop-observation-shadow",
                daemon=True,
            )
            self._thread.start()

    def stop(self, *, timeout_seconds: float = 5.0) -> None:
        """Stop the worker without raising if sidecar shutdown fails."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            try:
                thread.join(timeout=timeout_seconds)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Desktop observation worker join failed: %s", exc)
        # Retain a timed-out worker so start cannot create a second capture loop.
        if thread is None or not thread.is_alive():
            self._thread = None

    def latest(self) -> DesktopObservationSnapshot:
        """Return the cached snapshot without performing capture or OCR."""
        with self._lock:
            snapshot = self._latest
        stop_file = getattr(self.adapter, "stop_file", None)
        stopped = stop_file is not None and stop_file.exists()
        age = time.time() - snapshot.captured_at_epoch
        if stopped or self._stop_event.is_set() or not -2 <= age <= 10:
            return replace(
                snapshot,
                recognition_status=RecognitionStatus.STALE,
                safety_status=SafetyStatus.REJECTED,
                stop_file_present=bool(stopped),
                readiness="STOPPED" if stopped or self._stop_event.is_set() else "STALE",
            )
        return snapshot

    def journal_dir(self) -> Path:
        return self.journal.directory

    def _work(self) -> None:
        while not self._stop_event.is_set():
            try:
                snapshot = self.adapter.observe()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Desktop observation adapter failed: %s", exc)
                snapshot = unavailable_snapshot(f"adapter failure: {type(exc).__name__}")
            if self._stop_event.is_set():
                break
            with self._lock:
                self._latest = snapshot
            try:
                self.journal.append_snapshot(snapshot)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Desktop observation journal append failed: %s", exc)
            self._stop_event.wait(self.interval_seconds)
