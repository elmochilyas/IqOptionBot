"""Independent append-only sidecar journal for desktop shadow evidence.

The journal is deliberately separate from execution, risk, and prediction
journals.  It stores normalized field values only: no screenshots, raw OCR text,
credentials, account identifiers, or machine identifiers.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from iqoption_research.desktop_observation.contracts import (
    DesktopObservationSnapshot,
    PaperDecisionSnapshot,
    ShadowComparison,
)

DEFAULT_DESKTOP_OBSERVATION_DIR = Path("data/desktop_observation")
SNAPSHOTS_FILE = "observation_snapshots.jsonl"
DECISIONS_FILE = "paper_decisions.jsonl"
COMPARISONS_FILE = "shadow_comparisons.jsonl"


class SidecarJournal:
    """Thread-safe JSONL append writer for the passive sidecar."""

    def __init__(self, directory: Path | str = DEFAULT_DESKTOP_OBSERVATION_DIR) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()

    def append_snapshot(self, snapshot: DesktopObservationSnapshot) -> None:
        self._append(SNAPSHOTS_FILE, snapshot.to_dict())

    def append_decision(self, decision: PaperDecisionSnapshot) -> None:
        self._append(DECISIONS_FILE, decision.to_dict())

    def append_comparison(self, comparison: ShadowComparison) -> None:
        self._append(COMPARISONS_FILE, comparison.to_dict())

    def read_last(self, filename: str) -> dict[str, Any] | None:
        """Read the last complete JSON object from a bounded tail scan."""
        path = self.directory / filename
        try:
            with path.open("rb") as handle:
                handle.seek(0, 2)
                end = handle.tell()
                start = max(0, end - 64 * 1024)
                handle.seek(start)
                lines = handle.read().splitlines()
        except OSError:
            return None
        for line in reversed(lines):
            try:
                payload = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                return payload
        return None

    def _append(self, filename: str, payload: dict[str, Any]) -> None:
        record = {
            "logged_at_utc": datetime.now(UTC).isoformat(),
            "record": payload,
        }
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / filename).open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
                handle.flush()
