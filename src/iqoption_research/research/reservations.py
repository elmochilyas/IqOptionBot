"""Persistent chronological reservations and development-boundary enforcement.

This module reads reservation *metadata* only. It never opens a reserved
confirmatory dataset's candles, never evaluates outcomes and never changes a
frozen reservation. R3 protection is enforced where snapshots are prepared and
where experiment suites are started, not only in the UI.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_RESERVATION_PATH = Path("data/research_partitions/reservations_20261201.json")

R1_START = "2026-09-15T05:01:00+00:00"
R1_END = "2026-11-30T16:48:00+00:00"
R2_START = "2026-12-01T00:00:00+00:00"
R2_END = "2026-12-14T23:59:00+00:00"
R3_START = "2026-12-15T00:00:00+00:00"
R3_END = "2026-12-31T23:59:00+00:00"
UNCOVERED_START = R1_END
UNCOVERED_END = R2_START


def _parse_utc(value: str) -> datetime:
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _default_document() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "created_for": "Fresh data collection procedure 2026-12-01",
        "immutable": True,
        "execution_authority": "NONE",
        "disposition": "NO_DEMONSTRATED_EDGE",
        "reservations": [
            {
                "id": "R1",
                "purpose": "DEVELOPMENT",
                "start_utc": R1_START,
                "end_utc": R1_END,
                "description": "Already inspected development data; never confirmatory.",
            },
            {
                "id": "R2",
                "purpose": "DEVELOPMENT",
                "start_utc": R2_START,
                "end_utc": R2_END,
                "description": "Additional development data for future hypothesis work.",
            },
            {
                "id": "R3",
                "purpose": "CONFIRMATORY",
                "start_utc": R3_START,
                "end_utc": R3_END,
                "description": (
                    "Reserved untouched confirmatory interval. No development read, "
                    "training, calibration, model selection or feature optimization."
                ),
            },
        ],
        "uncovered_intervals": [
            {
                "start_utc": UNCOVERED_START,
                "end_utc": UNCOVERED_END,
                "m1_bar_count": 432,
                "note": (
                    "Explicitly uncovered between the last verified eligible candle "
                    "and the R2 start. Not silently included in R1 or R2."
                ),
            }
        ],
        "isolation_rules": [
            "Never pass a snapshot containing R3 to ExperimentRunner.run_suite.",
            "Keep R3 in a separate immutable snapshot; never merge it into a development snapshot.",
            "Service-boundary guards reject R3 overlap for any development-purpose operation.",
        ],
    }


@dataclass(frozen=True, slots=True)
class Reservation:
    id: str
    purpose: str
    start: datetime
    end: datetime
    description: str = ""

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Reservation:
        return cls(
            id=str(value["id"]),
            purpose=str(value["purpose"]).upper(),
            start=_parse_utc(str(value["start_utc"])),
            end=_parse_utc(str(value["end_utc"])),
            description=str(value.get("description", "")),
        )

    def overlaps(self, start: datetime, end: datetime) -> bool:
        """True for any shared instant in the inclusive UTC interval."""
        return self.start <= end and start <= self.end

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "purpose": self.purpose,
            "start_utc": self.start.isoformat(),
            "end_utc": self.end.isoformat(),
            "description": self.description,
        }


class ReservationError(PermissionError):
    """Raised when a development operation would touch a reserved interval."""


class ReservationManifest:
    def __init__(self, document: dict[str, Any]) -> None:
        reservations = document.get("reservations")
        if not isinstance(reservations, list) or not reservations:
            raise ValueError("Reservation file has no reservations")
        self.document = document
        self.reservations = tuple(
            Reservation.from_dict(item) for item in reservations if isinstance(item, dict)
        )
        if not self.reservations:
            raise ValueError("Reservation file has no valid reservations")
        self.uncovered_intervals: tuple[dict[str, Any], ...] = tuple(
            dict(item) for item in document.get("uncovered_intervals", []) if isinstance(item, dict)
        )

    @property
    def confirmatory(self) -> tuple[Reservation, ...]:
        return tuple(r for r in self.reservations if r.purpose == "CONFIRMATORY")

    def overlapping(self, start: datetime, end: datetime) -> tuple[Reservation, ...]:
        return tuple(r for r in self.reservations if r.overlaps(start, end))

    def assert_development_allowed(
        self,
        start_ts: int | None,
        end_ts: int | None,
        *,
        purpose: str = "DEVELOPMENT",
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        """Reject any development-purpose range that overlaps a confirmatory reservation."""
        label = snapshot_id or "unspecified dataset"
        if str(purpose).upper() == "CONFIRMATORY":
            return {
                "allowed": True,
                "purpose": "CONFIRMATORY",
                "snapshot_id": label,
                "note": "Explicit confirmatory purpose; ordinary development guards do not apply.",
            }
        if start_ts is None or end_ts is None:
            raise ReservationError(
                f"Cannot verify reservation boundary for {label}: missing range metadata"
            )
        start = datetime.fromtimestamp(int(start_ts), UTC)
        end = datetime.fromtimestamp(int(end_ts), UTC)
        if end < start:
            raise ReservationError(f"Invalid reversed range for {label}")
        conflicts = [r for r in self.overlapping(start, end) if r.purpose == "CONFIRMATORY"]
        if conflicts:
            ids = ", ".join(r.id for r in conflicts)
            raise ReservationError(
                f"{label} overlaps reserved confirmatory interval(s) {ids}. "
                "Use a separately frozen confirmatory snapshot and the audited "
                "confirmatory-evaluation path only; ordinary development, training, "
                "calibration, model selection and feature optimization are blocked."
            )
        return {
            "allowed": True,
            "purpose": "DEVELOPMENT",
            "snapshot_id": label,
            "overlaps": [r.to_dict() for r in self.overlapping(start, end)],
        }


def reservation_path(root: Path, path: Path | None = None) -> Path:
    return (
        (root / path)
        if path is not None and not path.is_absolute()
        else (path or root / DEFAULT_RESERVATION_PATH)
    )


def ensure_reservation_file(root: Path, path: Path | None = None) -> Path:
    """Create the documented reservation file only when it is absent."""
    target = reservation_path(root, path)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{datetime.now(UTC).timestamp():.0f}.tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(_default_document(), stream, indent=2, sort_keys=True)
        stream.flush()
    temp.replace(target)
    return target


def load_reservations(
    root: Path, path: Path | None = None, *, create_if_missing: bool = True
) -> ReservationManifest:
    """Load reservation metadata, creating the documented file once when missing."""
    target = reservation_path(root, path)
    if not target.exists():
        if not create_if_missing:
            raise FileNotFoundError(f"Reservation file not found: {target}")
        ensure_reservation_file(root, path)
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid reservation file {target}: {type(exc).__name__}") from exc
    if not isinstance(document, dict):
        raise ValueError("Reservation file must contain an object")
    return ReservationManifest(document)


def r2_capacity_summary() -> dict[str, int]:
    """Compute exact market-open M1 bar capacity for R2 and the Nov 30 uncovered gap."""
    from iqoption_research.market_data.sessions import EURUSD_FOREX_SCHEDULE

    r2_s = int(_parse_utc(R2_START).timestamp())
    r2_e = int(_parse_utc(R2_END).timestamp()) + 60
    r2_open = sum(
        1
        for ts in range(r2_s, r2_e, 60)
        if EURUSD_FOREX_SCHEDULE.is_market_open(datetime.fromtimestamp(ts, UTC))
    )
    u_s = int(_parse_utc(UNCOVERED_START).timestamp())
    u_e = int(_parse_utc(UNCOVERED_END).timestamp())
    u_open = sum(
        1
        for ts in range(u_s, u_e, 60)
        if EURUSD_FOREX_SCHEDULE.is_market_open(datetime.fromtimestamp(ts, UTC))
    )
    return {
        "r2_max_attainable_m1": r2_open,
        "nov30_uncovered_m1": u_open,
        "overall_objective_min": 20000,
        "overall_objective_max": 30000,
    }


def assert_development_snapshot_allowed(
    root: Path,
    *,
    from_ts: int | None,
    to_ts: int | None,
    purpose: str = "DEVELOPMENT",
    snapshot_id: str | None = None,
    reservation_file: Path | None = None,
) -> dict[str, Any]:
    """Service-boundary helper for dataset preparation and experiment startup."""
    manifest = load_reservations(root, reservation_file)
    return manifest.assert_development_allowed(
        from_ts, to_ts, purpose=purpose, snapshot_id=snapshot_id
    )
