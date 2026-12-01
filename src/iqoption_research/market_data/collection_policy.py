"""Explicitly selected collection-duration policies.

The frozen Phase 38 policy remains the default.  The continuous policy is a
separate, explicitly authorized read-only mode; it never weakens or rewrites the
legacy limits.  No module here opens a broker connection or stores credentials.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from datetime import UTC, datetime
from typing import Any, Final

LEGACY_DURATIONS: Final[tuple[int, ...]] = (15, 30, 60, 120)
CONTINUOUS_DURATIONS: Final[tuple[int, ...]] = (30, 60, 120, 240, 480, 720, 1440)


@dataclass(frozen=True, slots=True)
class CollectionPolicy:
    """Declares which durations and lifecycle behaviours are authorized."""

    name: str
    durations: tuple[int, ...]
    _: KW_ONLY
    allow_until_stopped: bool = False
    requires_explicit_authorization: bool = False
    allows_bounded_reconnect: bool = False
    allows_automatic_relogin: bool = False
    description: str = ""

    def validate(self, minutes: int, *, until_stopped: bool = False) -> None:
        """Validate a requested duration without performing any I/O."""
        if until_stopped:
            if not self.allow_until_stopped:
                raise ValueError(
                    f"{self.name} does not authorize until-manually-stopped collection"
                )
            return
        if type(minutes) is not int or minutes not in self.durations:
            options = ", ".join(f"{value}m" for value in self.durations)
            raise ValueError(f"{self.name} duration must be one of: {options}")

    def choices(self) -> tuple[str, ...]:
        """Return UI-facing duration labels."""
        values = tuple(f"{value} min" for value in self.durations)
        return (*values, "Until manually stopped") if self.allow_until_stopped else values

    def parse_choice(self, choice: str) -> tuple[int | None, bool]:
        """Parse a UI choice into ``(minutes, until_stopped)``."""
        if choice == "Until manually stopped":
            self.validate(0, until_stopped=True)
            return None, True
        try:
            minutes = int(str(choice).split()[0])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid collection duration: {choice}") from exc
        self.validate(minutes)
        return minutes, False

    def authorization_record(
        self,
        *,
        operator: str,
        account_id: str,
        symbol: str = "EURUSD",
        timeframe_seconds: int = 60,
        minutes: int | None = None,
        until_stopped: bool = False,
        target_eligible_candles: int | None = None,
        allow_reconnect: bool = False,
    ) -> dict[str, Any]:
        """Create a durable, secret-free authorization record."""
        if until_stopped:
            self.validate(0, until_stopped=True)
        else:
            self.validate(int(minutes or 0))
        if target_eligible_candles is not None and (
            type(target_eligible_candles) is not int or target_eligible_candles <= 0
        ):
            raise ValueError("Eligible-candle target must be a positive integer")
        return {
            "schema_version": 1,
            "authorized_at_utc": datetime.now(UTC).isoformat(),
            "operator": operator,
            "policy": self.name,
            "account_id": account_id,
            "symbol": symbol,
            "timeframe_seconds": timeframe_seconds,
            "authorized_minutes": None if until_stopped else minutes,
            "until_manually_stopped": until_stopped,
            "eligible_candle_target": target_eligible_candles,
            "read_only": True,
            "execution_authority": "NONE",
            "reconnect_authorized": bool(allow_reconnect and self.allows_bounded_reconnect),
            "automatic_relogin_authorized": False,
            "no_auto_restart_after_manual_stop": True,
        }


LEGACY_POLICY: Final[CollectionPolicy] = CollectionPolicy(
    name="LEGACY_PHASE38",
    durations=LEGACY_DURATIONS,
    description="Frozen bounded collection behaviour: 15, 30, 60 or 120 minutes.",
)

CONTINUOUS_POLICY: Final[CollectionPolicy] = CollectionPolicy(
    name="CONTINUOUS_READ_ONLY",
    durations=CONTINUOUS_DURATIONS,
    allow_until_stopped=True,
    requires_explicit_authorization=True,
    allows_bounded_reconnect=True,
    allows_automatic_relogin=False,
    description=(
        "Separately authorized, read-only continuous collection. Bounded transport "
        "reconnect may be authorized; automatic relogin and restart after manual stop "
        "are never authorized by this policy."
    ),
)

POLICIES: Final[dict[str, CollectionPolicy]] = {
    "legacy": LEGACY_POLICY,
    "continuous": CONTINUOUS_POLICY,
}


def get_policy(name: str) -> CollectionPolicy:
    """Resolve a policy by its CLI key or policy name."""
    key = str(name).strip().lower()
    if key in POLICIES:
        return POLICIES[key]
    for policy in POLICIES.values():
        if policy.name.lower() == key:
            return policy
    raise ValueError(f"Unknown collection policy: {name}")
