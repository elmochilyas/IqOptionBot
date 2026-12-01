"""Passive field-level shadow comparison of PAPER decisions and UI observations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

from iqoption_research.desktop_observation.contracts import (
    UI_STATE_DISCLAIMER,
    AccountMode,
    DesktopObservationSnapshot,
    ExpirationKind,
    OtcStatus,
    PaperDecisionSnapshot,
    RecognitionStatus,
    SafetyStatus,
    ShadowComparison,
    ShadowComparisonStatus,
    new_id,
    normalize_asset_symbol,
)

MATCH = "MATCH"
MISMATCH = "MISMATCH"
UNKNOWN = "UNKNOWN"
INCOMPATIBLE = "INCOMPATIBLE"
NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True, slots=True)
class ShadowEvaluator:
    """Compare normalized records without ever implying broker execution.

    ``MATCH`` requires genuine, fresh, identity-verified, safe evidence and
    agreement on every essential field.  Missing evidence yields ``AMBIGUOUS``;
    contradictory or temporally invalid evidence yields ``REJECTED``.
    """

    max_observation_age_seconds: float = 10.0
    max_observation_future_seconds: float = 2.0
    payout_tolerance_pct: float = 1.0
    money_tolerance: float = 0.01
    expiration_tolerance_seconds: float = 2.0

    def compare(
        self,
        decision: PaperDecisionSnapshot,
        observation: DesktopObservationSnapshot,
    ) -> ShadowComparison:
        reasons: list[str] = []
        fields: dict[str, str] = {}
        hard_reject = False

        if not observation.is_genuine_observation:
            reasons.append("observation is not a genuine Windows capture")
            hard_reject = True
        if not observation.app_available or not observation.identity_ok:
            reasons.append("application identity was not verified")
            hard_reject = True
        if observation.recognition_status is not RecognitionStatus.OK:
            reasons.append(f"recognition status is {observation.recognition_status.value}, not OK")
            hard_reject = True
        if observation.safety_status is not SafetyStatus.SAFE:
            reasons.append(f"safety status is {observation.safety_status.value}, not SAFE")
            hard_reject = True
        if observation.stop_file_present:
            reasons.append("operator stop file was present")
            hard_reject = True
        if observation.account_mode is AccountMode.UNKNOWN:
            reasons.append("visible account mode is UNKNOWN")
            hard_reject = True

        fields["account"] = MATCH if observation.account_mode is AccountMode.DEMO else MISMATCH
        if observation.account_mode is not AccountMode.DEMO or not observation.foreground_ok:
            reasons.append("DEMO foreground observation required")
            hard_reject = True
        if decision.risk_status != "PERMITTED":
            reasons.append("PAPER risk did not permit an order")
            hard_reject = True
        numbers = (
            decision.decision_ts_epoch,
            observation.captured_at_epoch,
            decision.stake,
            observation.investment_amount,
            decision.payout_rate,
            observation.observed_payout_pct,
            observation.calculated_payout_pct,
            decision.relative_expiration_seconds,
            decision.absolute_expiration_ts,
            observation.expiration.duration_seconds,
            observation.expiration.absolute_ts,
        )
        if any(value is not None and not math.isfinite(value) for value in numbers):
            reasons.append("non-finite numeric evidence")
            hard_reject = True

        age = decision.decision_ts_epoch - observation.captured_at_epoch
        temporal_ok = (
            -self.max_observation_future_seconds <= age <= self.max_observation_age_seconds
        )
        if age > self.max_observation_age_seconds:
            reasons.append(f"observation is stale by {age:.3f}s")
            hard_reject = True
        elif age < -self.max_observation_future_seconds:
            reasons.append(f"observation is future-dated by {-age:.3f}s")
            hard_reject = True
        fields["temporal_alignment"] = MATCH if temporal_ok else MISMATCH

        if decision.otc_status is OtcStatus.UNKNOWN:
            reasons.append("decision OTC status is UNKNOWN")
        if observation.otc_status is OtcStatus.UNKNOWN:
            reasons.append("observed OTC status is UNKNOWN")

        fields["asset"] = self._compare_asset(decision, observation, reasons)
        fields["instrument_class"] = self._compare_enum(
            "instrument class",
            decision.instrument_class.value,
            observation.instrument_class.value,
            reasons,
        )
        fields["otc_status"] = self._compare_enum(
            "OTC status",
            decision.otc_status.value,
            observation.otc_status.value,
            reasons,
        )
        fields["direction"] = self._compare_enum(
            "direction",
            decision.intended_direction.value,
            observation.observed_direction.value,
            reasons,
        )
        fields["stake"] = self._compare_number(
            "stake",
            decision.stake,
            observation.investment_amount,
            self.money_tolerance,
            reasons,
        )
        fields["payout"] = self._compare_payout(decision, observation, reasons)
        if observation.payout_status.value == "CONFLICT":
            reasons.append("observed payout conflicts with calculated payout")
            hard_reject = True
        fields["expiration"] = self._compare_expiration(decision, observation, reasons)

        if hard_reject or any(value == INCOMPATIBLE for value in fields.values()):
            status = ShadowComparisonStatus.REJECTED
        elif any(value == MISMATCH for value in fields.values()):
            status = ShadowComparisonStatus.MISMATCH
        elif any(value in {UNKNOWN, INCOMPATIBLE} for value in fields.values()):
            status = ShadowComparisonStatus.AMBIGUOUS
        else:
            status = ShadowComparisonStatus.MATCH

        return ShadowComparison(
            comparison_id=new_id("shadow_cmp"),
            created_at_utc=datetime.now(UTC).isoformat(),
            decision_id=decision.decision_id,
            observation_snapshot_id=(
                observation.snapshot_id if observation.is_genuine_observation else None
            ),
            status=status,
            field_results=fields,
            reasons=tuple(reasons),
            evidence_class=observation.evidence_class,
            honesty_note=UI_STATE_DISCLAIMER,
        )

    def _compare_asset(
        self,
        decision: PaperDecisionSnapshot,
        observation: DesktopObservationSnapshot,
        reasons: list[str],
    ) -> str:
        left = normalize_asset_symbol(decision.symbol)
        right = normalize_asset_symbol(observation.asset)
        if left is None or right is None:
            reasons.append("asset symbol could not be normalized")
            return UNKNOWN
        if left != right:
            reasons.append(f"asset mismatch: decision={left} observed={right}")
            return MISMATCH
        return MATCH

    @staticmethod
    def _compare_enum(
        label: str,
        left: str,
        right: str,
        reasons: list[str],
    ) -> str:
        if left == "UNKNOWN" or right == "UNKNOWN" or left == "ABSTAIN" or right == "ABSTAIN":
            reasons.append(f"{label} is UNKNOWN or ABSTAIN")
            return UNKNOWN
        if left != right:
            reasons.append(f"{label} mismatch: decision={left} observed={right}")
            return MISMATCH
        return MATCH

    @staticmethod
    def _compare_number(
        label: str,
        left: float | None,
        right: float | None,
        tolerance: float,
        reasons: list[str],
    ) -> str:
        if left is None or right is None:
            reasons.append(f"{label} evidence is missing")
            return UNKNOWN
        if abs(left - right) > tolerance:
            reasons.append(f"{label} mismatch: decision={left} observed={right}")
            return MISMATCH
        return MATCH

    def _compare_payout(
        self,
        decision: PaperDecisionSnapshot,
        observation: DesktopObservationSnapshot,
        reasons: list[str],
    ) -> str:
        if decision.payout_rate is None or observation.observed_payout_pct is None:
            reasons.append("payout evidence is missing")
            return UNKNOWN
        expected_pct = decision.payout_rate * 100.0
        if abs(expected_pct - observation.observed_payout_pct) > self.payout_tolerance_pct:
            reasons.append(
                f"payout mismatch: decision={expected_pct:.2f}% "
                f"observed={observation.observed_payout_pct:.2f}%"
            )
            return MISMATCH
        return MATCH

    def _compare_expiration(
        self,
        decision: PaperDecisionSnapshot,
        observation: DesktopObservationSnapshot,
        reasons: list[str],
    ) -> str:
        if decision.relative_expiration_seconds is not None:
            if observation.expiration.kind is not ExpirationKind.RELATIVE_DURATION:
                reasons.append(
                    "expiration representations are incompatible: decision=RELATIVE_DURATION "
                    f"observed={observation.expiration.kind.value}"
                )
                return INCOMPATIBLE
            return self._compare_number(
                "relative expiration",
                decision.relative_expiration_seconds,
                observation.expiration.duration_seconds,
                self.expiration_tolerance_seconds,
                reasons,
            )
        if decision.absolute_expiration_ts is not None:
            if observation.expiration.kind is not ExpirationKind.ABSOLUTE_TIMESTAMP:
                reasons.append(
                    "expiration representations are incompatible: decision=ABSOLUTE_TIMESTAMP "
                    f"observed={observation.expiration.kind.value}"
                )
                return INCOMPATIBLE
            return self._compare_number(
                "absolute expiration",
                decision.absolute_expiration_ts,
                observation.expiration.absolute_ts,
                self.expiration_tolerance_seconds,
                reasons,
            )
        reasons.append("decision expiration is missing")
        return UNKNOWN
