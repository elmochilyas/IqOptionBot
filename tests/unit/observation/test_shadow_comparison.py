"""Passive comparison tests: honest evidence and fail-closed temporal alignment."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from iqoption_research.desktop_observation.contracts import (
    AccountMode,
    DesktopObservationSnapshot,
    ExpirationKind,
    ExpirationObservation,
    InstrumentClass,
    OtcStatus,
    PaperDecisionSnapshot,
    PaperDirection,
    PayoutStatus,
    RecognitionStatus,
    SafetyStatus,
)
from iqoption_research.desktop_observation.shadow import ShadowEvaluator

pytestmark = pytest.mark.unit

_EVALUATOR = ShadowEvaluator()


def _observation(**overrides: object) -> DesktopObservationSnapshot:
    captured = 1_800_000_000.0
    values = {
        "snapshot_id": "obs_test",
        "captured_at_utc": datetime.fromtimestamp(captured, tz=UTC).isoformat(),
        "captured_at_epoch": captured,
        "evidence_class": "GENUINE_WINDOWS_OBSERVATION",
        "is_genuine_observation": True,
        "app_available": True,
        "identity_ok": True,
        "window_title": "IQ Option",
        "window_class": "IQ_OPTION",
        "pid": 42,
        "executable_name": "IQ Option.exe",
        "account_mode": AccountMode.DEMO,
        "balance": 10000.0,
        "asset": "EURUSD",
        "instrument_family": None,
        "instrument_class": InstrumentClass.BINARY,
        "otc_status": OtcStatus.NON_OTC,
        "observed_direction": PaperDirection.UP,
        "investment_amount": 100.0,
        "expiration": ExpirationObservation(
            ExpirationKind.RELATIVE_DURATION, "1:00", duration_seconds=60.0
        ),
        "observed_payout_pct": 85.0,
        "calculated_payout_pct": 85.0,
        "payout_status": PayoutStatus.OK,
        "recognition_status": RecognitionStatus.OK,
        "safety_status": SafetyStatus.SAFE,
        "readiness": "OBSERVATION_READY",
        "foreground_ok": True,
        "focus_status": "FOREGROUND",
        "stop_file_present": False,
        "warnings": (),
    }
    values.update(overrides)
    return DesktopObservationSnapshot(**values)  # type: ignore[arg-type]


def _decision(**overrides: object) -> PaperDecisionSnapshot:
    values = {
        "decision_id": "dec_test",
        "decision_ts_epoch": 1_800_000_000.5,
        "decision_ts_utc": datetime.fromtimestamp(1_800_000_000.5, tz=UTC).isoformat(),
        "symbol": "EURUSD",
        "intended_direction": PaperDirection.UP,
        "stake": 100.0,
        "payout_rate": 0.85,
        "horizon_bars": 1,
        "relative_expiration_seconds": 60.0,
        "absolute_expiration_ts": None,
        "instrument_class": InstrumentClass.BINARY,
        "otc_status": OtcStatus.NON_OTC,
        "risk_status": "PERMITTED",
        "order_id": "order_test",
        "source": "unit_test",
    }
    values.update(overrides)
    return PaperDecisionSnapshot(**values)  # type: ignore[arg-type]


def test_full_genuine_evidence_can_match() -> None:
    comparison = _EVALUATOR.compare(_decision(), _observation())
    assert comparison.status.value == "MATCH"
    assert comparison.field_results["temporal_alignment"] == "MATCH"
    assert "not order execution" in comparison.honesty_note


def test_unknown_selected_direction_never_matches() -> None:
    observation = _observation(observed_direction=PaperDirection.ABSTAIN)
    comparison = _EVALUATOR.compare(_decision(), observation)
    assert comparison.status.value == "AMBIGUOUS"
    assert comparison.field_results["direction"] == "UNKNOWN"


def test_compatible_setup_is_not_full_decision_verification() -> None:
    comparison = _EVALUATOR.compare(
        _decision(), _observation(observed_direction=PaperDirection.ABSTAIN)
    )
    setup_fields = {
        key: value for key, value in comparison.field_results.items() if key != "direction"
    }
    assert set(setup_fields.values()) == {"MATCH"}
    assert comparison.status.value == "AMBIGUOUS"
    assert "not order execution" in comparison.honesty_note
    assert "broker routing" in comparison.honesty_note


def test_synthetic_stale_and_future_evidence_are_rejected() -> None:
    synthetic = _EVALUATOR.compare(
        _decision(), _observation(is_genuine_observation=False, evidence_class="SYNTHETIC")
    )
    stale = _EVALUATOR.compare(_decision(), _observation(captured_at_epoch=1_799_999_980.0))
    future = _EVALUATOR.compare(_decision(), _observation(captured_at_epoch=1_800_000_010.0))
    assert synthetic.status.value == "REJECTED"
    assert stale.status.value == "REJECTED"
    assert future.status.value == "REJECTED"


def test_product_family_otc_and_expiration_conflicts_are_rejected_or_mismatched() -> None:
    digital = _EVALUATOR.compare(
        _decision(), _observation(instrument_class=InstrumentClass.DIGITAL)
    )
    otc = _EVALUATOR.compare(_decision(), _observation(otc_status=OtcStatus.OTC))
    absolute = _EVALUATOR.compare(
        _decision(),
        _observation(
            expiration=ExpirationObservation(
                ExpirationKind.ABSOLUTE_TIMESTAMP,
                "2026-11-29T12:00:00Z",
                absolute_ts=1_800_000_060.0,
            )
        ),
    )
    payout_conflict = _EVALUATOR.compare(
        _decision(), _observation(payout_status=PayoutStatus.CONFLICT)
    )
    assert digital.status.value == "MISMATCH"
    assert otc.status.value == "MISMATCH"
    assert absolute.status.value == "REJECTED"
    assert payout_conflict.status.value == "REJECTED"
    assert absolute.field_results["expiration"] == "INCOMPATIBLE"


@pytest.mark.parametrize(
    "overrides",
    [
        {"account_mode": AccountMode.REAL},
        {"foreground_ok": False},
        {"investment_amount": float("nan")},
        {"captured_at_epoch": float("nan")},
    ],
)
def test_conflicting_or_nonfinite_evidence_never_matches(overrides):
    assert _EVALUATOR.compare(_decision(), _observation(**overrides)).status.value == "REJECTED"


def test_risk_denied_decision_never_matches():
    assert (
        _EVALUATOR.compare(_decision(risk_status="DENIED"), _observation()).status.value
        == "REJECTED"
    )
