"""Offline contract tests for instrument, expiration, and payout normalization."""

from __future__ import annotations

import pytest

from iqoption_research.desktop_observation.calibration import (
    CalibrationError,
    field_rect,
    layout_matches,
    load_calibration,
)
from iqoption_research.desktop_observation.contracts import (
    ExpirationKind,
    InstrumentClass,
    OtcStatus,
    normalize_asset_symbol,
    parse_expiration,
    parse_instrument_class,
    parse_money,
    parse_otc_status,
    parse_payout_percent,
)

pytestmark = pytest.mark.unit


def test_otc_is_separate_from_asset_and_product_family() -> None:
    assert normalize_asset_symbol("EURUSD") == "EURUSD"
    assert normalize_asset_symbol("EUR/USD OTC") == "EURUSD"
    assert normalize_asset_symbol("EURUSD_OTC") == "EURUSD"
    assert parse_otc_status("EURUSD", explicit=False) is OtcStatus.NON_OTC
    assert parse_otc_status("EURUSD OTC") is OtcStatus.OTC
    assert parse_otc_status("EURUSD") is OtcStatus.UNKNOWN
    assert parse_instrument_class("OTC") is InstrumentClass.UNKNOWN
    assert parse_instrument_class("BLITZ") is InstrumentClass.BLITZ
    assert parse_instrument_class("DIGITAL") is InstrumentClass.DIGITAL
    assert parse_instrument_class("FOREX") is InstrumentClass.FOREX_CFD
    assert parse_instrument_class("Binary") is InstrumentClass.BINARY


def test_relative_duration_is_never_an_absolute_expiration() -> None:
    relative = parse_expiration("1:30")
    absolute = parse_expiration("2026-11-29T12:00:00Z")
    assert relative.kind is ExpirationKind.RELATIVE_DURATION
    assert relative.duration_seconds == 90.0
    assert relative.absolute_ts is None
    assert absolute.kind is ExpirationKind.ABSOLUTE_TIMESTAMP
    assert absolute.absolute_ts is not None
    assert absolute.duration_seconds is None
    assert parse_expiration("nonsense").kind is ExpirationKind.UNKNOWN


def test_money_and_payout_parsing_fails_closed_on_ambiguity() -> None:
    assert parse_money("1,234.56") == 1234.56
    assert parse_money("1.09646") is None
    assert parse_money("$100") == 100.0
    assert parse_payout_percent("+85%") == 85.0
    assert parse_payout_percent("+092") == 92.0
    assert parse_payout_percent("unknown") is None


def test_sanitized_calibration_is_layout_specific_and_contains_no_secrets() -> None:
    calibration = load_calibration()
    assert layout_matches(calibration, image_size=(1920, 991), dpi=120)
    assert not layout_matches(calibration, image_size=(1280, 720), dpi=120)
    assert field_rect(calibration, "selected_asset") == (160, 109, 144, 28)
    serialized = str(calibration).lower()
    assert "password" not in serialized
    assert "email" not in serialized
    assert "account_id" not in serialized


def test_invalid_calibration_is_rejected(tmp_path) -> None:
    path = tmp_path / "calibration.json"
    path.write_text('{"schema_version": 2}', encoding="utf-8")
    with pytest.raises(CalibrationError):
        load_calibration(path)
