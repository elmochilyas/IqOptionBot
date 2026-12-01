"""Fail-closed loading of sanitized, layout-specific observation calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CALIBRATION_PATH = Path(__file__).with_name("calibration.json")
REQUIRED_FIELDS = (
    "investment_amount",
    "expiration",
    "payout_percentage",
    "potential_profit",
    "balance",
    "selected_asset",
    "instrument_family",
)


class CalibrationError(ValueError):
    """Raised when the sanitized calibration cannot be trusted."""


def load_calibration(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the sanitized calibration template.

    Validation is intentionally strict: a mismatched or incomplete template is an
    error rather than a reason to guess field locations.
    """
    target = path or CALIBRATION_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError("calibration unavailable or invalid") from exc
    if not isinstance(payload, dict):
        raise CalibrationError("calibration root must be an object")
    if payload.get("schema_version") != 1:
        raise CalibrationError("unsupported calibration schema")
    window_size = payload.get("window_size")
    if (
        not isinstance(window_size, list)
        or len(window_size) != 2
        or any(not isinstance(v, int) or v <= 0 for v in window_size)
    ):
        raise CalibrationError("calibration window_size is invalid")
    dpi = payload.get("dpi")
    if not isinstance(dpi, int) or dpi <= 0:
        raise CalibrationError("calibration dpi is invalid")
    fields = payload.get("fields")
    if not isinstance(fields, dict):
        raise CalibrationError("calibration fields object is missing")
    for name in REQUIRED_FIELDS:
        rect = fields.get(name)
        if (
            not isinstance(rect, list)
            or len(rect) != 4
            or any(not isinstance(v, int) or v < 0 for v in rect)
            or rect[2] <= 0
            or rect[3] <= 0
            or rect[0] + rect[2] > window_size[0]
            or rect[1] + rect[3] > window_size[1]
        ):
            raise CalibrationError(f"calibration field '{name}' is invalid")
    return payload


def layout_matches(
    calibration: dict[str, Any],
    *,
    image_size: tuple[int, int],
    dpi: int,
) -> bool:
    """Require an exact physical match; never scale or guess a different layout."""
    return tuple(calibration.get("window_size") or ()) == tuple(image_size) and int(
        calibration.get("dpi") or 0
    ) == int(dpi)


def field_rect(calibration: dict[str, Any], name: str) -> tuple[int, int, int, int]:
    """Return one validated field rectangle in client-image pixels."""
    rect = (calibration.get("fields") or {}).get(name)
    if not isinstance(rect, list) or len(rect) != 4:
        raise CalibrationError(f"calibration field '{name}' is missing")
    x, y, width, height = (int(value) for value in rect)
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise CalibrationError(f"calibration field '{name}' is invalid")
    return x, y, width, height
