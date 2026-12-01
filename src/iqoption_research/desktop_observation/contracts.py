"""Immutable contracts for read-only IQ Option desktop observation.

This module is intentionally dependency-free: Windows capture, OCR, Tk and broker
modules are never imported here.  All evidence is explicitly labelled so a UI
state agreement can never be presented as broker-side order execution evidence.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class AccountMode(StrEnum):
    DEMO = "DEMO"
    REAL = "REAL"
    UNKNOWN = "UNKNOWN"


class RecognitionStatus(StrEnum):
    OK = "OK"
    UNKNOWN = "UNKNOWN"
    AMBIGUOUS = "AMBIGUOUS"
    STALE = "STALE"
    UNAVAILABLE = "UNAVAILABLE"
    LAYOUT_MISMATCH = "LAYOUT_MISMATCH"
    OBSCURED = "OBSCURED"


class SafetyStatus(StrEnum):
    SAFE = "SAFE"
    WARNING = "WARNING"
    REJECTED = "REJECTED"


class InstrumentClass(StrEnum):
    BINARY = "BINARY"
    DIGITAL = "DIGITAL"
    FOREX_CFD = "FOREX_CFD"
    BLITZ = "BLITZ"
    TURBO = "TURBO"
    UNKNOWN = "UNKNOWN"


class OtcStatus(StrEnum):
    OTC = "OTC"
    NON_OTC = "NON_OTC"
    UNKNOWN = "UNKNOWN"


class ExpirationKind(StrEnum):
    RELATIVE_DURATION = "RELATIVE_DURATION"
    ABSOLUTE_TIMESTAMP = "ABSOLUTE_TIMESTAMP"
    UNKNOWN = "UNKNOWN"


class PayoutStatus(StrEnum):
    OK = "OK"
    CONFLICT = "CONFLICT"
    UNKNOWN = "UNKNOWN"


class PaperDirection(StrEnum):
    UP = "UP"
    DOWN = "DOWN"
    ABSTAIN = "ABSTAIN"


class ShadowComparisonStatus(StrEnum):
    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    AMBIGUOUS = "AMBIGUOUS"
    REJECTED = "REJECTED"


UI_STATE_DISCLAIMER = (
    "Visible UI state only. A MATCH is not order execution, broker routing, "
    "wallet isolation or verified contract settlement."
)


def normalize_text(value: str | None) -> str:
    """ASCII-fold and uppercase text for tolerant, credential-free matching."""
    if not value:
        return ""
    folded = unicodedata.normalize("NFKD", value)
    return folded.encode("ascii", "ignore").decode("ascii").upper().strip()


def normalize_asset_symbol(value: str | None) -> str | None:
    """Return a canonical base symbol without treating OTC as an asset class."""
    text = normalize_text(value).replace(" ", "")
    if len(text) > 6 and text.endswith("OTC"):
        text = text[:-3]
    match = re.search(r"([A-Z]{3})(?:[/\\|I1-])([A-Z]{3})", text)
    if not match:
        compact = re.sub(r"[^A-Z]", "", text)
        match = re.fullmatch(r"([A-Z]{3})([A-Z]{3})", compact)
        if not match:
            return None
    return f"{match.group(1)}{match.group(2)}"


def parse_otc_status(value: str | None, *, explicit: bool | None = None) -> OtcStatus:
    """Normalize availability separately from instrument product family.

    ``explicit`` is used for engine symbols: a normalized symbol with an ``OTC``
    suffix is OTC, while a canonical pair symbol is explicitly non-OTC.  For
    free-form OCR text, absence of an OTC marker is not sufficient evidence.
    """
    if explicit is True:
        return OtcStatus.OTC
    if explicit is False:
        return OtcStatus.NON_OTC
    text = normalize_text(value)
    if "NONOTC" in text or "REGULAR" in text:
        return OtcStatus.NON_OTC
    if "OTC" in text:
        return OtcStatus.OTC
    return OtcStatus.UNKNOWN


def parse_instrument_class(value: str | None) -> InstrumentClass:
    """Normalize product family without merging distinct contract families."""
    text = normalize_text(value)
    if "BLITZ" in text:
        return InstrumentClass.BLITZ
    if "DIGITAL" in text:
        return InstrumentClass.DIGITAL
    if "FOREX" in text or "CFD" in text:
        return InstrumentClass.FOREX_CFD
    if "TURBO" in text:
        return InstrumentClass.TURBO
    if "BINARY" in text:
        return InstrumentClass.BINARY
    return InstrumentClass.UNKNOWN


def instrument_class_from_product_type(value: str | None) -> InstrumentClass:
    """Map an execution ProductType value without inventing new product types."""
    text = normalize_text(value)
    if text == "BINARY":
        return InstrumentClass.BINARY
    if text == "DIGITAL":
        return InstrumentClass.DIGITAL
    if text == "FOREX":
        return InstrumentClass.FOREX_CFD
    return InstrumentClass.UNKNOWN


def direction_from_signal_value(value: str | None) -> PaperDirection:
    """Map legacy SignalDirection values into shadow vocabulary."""
    text = normalize_text(value)
    if text in {"CALL", "UP", "BUY"}:
        return PaperDirection.UP
    if text in {"PUT", "DOWN", "SELL"}:
        return PaperDirection.DOWN
    return PaperDirection.ABSTAIN


def parse_payout_percent(value: str | None) -> float | None:
    """Parse a visible payout such as '+92%' into percentage points."""
    if not value:
        return None
    text = normalize_text(value).replace(" ", "").replace("0/0", "%")
    match = re.fullmatch(r"([+\-])?(\d{1,3})%?", text)
    if not match:
        return None
    pct = int(match.group(2))
    if match.group(1) == "-":
        pct = -pct
    if pct > 100 and text.startswith("0"):
        pct = int(str(pct)[-2:])
    if -100 <= pct <= 100:
        return float(pct)
    return None


def parse_money(value: str | None) -> float | None:
    """Parse an observed balance/investment amount without truncating ambiguity."""
    if not value:
        return None
    text = str(value).replace("$", "").replace("€", "").replace("£", "").strip()
    text = text.removeprefix("+").replace("O", "0").replace("o", "0").replace(" ", "")
    if not re.fullmatch(r"\d[\d.,]*", text):
        return None
    if "," in text and "." in text:
        if not re.fullmatch(r"\d{1,3}(?:,\d{3})+\.\d{2}", text):
            return None
        normalized = text.replace(",", "")
    elif "," in text:
        if re.fullmatch(r"\d+\.\d{2}", text.replace(",", ".")):
            normalized = text.replace(",", ".")
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", text):
            normalized = text.replace(",", "")
        else:
            return None
    elif "." in text:
        if re.fullmatch(r"\d+\.\d{2}", text):
            normalized = text
        elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
            normalized = text.replace(".", "")
        else:
            return None
    else:
        normalized = text
    if not re.fullmatch(r"\d+(?:\.\d{2})?", normalized):
        return None
    try:
        return float(normalized)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class ExpirationObservation:
    """A visibly observed expiration, kept distinct by temporal representation."""

    kind: ExpirationKind
    raw: str
    duration_seconds: float | None = None
    absolute_ts: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "raw": self.raw,
            "duration_seconds": self.duration_seconds,
            "absolute_ts": self.absolute_ts,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExpirationObservation:
        return cls(
            kind=ExpirationKind(str(payload.get("kind", ExpirationKind.UNKNOWN.value))),
            raw=str(payload.get("raw") or ""),
            duration_seconds=(
                float(payload["duration_seconds"])
                if payload.get("duration_seconds") is not None
                else None
            ),
            absolute_ts=float(payload["absolute_ts"])
            if payload.get("absolute_ts") is not None
            else None,
        )


def parse_expiration(value: str | None) -> ExpirationObservation:
    """Parse relative durations and absolute timestamps without conflation."""
    raw = str(value or "")
    text = normalize_text(value)
    if not text:
        return ExpirationObservation(ExpirationKind.UNKNOWN, raw)

    iso_candidate = str(value).strip().replace("Z", "+00:00")
    if re.match(r"^\d{4}-\d{2}-\d{2}[T ]", iso_candidate):
        try:
            parsed = datetime.fromisoformat(iso_candidate)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return ExpirationObservation(
                ExpirationKind.ABSOLUTE_TIMESTAMP, raw, absolute_ts=parsed.timestamp()
            )
        except ValueError:
            return ExpirationObservation(
                ExpirationKind.UNKNOWN,
                raw,
            )

    epoch_match = re.fullmatch(r"(\d{10,13})(?:\.(\d+))?", text)
    if epoch_match:
        try:
            return ExpirationObservation(
                ExpirationKind.ABSOLUTE_TIMESTAMP,
                raw,
                absolute_ts=float(value),  # type: ignore[arg-type]
            )
        except (TypeError, ValueError):
            return ExpirationObservation(ExpirationKind.UNKNOWN, raw)

    clock_match = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", text)
    if clock_match:
        if clock_match.group(3) is None:
            # IQ Option displays short binary expiries as MM:SS, never HH:MM.
            minutes = int(clock_match.group(1))
            seconds = int(clock_match.group(2))
            hours = 0
        else:
            hours = int(clock_match.group(1))
            minutes = int(clock_match.group(2))
            seconds = int(clock_match.group(3))
        if minutes > 59 or seconds > 59:
            return ExpirationObservation(ExpirationKind.UNKNOWN, raw)
        return ExpirationObservation(
            ExpirationKind.RELATIVE_DURATION,
            raw,
            duration_seconds=float(hours * 3600 + minutes * 60 + seconds),
        )

    unit_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(SECONDS|SECOND|SEC|S|MINUTES|MINUTE|MIN|M|HOURS|HOUR|H|HEURE)\b",
        text,
    )
    if unit_match:
        amount = float(unit_match.group(1))
        unit = unit_match.group(2)
        if unit in {"M", "MIN", "MINUTE", "MINUTES"}:
            amount *= 60.0
        elif unit in {"H", "HOUR", "HOURS", "HEURE"}:
            amount *= 3600.0
        return ExpirationObservation(ExpirationKind.RELATIVE_DURATION, raw, duration_seconds=amount)

    return ExpirationObservation(ExpirationKind.UNKNOWN, raw)


def _enum_value(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


@dataclass(frozen=True, slots=True)
class DesktopObservationSnapshot:
    """One timestamped, read-only observation of the official desktop UI."""

    snapshot_id: str
    captured_at_utc: str
    captured_at_epoch: float
    evidence_class: str
    is_genuine_observation: bool
    app_available: bool
    identity_ok: bool
    window_title: str | None
    window_class: str | None
    pid: int | None
    executable_name: str | None
    account_mode: AccountMode
    balance: float | None
    asset: str | None
    instrument_family: str | None
    instrument_class: InstrumentClass
    otc_status: OtcStatus
    observed_direction: PaperDirection
    investment_amount: float | None
    expiration: ExpirationObservation
    observed_payout_pct: float | None
    calculated_payout_pct: float | None
    payout_status: PayoutStatus
    recognition_status: RecognitionStatus
    safety_status: SafetyStatus
    readiness: str
    foreground_ok: bool
    focus_status: str
    stop_file_present: bool
    non_trading_panel_state: str = "UNKNOWN"
    warnings: tuple[str, ...] = field(default_factory=tuple)
    disclaimer: str = UI_STATE_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "captured_at_utc": self.captured_at_utc,
            "captured_at_epoch": self.captured_at_epoch,
            "evidence_class": self.evidence_class,
            "is_genuine_observation": self.is_genuine_observation,
            "app_available": self.app_available,
            "identity_ok": self.identity_ok,
            "window_title": self.window_title,
            "window_class": self.window_class,
            # Process/Machine identifiers are intentionally omitted from the
            # journal; they are used only for in-memory identity verification.
            "account_mode": _enum_value(self.account_mode),
            "balance": self.balance,
            "asset": self.asset,
            "instrument_family": self.instrument_family,
            "instrument_class": _enum_value(self.instrument_class),
            "otc_status": _enum_value(self.otc_status),
            "observed_direction": _enum_value(self.observed_direction),
            "investment_amount": self.investment_amount,
            "expiration": self.expiration.to_dict(),
            "observed_payout_pct": self.observed_payout_pct,
            "calculated_payout_pct": self.calculated_payout_pct,
            "payout_status": _enum_value(self.payout_status),
            "recognition_status": _enum_value(self.recognition_status),
            "safety_status": _enum_value(self.safety_status),
            "readiness": self.readiness,
            "foreground_ok": self.foreground_ok,
            "focus_status": self.focus_status,
            "stop_file_present": self.stop_file_present,
            "non_trading_panel_state": self.non_trading_panel_state,
            "warnings": list(self.warnings),
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DesktopObservationSnapshot:
        expiration_payload = payload.get("expiration") or {}
        return cls(
            snapshot_id=str(payload.get("snapshot_id") or "unknown"),
            captured_at_utc=str(payload.get("captured_at_utc") or ""),
            captured_at_epoch=float(payload.get("captured_at_epoch") or 0.0),
            evidence_class=str(payload.get("evidence_class") or "UNKNOWN"),
            is_genuine_observation=bool(payload.get("is_genuine_observation")),
            app_available=bool(payload.get("app_available")),
            identity_ok=bool(payload.get("identity_ok")),
            window_title=payload.get("window_title"),
            window_class=payload.get("window_class"),
            pid=int(payload["pid"]) if payload.get("pid") is not None else None,
            executable_name=payload.get("executable_name"),
            account_mode=AccountMode(str(payload.get("account_mode", AccountMode.UNKNOWN.value))),
            balance=float(payload["balance"]) if payload.get("balance") is not None else None,
            asset=payload.get("asset"),
            instrument_family=payload.get("instrument_family"),
            instrument_class=InstrumentClass(
                str(payload.get("instrument_class", InstrumentClass.UNKNOWN.value))
            ),
            otc_status=OtcStatus(str(payload.get("otc_status", OtcStatus.UNKNOWN.value))),
            observed_direction=PaperDirection(
                str(payload.get("observed_direction", PaperDirection.ABSTAIN.value))
            ),
            investment_amount=(
                float(payload["investment_amount"])
                if payload.get("investment_amount") is not None
                else None
            ),
            expiration=ExpirationObservation.from_dict(expiration_payload),
            observed_payout_pct=(
                float(payload["observed_payout_pct"])
                if payload.get("observed_payout_pct") is not None
                else None
            ),
            calculated_payout_pct=(
                float(payload["calculated_payout_pct"])
                if payload.get("calculated_payout_pct") is not None
                else None
            ),
            payout_status=PayoutStatus(
                str(payload.get("payout_status", PayoutStatus.UNKNOWN.value))
            ),
            recognition_status=RecognitionStatus(
                str(payload.get("recognition_status", RecognitionStatus.UNAVAILABLE.value))
            ),
            safety_status=SafetyStatus(
                str(payload.get("safety_status", SafetyStatus.REJECTED.value))
            ),
            readiness=str(payload.get("readiness") or "UNAVAILABLE"),
            foreground_ok=bool(payload.get("foreground_ok")),
            focus_status=str(payload.get("focus_status") or "UNKNOWN"),
            stop_file_present=bool(payload.get("stop_file_present")),
            non_trading_panel_state=str(payload.get("non_trading_panel_state", "UNKNOWN")),
            warnings=tuple(str(item) for item in payload.get("warnings", [])),
            disclaimer=str(payload.get("disclaimer") or UI_STATE_DISCLAIMER),
        )


@dataclass(frozen=True, slots=True)
class PaperDecisionSnapshot:
    """A normalized, immutable view of one PAPER decision for shadow validation."""

    decision_id: str
    decision_ts_epoch: float
    decision_ts_utc: str
    symbol: str
    intended_direction: PaperDirection
    stake: float | None
    payout_rate: float | None
    horizon_bars: int | None
    relative_expiration_seconds: float | None
    absolute_expiration_ts: float | None
    instrument_class: InstrumentClass
    otc_status: OtcStatus
    risk_status: str
    order_id: str | None
    source: str
    disclaimer: str = UI_STATE_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "decision_ts_epoch": self.decision_ts_epoch,
            "decision_ts_utc": self.decision_ts_utc,
            "symbol": self.symbol,
            "intended_direction": _enum_value(self.intended_direction),
            "stake": self.stake,
            "payout_rate": self.payout_rate,
            "horizon_bars": self.horizon_bars,
            "relative_expiration_seconds": self.relative_expiration_seconds,
            "absolute_expiration_ts": self.absolute_expiration_ts,
            "instrument_class": _enum_value(self.instrument_class),
            "otc_status": _enum_value(self.otc_status),
            "risk_status": self.risk_status,
            "order_id": self.order_id,
            "source": self.source,
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PaperDecisionSnapshot:
        return cls(
            decision_id=str(payload.get("decision_id") or "unknown"),
            decision_ts_epoch=float(payload.get("decision_ts_epoch") or 0.0),
            decision_ts_utc=str(payload.get("decision_ts_utc") or ""),
            symbol=str(payload.get("symbol") or ""),
            intended_direction=PaperDirection(
                str(payload.get("intended_direction", PaperDirection.ABSTAIN.value))
            ),
            stake=float(payload["stake"]) if payload.get("stake") is not None else None,
            payout_rate=(
                float(payload["payout_rate"]) if payload.get("payout_rate") is not None else None
            ),
            horizon_bars=int(payload["horizon_bars"])
            if payload.get("horizon_bars") is not None
            else None,
            relative_expiration_seconds=(
                float(payload["relative_expiration_seconds"])
                if payload.get("relative_expiration_seconds") is not None
                else None
            ),
            absolute_expiration_ts=(
                float(payload["absolute_expiration_ts"])
                if payload.get("absolute_expiration_ts") is not None
                else None
            ),
            instrument_class=InstrumentClass(
                str(payload.get("instrument_class", InstrumentClass.UNKNOWN.value))
            ),
            otc_status=OtcStatus(str(payload.get("otc_status", OtcStatus.UNKNOWN.value))),
            risk_status=str(payload.get("risk_status") or "UNKNOWN"),
            order_id=payload.get("order_id"),
            source=str(payload.get("source") or "unknown"),
            disclaimer=str(payload.get("disclaimer") or UI_STATE_DISCLAIMER),
        )


@dataclass(frozen=True, slots=True)
class ShadowComparison:
    """Passive comparison result; never an execution or settlement record."""

    comparison_id: str
    created_at_utc: str
    decision_id: str
    observation_snapshot_id: str | None
    status: ShadowComparisonStatus
    field_results: dict[str, str]
    reasons: tuple[str, ...]
    evidence_class: str
    honesty_note: str = UI_STATE_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "created_at_utc": self.created_at_utc,
            "decision_id": self.decision_id,
            "observation_snapshot_id": self.observation_snapshot_id,
            "status": _enum_value(self.status),
            "field_results": dict(self.field_results),
            "reasons": list(self.reasons),
            "evidence_class": self.evidence_class,
            "honesty_note": self.honesty_note,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShadowComparison:
        return cls(
            comparison_id=str(payload.get("comparison_id") or "unknown"),
            created_at_utc=str(payload.get("created_at_utc") or ""),
            decision_id=str(payload.get("decision_id") or "unknown"),
            observation_snapshot_id=payload.get("observation_snapshot_id"),
            status=ShadowComparisonStatus(
                str(payload.get("status", ShadowComparisonStatus.REJECTED.value))
            ),
            field_results={
                str(key): str(value)
                for key, value in dict(payload.get("field_results") or {}).items()
            },
            reasons=tuple(str(item) for item in payload.get("reasons", [])),
            evidence_class=str(payload.get("evidence_class") or "UNKNOWN"),
            honesty_note=str(payload.get("honesty_note") or UI_STATE_DISCLAIMER),
        )


def new_id(prefix: str) -> str:
    """Create a short opaque identifier without embedding machine identifiers."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"
