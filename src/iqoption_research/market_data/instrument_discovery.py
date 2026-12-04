"""Operator-controlled read-only instrument discovery and M1 availability probing.

Uses the established ``get-initialization-data`` (version ``4.0``) metadata
frame on IQOptionClient without placing orders, switching balances, or
automatically registering unverified instruments.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

DEFAULT_DISCOVERY_EVIDENCE_DIR: Final[Path] = Path("data/discovery_evidence")
DEFAULT_DISCOVERY_TARGETS: Final[tuple[str, ...]] = (
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "EURGBP",
)
_SENSITIVE_KEYS: Final[frozenset[str]] = frozenset({
    "ssid",
    "token",
    "password",
    "secret",
    "email",
    "cookie",
    "authorization",
    "balance",
    "balances",
    "amount",
})


class DiscoveryStatus(StrEnum):
    """Explicit outcome classification for read-only instrument discovery."""

    DISCOVERY_VERIFIED = "DISCOVERY_VERIFIED"
    EMPTY_RESPONSE = "EMPTY_RESPONSE"
    UNSUPPORTED_RESPONSE_SCHEMA = "UNSUPPORTED_RESPONSE_SCHEMA"
    NO_MATCHING_INSTRUMENTS = "NO_MATCHING_INSTRUMENTS"
    REQUEST_FAILED = "REQUEST_FAILED"


@dataclass(frozen=True, slots=True)
class DiscoveredInstrumentMetadata:
    """Sanitized instrument metadata returned by broker initialization data."""

    symbol: str
    raw_name: str
    active_id: int
    is_otc: bool
    instrument_type: str
    enabled: bool
    precision: int | None
    pip_size: float | None
    supported_timeframes: tuple[int, ...] | None
    candle_availability_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["supported_timeframes"] = (
            list(self.supported_timeframes) if self.supported_timeframes is not None else None
        )
        return d


def _normalize_candidate_symbol(raw: str) -> tuple[str, bool]:
    upper = raw.strip().upper()
    for prefix in ("FRONT.", "FX.", "SPOT."):
        if upper.startswith(prefix):
            upper = upper[len(prefix) :]
            break
    is_otc = "OTC" in upper
    cleaned = (
        upper
        .replace("/", "")
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
        .replace("(", "")
        .replace(")", "")
    )
    if is_otc:
        base = cleaned.replace("OTC", "")
        return f"{base}_OTC", True
    return cleaned, False


def _sanitize_payload(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _sanitize_payload(v)
            for k, v in obj.items()
            if str(k).lower() not in _SENSITIVE_KEYS
        }
    if isinstance(obj, list):
        return [_sanitize_payload(x) for x in obj]
    return obj


def _extract_actives_sources(msg_dict: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Dynamically locate all 'actives' dictionaries across initialization-data categories."""
    sources: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[int] = set()

    if isinstance(msg_dict.get("actives"), dict):
        amap = msg_dict["actives"]
        sources.append(("actives", amap))
        seen_ids.add(id(amap))

    for cat, val in msg_dict.items():
        if isinstance(val, dict) and isinstance(val.get("actives"), dict):
            amap = val["actives"]
            if id(amap) not in seen_ids:
                sources.append((str(cat), amap))
                seen_ids.add(id(amap))
    return sources


def analyze_initialization_data_response(
    response: Any,
    *,
    target_symbols: Sequence[str] = DEFAULT_DISCOVERY_TARGETS,
) -> tuple[list[DiscoveredInstrumentMetadata], DiscoveryStatus, dict[str, Any]]:
    """Parse get-initialization-data response and return metadata, status, and safe diagnostics."""
    if not isinstance(response, dict) or not response:
        return (
            [],
            DiscoveryStatus.EMPTY_RESPONSE,
            {
                "response_name": None,
                "has_request_id": False,
                "top_level_keys": [],
                "msg_keys": [],
                "category_actives_counts": {},
                "total_actives_scanned": 0,
                "sample_raw_names": [],
                "rejection_reasons": {},
                "broker_error": None,
            },
        )

    response_name = response.get("name")
    has_request_id = bool(response.get("request_id"))
    top_level_keys = sorted(
        str(k)
        for k in response
        if str(k).lower() not in _SENSITIVE_KEYS and k != "_correlated_timing"
    )

    raw_msg = response.get("msg")
    msg_dict: dict[str, Any]
    if isinstance(raw_msg, dict):
        msg_dict = raw_msg
    elif raw_msg is None:
        msg_dict = {
            k: v
            for k, v in response.items()
            if k not in {"name", "request_id", "_correlated_timing"}
        }
    else:
        return (
            [],
            DiscoveryStatus.UNSUPPORTED_RESPONSE_SCHEMA,
            {
                "response_name": response_name,
                "has_request_id": has_request_id,
                "top_level_keys": top_level_keys,
                "msg_keys": [],
                "msg_type": type(raw_msg).__name__,
                "category_actives_counts": {},
                "total_actives_scanned": 0,
                "sample_raw_names": [],
                "rejection_reasons": {},
                "broker_error": str(raw_msg)[:200] if response.get("status") else None,
            },
        )

    if isinstance(msg_dict.get("result"), dict):
        msg_dict = msg_dict["result"]
    elif isinstance(msg_dict.get("data"), dict):
        msg_dict = msg_dict["data"]

    msg_keys = sorted(str(k) for k in msg_dict if str(k).lower() not in _SENSITIVE_KEYS)

    broker_error: str | None = None
    if response.get("isSuccessful") is False or msg_dict.get("isSuccessful") is False:
        err_msg = (
            msg_dict.get("message")
            or msg_dict.get("error")
            or response.get("message")
            or "isSuccessful=False"
        )
        broker_error = str(err_msg)[:240]
    elif "error" in msg_dict or "error" in response:
        err_val = msg_dict.get("error") or response.get("error")
        if err_val:
            broker_error = str(err_val)[:240]

    sources = _extract_actives_sources(msg_dict)
    category_counts = {cat: len(amap) for cat, amap in sources}

    if broker_error is not None and not sources:
        return (
            [],
            DiscoveryStatus.REQUEST_FAILED,
            {
                "response_name": response_name,
                "has_request_id": has_request_id,
                "top_level_keys": top_level_keys,
                "msg_keys": msg_keys,
                "category_actives_counts": category_counts,
                "total_actives_scanned": 0,
                "sample_raw_names": [],
                "rejection_reasons": {},
                "broker_error": broker_error,
            },
        )

    if not msg_dict:
        return (
            [],
            DiscoveryStatus.EMPTY_RESPONSE,
            {
                "response_name": response_name,
                "has_request_id": has_request_id,
                "top_level_keys": top_level_keys,
                "msg_keys": [],
                "category_actives_counts": {},
                "total_actives_scanned": 0,
                "sample_raw_names": [],
                "rejection_reasons": {},
                "broker_error": broker_error,
            },
        )

    if not sources:
        return (
            [],
            DiscoveryStatus.UNSUPPORTED_RESPONSE_SCHEMA,
            {
                "response_name": response_name,
                "has_request_id": has_request_id,
                "top_level_keys": top_level_keys,
                "msg_keys": msg_keys,
                "category_actives_counts": {},
                "total_actives_scanned": 0,
                "sample_raw_names": [],
                "rejection_reasons": {"no_actives_maps_found": 1},
                "broker_error": broker_error,
            },
        )

    target_set = {s.strip().upper().replace("/", "").replace("_", "") for s in target_symbols}
    discovered: list[DiscoveredInstrumentMetadata] = []
    seen_keys: set[tuple[str, int, str]] = set()
    sample_raw_names: list[str] = []
    rejection_reasons: dict[str, int] = {}
    total_scanned = 0

    def _bump(reason: str) -> None:
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    for inst_type, actives_map in sources:
        for str_act_id, act_val in actives_map.items():
            total_scanned += 1
            if not isinstance(act_val, dict):
                _bump("non_dict_entry")
                continue
            try:
                act_id = int(str_act_id)
            except (TypeError, ValueError):
                _bump("invalid_active_id")
                continue

            candidates = [
                str(act_val.get(k) or "").strip()
                for k in ("name", "ticker", "short_name")
                if str(act_val.get(k) or "").strip()
            ]
            if not candidates:
                _bump("missing_name")
                continue

            raw_name = candidates[0]
            if len(sample_raw_names) < 15 and raw_name not in sample_raw_names:
                sample_raw_names.append(raw_name)

            matched: tuple[str, bool, str] | None = None
            for cand in candidates:
                ns, is_otc_n = _normalize_candidate_symbol(cand)
                base = ns.replace("_OTC", "")
                if not target_set or base in target_set or ns in target_set:
                    matched = (ns, is_otc_n, cand)
                    break

            if matched is None:
                _bump("filtered_by_target_symbols")
                continue

            norm_sym, is_otc_name, matched_raw = matched
            is_otc = bool(is_otc_name or act_val.get("is_otc", False))
            key = (norm_sym, act_id, inst_type)
            if key in seen_keys:
                _bump("duplicate_key")
                continue
            seen_keys.add(key)

            raw_prec = act_val.get("precision")
            precision = int(raw_prec) if isinstance(raw_prec, (int, float)) else None
            raw_pip = act_val.get("pip_size")
            pip_size = float(raw_pip) if isinstance(raw_pip, (int, float)) else None

            raw_tfs = act_val.get("candle_sizes") or act_val.get("timeframes")
            tfs: tuple[int, ...] | None = None
            if isinstance(raw_tfs, (list, tuple)):
                parsed_tfs = [int(x) for x in raw_tfs if isinstance(x, (int, float))]
                if parsed_tfs:
                    tfs = tuple(sorted(set(parsed_tfs)))

            enabled = bool(
                act_val.get("enabled") is True
                or act_val.get("is_enabled") is True
                or act_val.get("enabled") == 1
            )

            discovered.append(
                DiscoveredInstrumentMetadata(
                    symbol=norm_sym,
                    raw_name=matched_raw,
                    active_id=act_id,
                    is_otc=is_otc,
                    instrument_type=inst_type,
                    enabled=enabled,
                    precision=precision,
                    pip_size=pip_size,
                    supported_timeframes=tfs,
                    candle_availability_verified=False,
                )
            )

    discovered.sort(key=lambda d: (d.symbol, d.is_otc, d.active_id, d.instrument_type))
    if discovered:
        status = DiscoveryStatus.DISCOVERY_VERIFIED
    elif total_scanned == 0:
        status = DiscoveryStatus.EMPTY_RESPONSE
    else:
        status = DiscoveryStatus.NO_MATCHING_INSTRUMENTS

    diagnostics = {
        "response_name": response_name,
        "has_request_id": has_request_id,
        "top_level_keys": top_level_keys,
        "msg_keys": msg_keys,
        "category_actives_counts": category_counts,
        "total_actives_scanned": total_scanned,
        "sample_raw_names": sample_raw_names,
        "rejection_reasons": rejection_reasons,
        "broker_error": broker_error,
    }
    return discovered, status, diagnostics


def parse_initialization_data_actives(
    response: dict[str, Any],
    *,
    target_symbols: Sequence[str] = DEFAULT_DISCOVERY_TARGETS,
) -> list[DiscoveredInstrumentMetadata]:
    """Extract sanitized instrument metadata from a get-initialization-data response."""
    items, _, _ = analyze_initialization_data_response(response, target_symbols=target_symbols)
    return items


def save_discovery_evidence(
    root: Path,
    payload: dict[str, Any],
    *,
    prefix: str = "discovery",
) -> Path:
    """Persist sanitized discovery or probe evidence without credentials."""
    out_dir = root / DEFAULT_DISCOVERY_EVIDENCE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{prefix}_{ts_str}.json"
    sanitized = _sanitize_payload(payload)
    out_path.write_text(json.dumps(sanitized, indent=2), encoding="utf-8")
    return out_path


DISCOVERED_REGULAR_PROBE_TARGETS: Final[dict[str, int]] = {
    "EURUSD_OP": 1861,
    "EURGBP_OP": 1862,
    "USDJPY_OP": 1865,
    "GBPUSD_OP": 1867,
}


def _observed_decimal_precision(raw_candles: Sequence[dict[str, Any]]) -> int | None:
    max_dec = 0
    found = False
    for c in raw_candles:
        for key in ("open", "max", "min", "close"):
            val = c.get(key)
            if isinstance(val, (int, float)):
                found = True
                s = f"{val:.10f}".rstrip("0").rstrip(".")
                if "." in s:
                    max_dec = max(max_dec, len(s.split(".")[1]))
    return max_dec if found else None


def summarize_probe_candles(
    raw_candles: Sequence[dict[str, Any]],
    *,
    requested_active_id: int,
    envelope_active_id: int | None = None,
) -> dict[str, Any]:
    """Summarize returned probe candles without mutating any registry or dataset."""
    timestamps = [int(c["from"]) for c in raw_candles if "from" in c]
    to_timestamps = [int(c["to"]) for c in raw_candles if "to" in c]
    vol_values = [c.get("volume") for c in raw_candles if c.get("volume") is not None]
    return {
        "requested_active_id": int(requested_active_id),
        "envelope_active_id": envelope_active_id,
        "returned_count": len(raw_candles),
        "min_from_ts": min(timestamps) if timestamps else None,
        "max_from_ts": max(timestamps) if timestamps else None,
        "min_to_ts": min(to_timestamps) if to_timestamps else None,
        "max_to_ts": max(to_timestamps) if to_timestamps else None,
        "observed_price_precision": _observed_decimal_precision(raw_candles),
        "volume_present_count": len(vol_values),
        "volume_sample": [int(v) if isinstance(v, (int, float)) else v for v in vol_values[:5]],
    }


def compare_probe_candle_series(
    ref_candles: Sequence[dict[str, Any]],
    cand_candles: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare EURUSD reference (active_id=1) vs discovered EURUSD_OP (1861) probe candles."""
    ref_by_ts = {int(c["from"]): c for c in ref_candles if "from" in c}
    cand_by_ts = {int(c["from"]): c for c in cand_candles if "from" in c}
    common_ts = sorted(set(ref_by_ts) & set(cand_by_ts))

    max_ohlc_abs_diff = 0.0
    exact_ohlc_matches = 0
    for ts in common_ts:
        rc = ref_by_ts[ts]
        cc = cand_by_ts[ts]
        diffs = [
            abs(float(rc[k]) - float(cc[k]))
            for k in ("open", "max", "min", "close")
            if k in rc and k in cc
        ]
        bar_diff = max(diffs) if diffs else 0.0
        max_ohlc_abs_diff = max(max_ohlc_abs_diff, bar_diff)
        if bar_diff <= 1e-8:
            exact_ohlc_matches += 1

    return {
        "ref_count": len(ref_candles),
        "cand_count": len(cand_candles),
        "overlapping_timestamps": len(common_ts),
        "exact_ohlc_matches": exact_ohlc_matches,
        "max_ohlc_abs_diff": max_ohlc_abs_diff if common_ts else None,
        "streams_identical_on_overlap": bool(common_ts and exact_ohlc_matches == len(common_ts)),
    }
