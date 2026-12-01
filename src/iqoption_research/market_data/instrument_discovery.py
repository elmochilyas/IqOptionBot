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
})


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


def parse_initialization_data_actives(
    response: dict[str, Any],
    *,
    target_symbols: Sequence[str] = DEFAULT_DISCOVERY_TARGETS,
) -> list[DiscoveredInstrumentMetadata]:
    """Extract sanitized instrument metadata from a get-initialization-data response."""
    raw_msg = response.get("msg")
    msg_dict = raw_msg if isinstance(raw_msg, dict) else response
    if "result" in msg_dict and isinstance(msg_dict["result"], dict):
        msg_dict = msg_dict["result"]

    target_set = {s.strip().upper().replace("/", "").replace("_", "") for s in target_symbols}
    sources: list[tuple[str, dict[str, Any]]] = []
    for cat in ("forex", "binary", "turbo", "digital", "cfd"):
        cat_dict = msg_dict.get(cat)
        if isinstance(cat_dict, dict) and isinstance(cat_dict.get("actives"), dict):
            sources.append((cat, cat_dict["actives"]))
    if isinstance(msg_dict.get("actives"), dict):
        sources.append(("actives", msg_dict["actives"]))

    discovered: list[DiscoveredInstrumentMetadata] = []
    seen_keys: set[tuple[str, int, str]] = set()

    for inst_type, actives_map in sources:
        for str_act_id, act_val in actives_map.items():
            if not isinstance(act_val, dict):
                continue
            try:
                act_id = int(str_act_id)
            except (TypeError, ValueError):
                continue

            raw_name = str(act_val.get("name") or act_val.get("ticker") or "").strip()
            if not raw_name:
                continue
            norm_sym, is_otc_name = _normalize_candidate_symbol(raw_name)
            base_sym = norm_sym.replace("_OTC", "")
            if target_set and base_sym not in target_set and norm_sym not in target_set:
                continue

            is_otc = bool(is_otc_name or act_val.get("is_otc", False))
            key = (norm_sym, act_id, inst_type)
            if key in seen_keys:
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
                    raw_name=raw_name,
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
    return discovered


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
