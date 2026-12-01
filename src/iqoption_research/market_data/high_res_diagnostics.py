"""Milestone 5A High-Resolution Market Data Feasibility Diagnostics.

Provides strictly read-only, bounded (<=20 candles) historical resolution probes
and passive live candle-generated observation for EURUSD (active_id=1) and
EURUSD_OP (active_id=1861) without enabling bulk sub-minute collection,
modifying production registries, or inspecting R3.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from iqoption_research.connectors.iqoption.protocol import (
    HIGH_RES_DIAGNOSTIC_ACTIVE_IDS,
    HIGH_RES_DIAGNOSTIC_MAX_COUNT,
    HIGH_RES_DIAGNOSTIC_TIMEFRAMES,
    MSG_SUBSCRIBE,
    MSG_UNSUBSCRIBE,
    build_candle_subscription_frame,
    build_get_candles_frame,
    parse_candle_generated,
)

DEFAULT_HIGH_RES_EVIDENCE_DIR: Final[Path] = Path("data/discovery_evidence/high_resolution")
DEFAULT_LIVE_OBSERVATION_SECONDS: Final[int] = 300
MAX_LIVE_OBSERVATION_SECONDS: Final[int] = 600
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


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _sanitize(v) for k, v in obj.items() if str(k).lower() not in _SENSITIVE_KEYS
        }
    if isinstance(obj, list):
        return [_sanitize(x) for x in obj]
    return obj


def _has_genuine_bid_ask(raw: dict[str, Any]) -> bool:
    """True only when raw payload explicitly supplies positive bid & ask with ask > bid."""
    bid = raw.get("bid")
    ask = raw.get("ask")
    if not isinstance(bid, (int, float)) or not isinstance(ask, (int, float)):
        return False
    return bid > 0 and ask > 0 and float(ask) > float(bid)


def _is_ohlc_valid(raw: dict[str, Any]) -> bool:
    try:
        op = float(raw["open"])
        hi = float(raw["max"])
        lo = float(raw["min"])
        cl = float(raw["close"])
    except (KeyError, TypeError, ValueError):
        return False
    if min(op, hi, lo, cl) <= 0:
        return False
    return hi >= max(op, cl) - 1e-12 and lo <= min(op, cl) + 1e-12 and hi >= lo


def analyze_high_res_probe_candles(
    raw_candles: Sequence[dict[str, Any]],
    *,
    symbol: str,
    active_id: int,
    requested_size: int,
    requested_end_ts: int,
    envelope_active_id: int | None = None,
) -> dict[str, Any]:
    """Analyze returned candles from a bounded high-res probe without fallback inflation."""
    if not raw_candles:
        return {
            "symbol": symbol,
            "requested_active_id": int(active_id),
            "response_envelope_active_id": envelope_active_id,
            "requested_timeframe_seconds": int(requested_size),
            "requested_end_ts": int(requested_end_ts),
            "broker_status": "EMPTY_RESPONSE",
            "returned_count": 0,
            "actual_candle_durations": [],
            "duration_matches_requested": False,
            "exact_from_timestamps": [],
            "min_from_ts": None,
            "max_from_ts": None,
            "ohlc_valid_count": 0,
            "ohlc_invalid_count": 0,
            "duplicate_boundaries_count": 0,
            "missing_boundaries_count": 0,
            "genuine_bid_ask_count": 0,
            "fallback_bid_ask_count": 0,
            "volume_present_count": 0,
        }

    from_ts_list: list[int] = []
    durations: set[int] = set()
    ohlc_valid = 0
    ohlc_invalid = 0
    genuine_ba = 0
    fallback_ba = 0
    vol_present = 0

    for c in raw_candles:
        if _is_ohlc_valid(c):
            ohlc_valid += 1
        else:
            ohlc_invalid += 1
        if _has_genuine_bid_ask(c):
            genuine_ba += 1
        else:
            fallback_ba += 1
        if c.get("volume") is not None:
            vol_present += 1
        f_ts = c.get("from")
        t_ts = c.get("to")
        if isinstance(f_ts, (int, float)):
            fi = int(f_ts)
            from_ts_list.append(fi)
            if isinstance(t_ts, (int, float)):
                durations.add(int(t_ts) - fi)

    unique_sorted = sorted(set(from_ts_list))
    dup_count = len(from_ts_list) - len(unique_sorted)
    missing_count = 0
    if len(unique_sorted) >= 2:
        for i in range(1, len(unique_sorted)):
            diff = unique_sorted[i] - unique_sorted[i - 1]
            if diff > int(requested_size):
                missing_count += (diff // int(requested_size)) - 1

    return {
        "symbol": symbol,
        "requested_active_id": int(active_id),
        "response_envelope_active_id": envelope_active_id,
        "requested_timeframe_seconds": int(requested_size),
        "requested_end_ts": int(requested_end_ts),
        "broker_status": "VERIFIED_AVAILABLE",
        "returned_count": len(raw_candles),
        "actual_candle_durations": sorted(durations),
        "duration_matches_requested": durations == {int(requested_size)},
        "exact_from_timestamps": unique_sorted,
        "min_from_ts": unique_sorted[0] if unique_sorted else None,
        "max_from_ts": unique_sorted[-1] if unique_sorted else None,
        "ohlc_valid_count": ohlc_valid,
        "ohlc_invalid_count": ohlc_invalid,
        "duplicate_boundaries_count": dup_count,
        "missing_boundaries_count": missing_count,
        "genuine_bid_ask_count": genuine_ba,
        "fallback_bid_ask_count": fallback_ba,
        "volume_present_count": vol_present,
    }


async def run_high_res_historical_probes(
    client: Any,
    *,
    recent_end_ts: int,
    older_end_ts: int | None = None,
    active_ids: Sequence[int] = HIGH_RES_DIAGNOSTIC_ACTIVE_IDS,
    timeframes: Sequence[int] = HIGH_RES_DIAGNOSTIC_TIMEFRAMES,
    count: int = 20,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run bounded (<=20 bars) high-resolution historical probes on EURUSD (1) and EURUSD_OP (1861)."""
    client.assert_read_only()
    ws = getattr(client, "_ws", None)
    if ws is None or not ws.is_authenticated:
        raise ConnectionError("Client must be connected and authenticated before probing.")

    bounded_count = max(1, min(int(count), HIGH_RES_DIAGNOSTIC_MAX_COUNT))
    valid_aids = [int(a) for a in active_ids if int(a) in HIGH_RES_DIAGNOSTIC_ACTIVE_IDS]
    valid_tfs = [int(t) for t in timeframes if int(t) in HIGH_RES_DIAGNOSTIC_TIMEFRAMES]
    windows = [("recent", int(recent_end_ts))]
    if older_end_ts is not None:
        windows.append(("older", int(older_end_ts)))

    total_steps = len(valid_aids) * len(valid_tfs) * len(windows)
    step = 0
    results: list[dict[str, Any]] = []

    for aid in valid_aids:
        sym = "EURUSD" if aid == 1 else "EURUSD_OP"
        for tf in valid_tfs:
            for win_label, end_ts in windows:
                if cancel_check is not None and cancel_check():
                    return {
                        "probed_at_utc": datetime.now(UTC).isoformat(),
                        "status": "CANCELLED",
                        "results": results,
                    }
                step += 1
                if progress_cb is not None:
                    progress_cb(step, total_steps, f"{sym} ({aid}) {tf}s [{win_label}]")

                req_id = f"hrprobe-{aid}-{tf}-{win_label}-{step}"
                inner = build_get_candles_frame(aid, tf, end_ts, bounded_count)
                req_timeout = getattr(getattr(client, "_config", None), "request_timeout", 10.0)
                try:
                    resp = await ws.send_and_wait(
                        "sendMessage",
                        inner,
                        request_id=req_id,
                        timeout=req_timeout,
                        high_res_diagnostic=True,
                    )
                    msg_payload = resp.get("msg") if isinstance(resp, dict) else None
                    env_aid = (
                        int(msg_payload["active_id"])
                        if isinstance(msg_payload, dict)
                        and msg_payload.get("active_id") is not None
                        else None
                    )
                    extractor = getattr(client, "_extract_candles", None)
                    raw_candles = (
                        extractor(resp)
                        if callable(extractor)
                        else (
                            msg_payload.get("candles", []) if isinstance(msg_payload, dict) else []
                        )
                    )
                    entry = analyze_high_res_probe_candles(
                        raw_candles,
                        symbol=sym,
                        active_id=aid,
                        requested_size=tf,
                        requested_end_ts=end_ts,
                        envelope_active_id=env_aid,
                    )
                except Exception as exc:  # noqa: BLE001
                    entry = {
                        "symbol": sym,
                        "requested_active_id": aid,
                        "requested_timeframe_seconds": tf,
                        "requested_end_ts": end_ts,
                        "broker_status": "PROBE_ERROR",
                        "error": f"{type(exc).__name__}: {exc}",
                        "returned_count": 0,
                    }
                entry["window"] = win_label
                results.append(entry)

    any_avail = any(r.get("broker_status") == "VERIFIED_AVAILABLE" for r in results)
    return {
        "probed_at_utc": datetime.now(UTC).isoformat(),
        "status": "PROBES_COMPLETED" if any_avail else "NO_SUBMINUTE_OR_REFERENCE_DATA",
        "count_limit_per_request": bounded_count,
        "results": results,
        "note": (
            "Diagnostic probes only (<=20 bars). Sub-minute bulk collection remains disabled; "
            "EURUSD (1) and EURUSD_OP (1861) are kept separate."
        ),
    }


@dataclass(frozen=True, slots=True)
class LiveUpdateRecord:
    """Single passive candle-generated update observation."""

    broker_from_ts: int
    broker_to_ts: int
    broker_at_ts_ns: int
    local_arrival_mono_ns: int
    close: float
    is_complete: bool
    price_changed: bool
    has_genuine_bid_ask: bool
    volume: int | float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def observe_live_candle_updates(
    client: Any,
    *,
    active_id: int = 1,
    size: int = 60,
    duration_seconds: int = DEFAULT_LIVE_OBSERVATION_SECONDS,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Passively observe candle-generated updates for a bounded duration without placing orders."""
    client.assert_read_only()
    ws = getattr(client, "_ws", None)
    if ws is None or not ws.is_authenticated:
        raise ConnectionError("Client must be connected and authenticated before live observation.")
    if (
        active_id not in HIGH_RES_DIAGNOSTIC_ACTIVE_IDS
        or size not in HIGH_RES_DIAGNOSTIC_TIMEFRAMES
    ):
        raise ValueError(f"Unsupported live observation target: active_id={active_id}, size={size}")

    bounded_dur = max(1, min(int(duration_seconds), MAX_LIVE_OBSERVATION_SECONDS))
    symbol = "EURUSD" if active_id == 1 else "EURUSD_OP"
    queue = ws.subscribe_candles(active_id, size)
    sub_frame = build_candle_subscription_frame(active_id, size)
    await ws.send(MSG_SUBSCRIBE, sub_frame, high_res_diagnostic=True)

    records: list[LiveUpdateRecord] = []
    updates_per_minute: dict[str, int] = {}
    prev_close_by_from: dict[int, float] = {}
    start_mono = time.monotonic()
    deadline = start_mono + bounded_dur
    status = "OBSERVATION_COMPLETE"
    error_msg: str | None = None

    try:
        while time.monotonic() < deadline:
            if cancel_check is not None and cancel_check():
                status = "CANCELLED"
                break
            elapsed = int(time.monotonic() - start_mono)
            if progress_cb is not None:
                progress_cb(
                    min(elapsed, bounded_dur),
                    bounded_dur,
                    f"Observing {symbol} ({active_id}) {size}s: {len(records)} updates",
                )
            remaining = max(0.05, min(1.0, deadline - time.monotonic()))
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=remaining)
            except TimeoutError:
                continue
            if isinstance(payload, Exception):
                status = "OBSERVATION_FAILED"
                error_msg = f"{type(payload).__name__}: {payload}"
                break
            raw = parse_candle_generated({"name": "candle-generated", "msg": payload})
            if raw is None:
                continue
            arrival_ns = time.monotonic_ns()
            try:
                f_ts = int(raw["from"])
                t_ts = int(raw.get("to") or (f_ts + size))
                at_ns = int(raw.get("at") or 0)
                close_val = float(raw["close"])
            except (KeyError, TypeError, ValueError):
                continue

            server_ns = getattr(ws, "server_time_ns", None)
            is_comp = bool(t_ts * 1_000_000_000 <= server_ns) if server_ns is not None else False
            prev_c = prev_close_by_from.get(f_ts)
            p_changed = prev_c is not None and abs(close_val - prev_c) > 1e-12
            prev_close_by_from[f_ts] = close_val

            minute_bucket = str(f_ts)
            updates_per_minute[minute_bucket] = updates_per_minute.get(minute_bucket, 0) + 1

            records.append(
                LiveUpdateRecord(
                    broker_from_ts=f_ts,
                    broker_to_ts=t_ts,
                    broker_at_ts_ns=at_ns,
                    local_arrival_mono_ns=arrival_ns,
                    close=close_val,
                    is_complete=is_comp,
                    price_changed=p_changed,
                    has_genuine_bid_ask=_has_genuine_bid_ask(raw),
                    volume=raw.get("volume"),
                )
            )
    finally:
        with contextlib.suppress(Exception):
            await ws.send(MSG_UNSUBSCRIBE, sub_frame, high_res_diagnostic=True)
        ws.unsubscribe_candles(active_id, size)

    if status == "OBSERVATION_COMPLETE" and not records:
        status = "EMPTY_OBSERVATION"

    telemetry = (
        client.stream_candle_telemetry() if hasattr(client, "stream_candle_telemetry") else {}
    )
    return {
        "observed_at_utc": datetime.now(UTC).isoformat(),
        "status": status,
        "symbol": symbol,
        "active_id": active_id,
        "timeframe_seconds": size,
        "duration_seconds": bounded_dur,
        "total_updates": len(records),
        "partial_updates_count": sum(1 for r in records if not r.is_complete),
        "completed_updates_count": sum(1 for r in records if r.is_complete),
        "price_change_updates_count": sum(1 for r in records if r.price_changed),
        "genuine_bid_ask_updates_count": sum(1 for r in records if r.has_genuine_bid_ask),
        "updates_per_minute": updates_per_minute,
        "telemetry": telemetry,
        "error": error_msg,
        "sample_updates": [r.to_dict() for r in records[:50]],
        "note": (
            "Passive candle-generated observation only. Repeated intraminute updates are NOT "
            "independent completed candles or a tick stream; fallback bid/ask are excluded."
        ),
    }


def save_high_res_evidence(
    root: Path,
    payload: dict[str, Any],
    *,
    prefix: str = "high_res_probe",
) -> Path:
    """Persist sanitized Milestone 5A diagnostic evidence under data/discovery_evidence/high_resolution/."""
    out_dir = root / DEFAULT_HIGH_RES_EVIDENCE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{prefix}_{ts_str}.json"
    out_path.write_text(json.dumps(_sanitize(payload), indent=2), encoding="utf-8")
    return out_path
