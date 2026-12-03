"""Milestone 5A High-Resolution Market Data Feasibility Diagnostics.

Provides strictly read-only, bounded (<=20 candles) historical resolution probes
and passive live candle-generated observation for EURUSD (active_id=1) and
EURUSD_OP (active_id=1861) without enabling bulk sub-minute collection,
modifying production registries, or inspecting R3.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pyarrow as pa
import pyarrow.parquet as pq

from iqoption_research.connectors.iqoption.exceptions import (
    LoginError,
    TradingNotAllowedError,
    TwoFactorRequiredError,
)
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
from iqoption_research.connectors.iqoption.ws_client import compute_backoff

DEFAULT_HIGH_RES_EVIDENCE_DIR: Final[Path] = Path("data/discovery_evidence/high_resolution")
DEFAULT_LIVE_OBSERVATIONS_DIR: Final[Path] = Path("data/live_observations")
DEFAULT_LIVE_OBSERVATION_SECONDS: Final[int] = 300
MAX_LIVE_OBSERVATION_SECONDS: Final[int] = 14400
ALLOWED_LIVE_DURATIONS_MIN: Final[tuple[int, ...]] = (5, 30, 60, 240)
FIVE_SEC_DEPTH_PROBE_TIMESTAMPS: Final[tuple[tuple[str, str], ...]] = (
    ("oct_15", "2026-10-15T12:00:00+00:00"),
    ("nov_16", "2026-11-16T12:00:00+00:00"),
    ("nov_30", "2026-11-30T14:00:00+00:00"),
)
RETENTION_DISCOVERY_DATES: Final[tuple[tuple[str, str], ...]] = (
    ("nov_17", "2026-11-17T12:00:00+00:00"),
    ("nov_19", "2026-11-19T12:00:00+00:00"),
    ("nov_23", "2026-11-23T12:00:00+00:00"),
    ("nov_24", "2026-11-24T12:00:00+00:00"),
    ("nov_25", "2026-11-25T12:00:00+00:00"),
    ("nov_26", "2026-11-26T12:00:00+00:00"),
    ("nov_27", "2026-11-27T12:00:00+00:00"),
)
FIVE_SEC_PILOT_START_UTC: Final[str] = "2026-11-30T14:00:00+00:00"
FIVE_SEC_PILOT_END_UTC: Final[str] = "2026-11-30T16:00:00+00:00"

LIVE_OBSERVATION_SCHEMA: Final[pa.Schema] = pa.schema([
    ("sequence_index", pa.int64()),
    ("symbol", pa.string()),
    ("active_id", pa.int64()),
    ("timeframe_seconds", pa.int64()),
    ("broker_from_ts", pa.int64()),
    ("broker_to_ts", pa.int64()),
    ("broker_at_ts_ns", pa.int64()),
    ("local_arrival_utc", pa.string()),
    ("local_arrival_mono_ns", pa.int64()),
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),
    ("bid", pa.float64()),
    ("ask", pa.float64()),
    ("has_original_bid", pa.bool_()),
    ("has_original_ask", pa.bool_()),
    ("has_genuine_bid_ask", pa.bool_()),
    ("volume", pa.float64()),
    ("is_complete", pa.bool_()),
    ("price_changed", pa.bool_()),
    ("connection_state", pa.string()),
])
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
    recent_end_ts: int | None = None,
    older_end_ts: int | None = None,
    custom_windows: Sequence[tuple[str, int]] | None = None,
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
    if custom_windows is not None:
        windows = [(str(lbl), int(ts)) for lbl, ts in custom_windows]
    elif recent_end_ts is not None:
        windows = [("recent", int(recent_end_ts))]
        if older_end_ts is not None:
            windows.append(("older", int(older_end_ts)))
    else:
        raise ValueError("Either recent_end_ts or custom_windows must be provided.")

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


async def run_5s_depth_probes(
    client: Any,
    *,
    active_ids: Sequence[int] = HIGH_RES_DIAGNOSTIC_ACTIVE_IDS,
    count_per_request: int = HIGH_RES_DIAGNOSTIC_MAX_COUNT,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run bounded 5s historical depth probes at Oct 15, Nov 16, and Nov 30 boundaries."""
    windows = [
        (label, int(datetime.fromisoformat(iso_ts).timestamp()))
        for label, iso_ts in FIVE_SEC_DEPTH_PROBE_TIMESTAMPS
    ]
    report = await run_high_res_historical_probes(
        client,
        custom_windows=windows,
        active_ids=active_ids,
        timeframes=(5,),
        count=count_per_request,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    report["probe_type"] = "5s_depth_probe"
    report["requested_timestamps"] = dict(FIVE_SEC_DEPTH_PROBE_TIMESTAMPS)
    return report


async def run_s5_retention_discovery(
    client: Any,
    *,
    active_ids: Sequence[int] = HIGH_RES_DIAGNOSTIC_ACTIVE_IDS,
    count_per_request: int = HIGH_RES_DIAGNOSTIC_MAX_COUNT,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Probe Nov 17-27 completed market boundaries (<=20 S5 bars each) to map broker S5 retention."""
    windows = [
        (label, int(datetime.fromisoformat(iso_ts).timestamp()))
        for label, iso_ts in RETENTION_DISCOVERY_DATES
    ]
    report = await run_high_res_historical_probes(
        client,
        custom_windows=windows,
        active_ids=active_ids,
        timeframes=(5,),
        count=count_per_request,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    by_symbol: dict[str, dict[str, Any]] = {}
    for entry in report.get("results", []):
        sym = str(entry.get("symbol") or "UNKNOWN")
        st = str(entry.get("broker_status") or "UNKNOWN")
        slot = by_symbol.setdefault(
            sym,
            {
                "available_windows": [],
                "unavailable_windows": [],
                "error_windows": [],
                "earliest_available_utc": None,
                "latest_available_utc": None,
            },
        )
        win = str(entry.get("window") or "")
        if st == "VERIFIED_AVAILABLE":
            slot["available_windows"].append(win)
            req_ts = int(entry["requested_end_ts"])
            iso = datetime.fromtimestamp(req_ts, UTC).isoformat()
            if slot["earliest_available_utc"] is None or iso < slot["earliest_available_utc"]:
                slot["earliest_available_utc"] = iso
            if slot["latest_available_utc"] is None or iso > slot["latest_available_utc"]:
                slot["latest_available_utc"] = iso
        elif st == "EMPTY_RESPONSE":
            slot["unavailable_windows"].append(win)
        else:
            slot["error_windows"].append({"window": win, "status": st, "error": entry.get("error")})

    report["probe_type"] = "5s_retention_discovery"
    report["requested_timestamps"] = dict(RETENTION_DISCOVERY_DATES)
    report["retention_summary_by_symbol"] = by_symbol
    return report


def _subtract_covered_intervals(
    req_start: int, req_end: int, covered: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    if req_end <= req_start:
        return []
    merged: list[tuple[int, int]] = []
    for s, e in sorted(covered):
        if e <= req_start or s >= req_end:
            continue
        cs, ce = max(req_start, s), min(req_end, e)
        if merged and cs <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], ce))
        else:
            merged.append((cs, ce))
    missing: list[tuple[int, int]] = []
    cursor = req_start
    for s, e in merged:
        if s > cursor:
            missing.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < req_end:
        missing.append((cursor, req_end))
    return missing


def build_s5_incremental_acquisition_plan(
    root: Path,
    *,
    retention_report: dict[str, Any] | None = None,
    target_start_utc: str | None = None,
    target_end_utc: str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Plan missing S5 + matching M1 intervals without recollecting verified data or touching R3."""
    from iqoption_research.research.dataset_manager import ResearchDatasetManager
    from iqoption_research.research.reservations import R2_END, R3_START

    now_dt = now_utc or datetime.now(UTC)
    safe_now_ts = (int(now_dt.timestamp()) - 120) // 60 * 60
    r3_start_ts = int(datetime.fromisoformat(R3_START).timestamp())
    r2_end_ts = int(datetime.fromisoformat(R2_END).timestamp())
    max_allowed_end_ts = min(safe_now_ts, r2_end_ts, r3_start_ts)

    end_ts = (
        min(int(datetime.fromisoformat(target_end_utc).timestamp()), max_allowed_end_ts)
        if target_end_utc
        else max_allowed_end_ts
    )

    mgr = ResearchDatasetManager(root)
    snaps = mgr.list_snapshots()
    plans: dict[str, Any] = {}

    for sym in ("EURUSD", "EURUSD_OP"):
        sym_start_iso = target_start_utc
        if sym_start_iso is None and retention_report is not None:
            sym_start_iso = (
                retention_report
                .get("retention_summary_by_symbol", {})
                .get(sym, {})
                .get("earliest_available_utc")
            )
        if sym_start_iso is None:
            sym_start_iso = "2026-11-30T00:00:00+00:00"
        start_ts = int(datetime.fromisoformat(sym_start_iso).timestamp())

        s5_covered = [
            (s.manifest.from_ts, s.manifest.to_ts)
            for s in snaps
            if s.manifest.symbol == sym and s.manifest.candle_size_seconds == 5
        ]
        m1_covered = [
            (s.manifest.from_ts, s.manifest.to_ts)
            for s in snaps
            if s.manifest.symbol == sym and s.manifest.candle_size_seconds == 60
        ]
        missing_s5 = _subtract_covered_intervals(start_ts, end_ts, s5_covered)
        missing_m1 = _subtract_covered_intervals(start_ts, end_ts, m1_covered)
        plans[sym] = {
            "symbol": sym,
            "active_id": 1 if sym == "EURUSD" else 1861,
            "requested_start_utc": datetime.fromtimestamp(start_ts, UTC).isoformat(),
            "safe_end_utc": datetime.fromtimestamp(end_ts, UTC).isoformat(),
            "missing_s5_intervals": [
                {
                    "start_utc": datetime.fromtimestamp(s, UTC).isoformat(),
                    "end_utc": datetime.fromtimestamp(e, UTC).isoformat(),
                    "expected_s5_bars": (e - s) // 5,
                }
                for s, e in missing_s5
            ],
            "missing_m1_intervals": [
                {
                    "start_utc": datetime.fromtimestamp(s, UTC).isoformat(),
                    "end_utc": datetime.fromtimestamp(e, UTC).isoformat(),
                    "expected_m1_bars": (e - s) // 60,
                }
                for s, e in missing_m1
            ],
        }

    return {
        "planned_at_utc": now_dt.isoformat(),
        "r3_excluded": True,
        "safe_end_utc": datetime.fromtimestamp(end_ts, UTC).isoformat(),
        "plans_by_symbol": plans,
        "daily_incremental_workflow": [
            "1. In Data Collection, set Start UTC to last verified snapshot end_utc and End UTC to now-2m (aligned to UTC minute, strictly < R3).",
            "2. Collect M1 for EURUSD and EURUSD_OP (matching native M1 references), verify integrity, and register snapshots.",
            "3. Switch Timeframe to 5 (S5 - 5 Seconds), select EURUSD + EURUSD_OP, and run backfill for the same completed window.",
            "4. Run Verify 5s vs M1 for both instruments to confirm cross-resolution consistency before AI Research.",
        ],
    }


@dataclass(frozen=True, slots=True)
class LiveUpdateRecord:
    """Single passive candle-generated update observation."""

    sequence_index: int
    symbol: str
    active_id: int
    timeframe_seconds: int
    broker_from_ts: int
    broker_to_ts: int
    broker_at_ts_ns: int
    local_arrival_utc: str
    local_arrival_mono_ns: int
    open: float | None
    high: float | None
    low: float | None
    close: float
    bid: float | None
    ask: float | None
    has_original_bid: bool
    has_original_ask: bool
    has_genuine_bid_ask: bool
    volume: float | None
    is_complete: bool
    price_changed: bool
    connection_state: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _optional_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num


def _write_live_chunk(chunk_path: Path, rows: list[LiveUpdateRecord]) -> None:
    table = pa.Table.from_pylist([r.to_dict() for r in rows], schema=LIVE_OBSERVATION_SCHEMA)
    tmp_path = chunk_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.replace(chunk_path)


def _write_live_checkpoint(checkpoint_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = checkpoint_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(_sanitize(payload), indent=2), encoding="utf-8")
    tmp_path.replace(checkpoint_path)


DEFAULT_LIVE_CHUNK_SIZE: Final[int] = 500
DEFAULT_LIVE_FLUSH_INTERVAL_SECONDS: Final[float] = 60.0
DEFAULT_LIVE_MAX_SESSION_RECONNECTS: Final[int] = 8
DEFAULT_LIVE_RECONNECT_BASE_DELAY: Final[float] = 2.0
DEFAULT_LIVE_RECONNECT_MAX_DELAY: Final[float] = 60.0


def _is_non_recoverable_auth_or_policy_error(exc: Exception) -> bool:
    if isinstance(
        exc, (LoginError, TwoFactorRequiredError, TradingNotAllowedError, PermissionError)
    ):
        return True
    name = type(exc).__name__.lower()
    return "auth" in name or "login" in name or "tradingnotallowed" in name or "policy" in name


def verify_live_observation_session(session_dir: Path) -> dict[str, Any]:
    """Verify integrity, readability, and sequence continuity of a persisted live session."""
    ckpt_path = session_dir / "checkpoint.json"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    chunk_files = list(ckpt.get("chunk_files") or [])
    total_rows = 0
    expected_seq = 1
    sequence_gaps = 0
    prev_mono_ns: int | None = None
    mono_backwards = 0
    for name in chunk_files:
        p = session_dir / name
        tbl = pq.read_table(p)
        rows = tbl.to_pylist()
        total_rows += len(rows)
        for row in rows:
            seq = int(row["sequence_index"])
            if seq != expected_seq:
                sequence_gaps += 1
            expected_seq = seq + 1
            mono_ns = int(row["local_arrival_mono_ns"])
            if prev_mono_ns is not None and mono_ns < prev_mono_ns:
                mono_backwards += 1
            prev_mono_ns = mono_ns
    expected_total = int(ckpt.get("total_updates") or 0)
    return {
        "session_id": ckpt.get("session_id"),
        "status": ckpt.get("status"),
        "chunk_count": len(chunk_files),
        "expected_rows": expected_total,
        "persisted_rows": total_rows,
        "row_count_matches": total_rows == expected_total,
        "sequence_gaps": sequence_gaps,
        "mono_backwards": mono_backwards,
        "integrity_ok": (
            total_rows == expected_total and sequence_gaps == 0 and mono_backwards == 0
        ),
    }


async def observe_live_candle_updates(
    client: Any,
    *,
    active_id: int = 1,
    size: int = 60,
    duration_seconds: int = DEFAULT_LIVE_OBSERVATION_SECONDS,
    root: Path | None = None,
    session_id: str | None = None,
    chunk_size: int = DEFAULT_LIVE_CHUNK_SIZE,
    flush_interval_seconds: float = DEFAULT_LIVE_FLUSH_INTERVAL_SECONDS,
    reconnect_factory: (
        Callable[[], Awaitable[tuple[Any, Callable[[], Awaitable[None]] | None]]] | None
    ) = None,
    max_session_reconnects: int = DEFAULT_LIVE_MAX_SESSION_RECONNECTS,
    reconnect_base_delay: float = DEFAULT_LIVE_RECONNECT_BASE_DELAY,
    reconnect_max_delay: float = DEFAULT_LIVE_RECONNECT_MAX_DELAY,
    progress_cb: Callable[[int, int, str], None] | None = None,
    status_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Passively observe candle-generated updates with bounded reconnect and chunked Parquet persistence.

    Maximum potential unflushed data window during normal operation is bounded by
    `flush_interval_seconds` (default 60.0s) or `chunk_size` (default 500 records),
    whichever occurs first; disconnects, errors, cancellations, and completion flush immediately.
    """
    active_client = client
    active_client.assert_read_only()
    ws = getattr(active_client, "_ws", None)
    if ws is None or not ws.is_authenticated:
        raise ConnectionError("Client must be connected and authenticated before live observation.")
    if (
        active_id not in HIGH_RES_DIAGNOSTIC_ACTIVE_IDS
        or size not in HIGH_RES_DIAGNOSTIC_TIMEFRAMES
    ):
        raise ValueError(f"Unsupported live observation target: active_id={active_id}, size={size}")

    bounded_dur = max(1, min(int(duration_seconds), MAX_LIVE_OBSERVATION_SECONDS))
    bounded_chunk_size = max(1, int(chunk_size))
    bounded_flush_interval = max(1.0, float(flush_interval_seconds))
    symbol = "EURUSD" if active_id == 1 else "EURUSD_OP"
    resolved_session_id = (
        session_id or f"live_{symbol.lower()}_{size}s_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    )
    session_dir: Path | None = None
    checkpoint_path: Path | None = None
    if root is not None:
        session_dir = root / DEFAULT_LIVE_OBSERVATIONS_DIR / resolved_session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = session_dir / "checkpoint.json"

    queue = ws.subscribe_candles(active_id, size)
    sub_frame = build_candle_subscription_frame(active_id, size)
    await ws.send(MSG_SUBSCRIBE, sub_frame, high_res_diagnostic=True)

    sample_records: list[LiveUpdateRecord] = []
    pending_chunk: list[LiveUpdateRecord] = []
    chunk_files: list[str] = []
    updates_per_minute: dict[str, int] = {}
    prev_close_by_from: dict[int, float] = {}
    recent_keys: set[tuple[int, int, float, float | None, float | None]] = set()
    recent_key_order: list[tuple[int, int, float, float | None, float | None]] = []
    outage_events: list[dict[str, Any]] = []
    reconnect_attempt_records: list[dict[str, Any]] = []
    owned_cleanups: list[Callable[[], Awaitable[None]]] = []

    started_at_utc = datetime.now(UTC).isoformat()
    start_mono = time.monotonic()
    last_flush_mono = start_mono
    deadline = start_mono + bounded_dur
    status = "OBSERVATION_COMPLETE"
    error_msg: str | None = None
    last_received_utc: str | None = None
    conn_state = str(
        getattr(ws, "connection_state", "AUTHENTICATED" if ws.is_authenticated else "UNKNOWN")
    )

    total_updates = 0
    persisted_updates = 0
    partial_updates_count = 0
    completed_updates_count = 0
    price_change_updates_count = 0
    genuine_bid_ask_updates_count = 0
    has_original_bid_count = 0
    has_original_ask_count = 0
    duplicate_updates_suppressed = 0
    stream_identity_mismatches = 0
    session_reconnect_attempts = 0
    session_reconnect_successes = 0

    def _emit_status(cur_status: str) -> None:
        now_m = time.monotonic()
        elapsed_s = min(int(now_m - start_mono), bounded_dur)
        rem_s = max(0, bounded_dur - elapsed_s)
        pct = round(min(100.0, (elapsed_s / bounded_dur) * 100.0), 1)
        if progress_cb is not None:
            progress_cb(
                elapsed_s,
                bounded_dur,
                f"Observing {symbol} ({active_id}) {size}s: {total_updates} updates",
            )
        if status_cb is not None:
            status_cb({
                "status": cur_status,
                "elapsed_seconds": elapsed_s,
                "remaining_seconds": rem_s,
                "duration_seconds": bounded_dur,
                "progress_pct": pct,
                "total_updates": total_updates,
                "persisted_updates": persisted_updates,
                "connection_state": conn_state,
                "reconnect_attempts": session_reconnect_attempts,
                "reconnect_successes": session_reconnect_successes,
                "last_received_utc": last_received_utc,
            })

    def _flush_pending(current_status: str) -> None:
        nonlocal last_flush_mono, persisted_updates
        if session_dir is None or checkpoint_path is None:
            pending_chunk.clear()
            return
        if pending_chunk:
            chunk_name = f"part_{len(chunk_files):04d}.parquet"
            _write_live_chunk(session_dir / chunk_name, pending_chunk)
            chunk_files.append(chunk_name)
            persisted_updates += len(pending_chunk)
            pending_chunk.clear()
        last_flush_mono = time.monotonic()
        telemetry_snap = (
            active_client.stream_candle_telemetry()
            if hasattr(active_client, "stream_candle_telemetry")
            else {}
        )
        _write_live_checkpoint(
            checkpoint_path,
            {
                "session_id": resolved_session_id,
                "symbol": symbol,
                "active_id": active_id,
                "timeframe_seconds": size,
                "duration_seconds": bounded_dur,
                "chunk_size_limit": bounded_chunk_size,
                "flush_interval_seconds": bounded_flush_interval,
                "max_unflushed_window_seconds": bounded_flush_interval,
                "status": current_status,
                "started_at_utc": started_at_utc,
                "updated_at_utc": datetime.now(UTC).isoformat(),
                "last_received_utc": last_received_utc,
                "total_updates": total_updates,
                "persisted_updates": persisted_updates,
                "partial_updates_count": partial_updates_count,
                "completed_updates_count": completed_updates_count,
                "price_change_updates_count": price_change_updates_count,
                "genuine_bid_ask_updates_count": genuine_bid_ask_updates_count,
                "has_original_bid_count": has_original_bid_count,
                "has_original_ask_count": has_original_ask_count,
                "duplicate_updates_suppressed": duplicate_updates_suppressed,
                "stream_identity_mismatches": stream_identity_mismatches,
                "session_reconnect_attempts": session_reconnect_attempts,
                "session_reconnect_successes": session_reconnect_successes,
                "outage_events": outage_events,
                "reconnect_attempt_records": reconnect_attempt_records,
                "chunk_files": list(chunk_files),
                "telemetry": telemetry_snap,
                "error": error_msg,
            },
        )

    async def _sleep_with_cancel(delay_s: float) -> bool:
        end_sleep = min(deadline, time.monotonic() + max(0.0, delay_s))
        while time.monotonic() < end_sleep:
            if cancel_check is not None and cancel_check():
                return False
            await asyncio.sleep(min(0.1, max(0.01, end_sleep - time.monotonic())))
        return time.monotonic() < deadline

    async def _attempt_session_recovery(disconnect_exc: Exception) -> bool:
        nonlocal active_client, ws, queue, conn_state, status, error_msg
        nonlocal session_reconnect_attempts, session_reconnect_successes

        _flush_pending("RECONNECTING")
        disconnected_at_utc = datetime.now(UTC).isoformat()
        disconnected_mono = time.monotonic()
        conn_state = "RECONNECTING"
        _emit_status("RECONNECTING")

        if _is_non_recoverable_auth_or_policy_error(disconnect_exc):
            status = "OBSERVATION_FAILED"
            error_msg = f"{type(disconnect_exc).__name__}: {disconnect_exc}"
            outage_events.append({
                "disconnected_at_utc": disconnected_at_utc,
                "recovered_at_utc": None,
                "outage_duration_seconds": 0.0,
                "reason": error_msg,
                "recovered": False,
            })
            return False

        if reconnect_factory is None:
            status = "OBSERVATION_FAILED"
            error_msg = f"{type(disconnect_exc).__name__}: {disconnect_exc}"
            outage_events.append({
                "disconnected_at_utc": disconnected_at_utc,
                "recovered_at_utc": None,
                "outage_duration_seconds": 0.0,
                "reason": error_msg,
                "recovered": False,
            })
            return False

        for retry_idx in range(1, max_session_reconnects + 1):
            if cancel_check is not None and cancel_check():
                status = "CANCELLED"
                return False
            if time.monotonic() >= deadline:
                status = "OBSERVATION_COMPLETE"
                return False

            session_reconnect_attempts += 1
            delay = compute_backoff(
                retry_idx,
                base_delay=reconnect_base_delay,
                max_delay=reconnect_max_delay,
                jitter=0.1,
            )
            _emit_status("RECONNECTING")
            if not await _sleep_with_cancel(delay):
                status = (
                    "CANCELLED"
                    if (cancel_check is not None and cancel_check())
                    else "OBSERVATION_COMPLETE"
                )
                return False

            try:
                new_client, new_cleanup = await reconnect_factory()
                if new_cleanup is not None:
                    owned_cleanups.append(new_cleanup)
                new_client.assert_read_only()
                new_ws = getattr(new_client, "_ws", None)
                if new_ws is None or not new_ws.is_authenticated:
                    raise LoginError("Reconnected client is not authenticated.")
                new_queue = new_ws.subscribe_candles(active_id, size)
                await new_ws.send(MSG_SUBSCRIBE, sub_frame, high_res_diagnostic=True)

                if ws is not None:
                    with contextlib.suppress(Exception):
                        ws.unsubscribe_candles(active_id, size)
                active_client = new_client
                ws = new_ws
                queue = new_queue
                conn_state = str(getattr(ws, "connection_state", "AUTHENTICATED"))
                session_reconnect_successes += 1
                recovered_utc = datetime.now(UTC).isoformat()
                outage_s = round(time.monotonic() - disconnected_mono, 3)
                outage_events.append({
                    "disconnected_at_utc": disconnected_at_utc,
                    "recovered_at_utc": recovered_utc,
                    "outage_duration_seconds": outage_s,
                    "reason": f"{type(disconnect_exc).__name__}: {disconnect_exc}",
                    "recovered": True,
                })
                reconnect_attempt_records.append({
                    "attempt": session_reconnect_attempts,
                    "at_utc": recovered_utc,
                    "outcome": "RECOVERED",
                    "error": None,
                })
                _emit_status("IN_PROGRESS")
                _flush_pending("IN_PROGRESS")
                return True
            except Exception as rec_exc:  # noqa: BLE001
                rec_err = f"{type(rec_exc).__name__}: {rec_exc}"
                reconnect_attempt_records.append({
                    "attempt": session_reconnect_attempts,
                    "at_utc": datetime.now(UTC).isoformat(),
                    "outcome": "FAILED",
                    "error": rec_err,
                })
                if _is_non_recoverable_auth_or_policy_error(rec_exc):
                    status = "OBSERVATION_FAILED"
                    error_msg = rec_err
                    outage_events.append({
                        "disconnected_at_utc": disconnected_at_utc,
                        "recovered_at_utc": None,
                        "outage_duration_seconds": round(time.monotonic() - disconnected_mono, 3),
                        "reason": rec_err,
                        "recovered": False,
                    })
                    return False

        status = "OBSERVATION_FAILED"
        error_msg = (
            f"Session reconnection exhausted after {max_session_reconnects} attempts "
            f"(trigger={type(disconnect_exc).__name__}: {disconnect_exc})"
        )
        outage_events.append({
            "disconnected_at_utc": disconnected_at_utc,
            "recovered_at_utc": None,
            "outage_duration_seconds": round(time.monotonic() - disconnected_mono, 3),
            "reason": error_msg,
            "recovered": False,
        })
        return False

    try:
        while time.monotonic() < deadline:
            if cancel_check is not None and cancel_check():
                status = "CANCELLED"
                break
            _emit_status("IN_PROGRESS")
            remaining = max(0.05, min(1.0, deadline - time.monotonic()))
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=remaining)
            except TimeoutError:
                if (
                    session_dir is not None
                    and pending_chunk
                    and (time.monotonic() - last_flush_mono) >= bounded_flush_interval
                ):
                    _flush_pending("IN_PROGRESS")
                continue
            if isinstance(payload, Exception):
                if await _attempt_session_recovery(payload):
                    continue
                break
            raw = parse_candle_generated({"name": "candle-generated", "msg": payload})
            if raw is None:
                continue
            raw_aid = raw.get("active_id")
            raw_size = raw.get("size")
            if (raw_aid is not None and int(raw_aid) != active_id) or (
                raw_size is not None and int(raw_size) != size
            ):
                stream_identity_mismatches += 1
                continue
            arrival_ns = time.monotonic_ns()
            arrival_utc = datetime.now(UTC).isoformat()
            try:
                f_ts = int(raw["from"])
                t_ts = int(raw.get("to") or (f_ts + size))
                at_ns = int(raw.get("at") or 0)
                close_val = float(raw["close"])
            except (KeyError, TypeError, ValueError):
                continue

            bid_val = _optional_float(raw.get("bid"))
            ask_val = _optional_float(raw.get("ask"))
            dedup_key = (f_ts, at_ns, close_val, bid_val, ask_val)
            if dedup_key in recent_keys:
                duplicate_updates_suppressed += 1
                continue
            recent_keys.add(dedup_key)
            recent_key_order.append(dedup_key)
            if len(recent_key_order) > 512:
                old_key = recent_key_order.pop(0)
                recent_keys.discard(old_key)

            server_ns = getattr(ws, "server_time_ns", None)
            is_comp = bool(t_ts * 1_000_000_000 <= server_ns) if server_ns is not None else False
            prev_c = prev_close_by_from.get(f_ts)
            p_changed = prev_c is not None and abs(close_val - prev_c) > 1e-12
            prev_close_by_from[f_ts] = close_val

            has_orig_bid = bid_val is not None
            has_orig_ask = ask_val is not None
            genuine_ba = _has_genuine_bid_ask(raw)
            conn_state = str(
                getattr(
                    ws, "connection_state", "AUTHENTICATED" if ws.is_authenticated else "UNKNOWN"
                )
            )
            last_received_utc = arrival_utc

            total_updates += 1
            if is_comp:
                completed_updates_count += 1
            else:
                partial_updates_count += 1
            if p_changed:
                price_change_updates_count += 1
            if genuine_ba:
                genuine_bid_ask_updates_count += 1
            if has_orig_bid:
                has_original_bid_count += 1
            if has_orig_ask:
                has_original_ask_count += 1

            minute_bucket = str(f_ts)
            updates_per_minute[minute_bucket] = updates_per_minute.get(minute_bucket, 0) + 1

            rec = LiveUpdateRecord(
                sequence_index=total_updates,
                symbol=symbol,
                active_id=active_id,
                timeframe_seconds=size,
                broker_from_ts=f_ts,
                broker_to_ts=t_ts,
                broker_at_ts_ns=at_ns,
                local_arrival_utc=arrival_utc,
                local_arrival_mono_ns=arrival_ns,
                open=_optional_float(raw.get("open")),
                high=_optional_float(raw.get("max")),
                low=_optional_float(raw.get("min")),
                close=close_val,
                bid=bid_val,
                ask=ask_val,
                has_original_bid=has_orig_bid,
                has_original_ask=has_orig_ask,
                has_genuine_bid_ask=genuine_ba,
                volume=_optional_float(raw.get("volume")),
                is_complete=is_comp,
                price_changed=p_changed,
                connection_state=conn_state,
            )
            if len(sample_records) < 50:
                sample_records.append(rec)
            pending_chunk.append(rec)
            if len(pending_chunk) >= bounded_chunk_size or (
                session_dir is not None
                and (time.monotonic() - last_flush_mono) >= bounded_flush_interval
            ):
                _flush_pending("IN_PROGRESS")
    finally:
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.send(MSG_UNSUBSCRIBE, sub_frame, high_res_diagnostic=True)
            with contextlib.suppress(Exception):
                ws.unsubscribe_candles(active_id, size)
        for cleanup_fn in owned_cleanups:
            with contextlib.suppress(Exception):
                await cleanup_fn()
        if status == "OBSERVATION_COMPLETE" and total_updates == 0:
            status = "EMPTY_OBSERVATION"
        with contextlib.suppress(Exception):
            _flush_pending(status)
        _emit_status(status)

    telemetry = (
        active_client.stream_candle_telemetry()
        if hasattr(active_client, "stream_candle_telemetry")
        else {}
    )
    return {
        "observed_at_utc": datetime.now(UTC).isoformat(),
        "status": status,
        "session_id": resolved_session_id,
        "session_dir": str(session_dir) if session_dir is not None else None,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "chunk_files": list(chunk_files),
        "chunk_size_limit": bounded_chunk_size,
        "flush_interval_seconds": bounded_flush_interval,
        "max_unflushed_window_seconds": bounded_flush_interval,
        "symbol": symbol,
        "active_id": active_id,
        "timeframe_seconds": size,
        "duration_seconds": bounded_dur,
        "total_updates": total_updates,
        "persisted_updates": persisted_updates,
        "partial_updates_count": partial_updates_count,
        "completed_updates_count": completed_updates_count,
        "price_change_updates_count": price_change_updates_count,
        "genuine_bid_ask_updates_count": genuine_bid_ask_updates_count,
        "has_original_bid_count": has_original_bid_count,
        "has_original_ask_count": has_original_ask_count,
        "duplicate_updates_suppressed": duplicate_updates_suppressed,
        "stream_identity_mismatches": stream_identity_mismatches,
        "session_reconnect_attempts": session_reconnect_attempts,
        "session_reconnect_successes": session_reconnect_successes,
        "outage_events": outage_events,
        "reconnect_attempt_records": reconnect_attempt_records,
        "last_received_utc": last_received_utc,
        "updates_per_minute": updates_per_minute,
        "telemetry": telemetry,
        "error": error_msg,
        "sample_updates": [r.to_dict() for r in sample_records],
        "note": (
            "Passive candle-generated observation only. Repeated intraminute updates are NOT "
            "independent completed candles or a tick stream; fallback bid/ask are excluded; "
            "missing outage intervals are never fabricated."
        ),
    }


@dataclass
class _SyncStreamState:
    active_id: int
    symbol: str
    size: int
    session_id: str
    sub_frame: dict[str, Any]
    queue: asyncio.Queue[Any]
    session_dir: Path | None
    checkpoint_path: Path | None
    pending_chunk: list[LiveUpdateRecord] = field(default_factory=list)
    chunk_files: list[str] = field(default_factory=list)
    chunk_sha256s: dict[str, str] = field(default_factory=dict)
    updates_per_minute: dict[str, int] = field(default_factory=dict)
    prev_close_by_from: dict[int, float] = field(default_factory=dict)
    recent_keys: set[tuple[int, int, float, float | None, float | None]] = field(
        default_factory=set
    )
    recent_key_order: list[tuple[int, int, float, float | None, float | None]] = field(
        default_factory=list
    )
    sample_records: list[LiveUpdateRecord] = field(default_factory=list)
    last_received_utc: str | None = None
    total_updates: int = 0
    persisted_updates: int = 0
    partial_updates_count: int = 0
    completed_updates_count: int = 0
    price_change_updates_count: int = 0
    genuine_bid_ask_updates_count: int = 0
    has_original_bid_count: int = 0
    has_original_ask_count: int = 0
    duplicate_updates_suppressed: int = 0
    stream_identity_mismatches: int = 0


def _sha256_bytes_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


async def observe_synchronized_live_candles(
    client: Any,
    *,
    active_ids: tuple[int, ...] = (1, 1861),
    size: int = 60,
    duration_seconds: int = DEFAULT_LIVE_OBSERVATION_SECONDS,
    root: Path | None = None,
    campaign_id: str | None = None,
    chunk_size: int = DEFAULT_LIVE_CHUNK_SIZE,
    flush_interval_seconds: float = DEFAULT_LIVE_FLUSH_INTERVAL_SECONDS,
    reconnect_factory: (
        Callable[[], Awaitable[tuple[Any, Callable[[], Awaitable[None]] | None]]] | None
    ) = None,
    max_session_reconnects: int = DEFAULT_LIVE_MAX_SESSION_RECONNECTS,
    reconnect_base_delay: float = DEFAULT_LIVE_RECONNECT_BASE_DELAY,
    reconnect_max_delay: float = DEFAULT_LIVE_RECONNECT_MAX_DELAY,
    progress_cb: Callable[[int, int, str], None] | None = None,
    status_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Simultaneously observe multiple instruments on one authenticated read-only session."""
    import hashlib as _hl  # noqa: F401 - ensure hashlib available

    active_client = client
    active_client.assert_read_only()
    ws = getattr(active_client, "_ws", None)
    if ws is None or not ws.is_authenticated:
        raise ConnectionError("Client must be connected and authenticated before live observation.")
    if size not in HIGH_RES_DIAGNOSTIC_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe size={size}")
    if len(active_ids) < 2 or any(aid not in HIGH_RES_DIAGNOSTIC_ACTIVE_IDS for aid in active_ids):
        raise ValueError(f"Unsupported synchronized active_ids={active_ids}")

    bounded_dur = max(1, min(int(duration_seconds), MAX_LIVE_OBSERVATION_SECONDS))
    bounded_chunk_size = max(1, int(chunk_size))
    bounded_flush_interval = max(1.0, float(flush_interval_seconds))
    resolved_campaign_id = (
        campaign_id
        or f"sync_eurusd_eurusd_op_{size}s_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    )
    campaign_dir: Path | None = None
    manifest_path: Path | None = None
    if root is not None:
        campaign_dir = root / DEFAULT_LIVE_OBSERVATIONS_DIR / resolved_campaign_id
        campaign_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = campaign_dir / "campaign_manifest.json"

    states: dict[int, _SyncStreamState] = {}
    for aid in active_ids:
        sym = "EURUSD" if aid == 1 else "EURUSD_OP"
        s_dir = (campaign_dir / sym.lower()) if campaign_dir is not None else None
        if s_dir is not None:
            s_dir.mkdir(parents=True, exist_ok=True)
        sub_frame = build_candle_subscription_frame(aid, size)
        q = ws.subscribe_candles(aid, size)
        await ws.send(MSG_SUBSCRIBE, sub_frame, high_res_diagnostic=True)
        states[aid] = _SyncStreamState(
            active_id=aid,
            symbol=sym,
            size=size,
            session_id=f"{resolved_campaign_id}_{sym.lower()}",
            sub_frame=sub_frame,
            queue=q,
            session_dir=s_dir,
            checkpoint_path=(s_dir / "checkpoint.json") if s_dir is not None else None,
        )

    started_at_utc = datetime.now(UTC).isoformat()
    start_mono = time.monotonic()
    last_flush_mono = start_mono
    deadline = start_mono + bounded_dur
    status = "OBSERVATION_COMPLETE"
    error_msg: str | None = None
    conn_state = str(
        getattr(ws, "connection_state", "AUTHENTICATED" if ws.is_authenticated else "UNKNOWN")
    )
    outage_events: list[dict[str, Any]] = []
    reconnect_attempt_records: list[dict[str, Any]] = []
    owned_cleanups: list[Callable[[], Awaitable[None]]] = []
    session_reconnect_attempts = 0
    session_reconnect_successes = 0
    recovery_lock = asyncio.Lock()
    stop_event = asyncio.Event()

    def _emit_status(cur_status: str) -> None:
        now_m = time.monotonic()
        elapsed_s = min(int(now_m - start_mono), bounded_dur)
        rem_s = max(0, bounded_dur - elapsed_s)
        pct = round(min(100.0, (elapsed_s / bounded_dur) * 100.0), 1)
        by_inst = {
            str(aid): {
                "symbol": st.symbol,
                "total_updates": st.total_updates,
                "persisted_updates": st.persisted_updates,
                "last_received_utc": st.last_received_utc,
            }
            for aid, st in states.items()
        }
        tot_u = sum(st.total_updates for st in states.values())
        tot_p = sum(st.persisted_updates for st in states.values())
        if progress_cb is not None:
            parts = ", ".join(f"{st.symbol}={st.total_updates}" for st in states.values())
            progress_cb(elapsed_s, bounded_dur, f"Sync {size}s: {parts}")
        if status_cb is not None:
            status_cb({
                "status": cur_status,
                "campaign_id": resolved_campaign_id,
                "elapsed_seconds": elapsed_s,
                "remaining_seconds": rem_s,
                "duration_seconds": bounded_dur,
                "progress_pct": pct,
                "total_updates": tot_u,
                "persisted_updates": tot_p,
                "by_instrument": by_inst,
                "connection_state": conn_state,
                "reconnect_attempts": session_reconnect_attempts,
                "reconnect_successes": session_reconnect_successes,
            })

    def _flush_all(current_status: str) -> None:
        nonlocal last_flush_mono
        telemetry_snap = (
            active_client.stream_candle_telemetry()
            if hasattr(active_client, "stream_candle_telemetry")
            else {}
        )
        for st in states.values():
            if st.session_dir is None or st.checkpoint_path is None:
                st.pending_chunk.clear()
                continue
            if st.pending_chunk:
                chunk_name = f"part_{len(st.chunk_files):04d}.parquet"
                chunk_path = st.session_dir / chunk_name
                _write_live_chunk(chunk_path, st.pending_chunk)
                st.chunk_files.append(chunk_name)
                st.chunk_sha256s[chunk_name] = _sha256_bytes_file(chunk_path)
                st.persisted_updates += len(st.pending_chunk)
                st.pending_chunk.clear()
            _write_live_checkpoint(
                st.checkpoint_path,
                {
                    "campaign_id": resolved_campaign_id,
                    "session_id": st.session_id,
                    "symbol": st.symbol,
                    "active_id": st.active_id,
                    "timeframe_seconds": size,
                    "duration_seconds": bounded_dur,
                    "status": current_status,
                    "started_at_utc": started_at_utc,
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                    "last_received_utc": st.last_received_utc,
                    "total_updates": st.total_updates,
                    "persisted_updates": st.persisted_updates,
                    "partial_updates_count": st.partial_updates_count,
                    "completed_updates_count": st.completed_updates_count,
                    "price_change_updates_count": st.price_change_updates_count,
                    "genuine_bid_ask_updates_count": st.genuine_bid_ask_updates_count,
                    "has_original_bid_count": st.has_original_bid_count,
                    "has_original_ask_count": st.has_original_ask_count,
                    "duplicate_updates_suppressed": st.duplicate_updates_suppressed,
                    "stream_identity_mismatches": st.stream_identity_mismatches,
                    "session_reconnect_attempts": session_reconnect_attempts,
                    "session_reconnect_successes": session_reconnect_successes,
                    "chunk_files": list(st.chunk_files),
                    "telemetry": telemetry_snap,
                    "error": error_msg,
                },
            )
        last_flush_mono = time.monotonic()

    async def _sleep_with_cancel(delay_s: float) -> bool:
        end_sleep = min(deadline, time.monotonic() + max(0.0, delay_s))
        while time.monotonic() < end_sleep:
            if cancel_check is not None and cancel_check():
                return False
            await asyncio.sleep(min(0.1, max(0.01, end_sleep - time.monotonic())))
        return time.monotonic() < deadline

    async def _attempt_shared_recovery(disconnect_exc: Exception) -> bool:
        nonlocal active_client, ws, conn_state, status, error_msg
        nonlocal session_reconnect_attempts, session_reconnect_successes
        async with recovery_lock:
            if stop_event.is_set():
                return False
            _flush_all("RECONNECTING")
            disconnected_at_utc = datetime.now(UTC).isoformat()
            disconnected_mono = time.monotonic()
            conn_state = "RECONNECTING"
            _emit_status("RECONNECTING")

            if (
                _is_non_recoverable_auth_or_policy_error(disconnect_exc)
                or reconnect_factory is None
            ):
                status = "OBSERVATION_FAILED"
                error_msg = f"{type(disconnect_exc).__name__}: {disconnect_exc}"
                outage_events.append({
                    "disconnected_at_utc": disconnected_at_utc,
                    "recovered_at_utc": None,
                    "outage_duration_seconds": 0.0,
                    "reason": error_msg,
                    "recovered": False,
                })
                stop_event.set()
                return False

            for retry_idx in range(1, max_session_reconnects + 1):
                if cancel_check is not None and cancel_check():
                    status = "CANCELLED"
                    stop_event.set()
                    return False
                if time.monotonic() >= deadline:
                    status = "OBSERVATION_COMPLETE"
                    stop_event.set()
                    return False
                session_reconnect_attempts += 1
                delay = compute_backoff(
                    retry_idx,
                    base_delay=reconnect_base_delay,
                    max_delay=reconnect_max_delay,
                    jitter=0.1,
                )
                _emit_status("RECONNECTING")
                if not await _sleep_with_cancel(delay):
                    status = (
                        "CANCELLED"
                        if (cancel_check is not None and cancel_check())
                        else "OBSERVATION_COMPLETE"
                    )
                    stop_event.set()
                    return False
                try:
                    new_client, new_cleanup = await reconnect_factory()
                    if new_cleanup is not None:
                        owned_cleanups.append(new_cleanup)
                    new_client.assert_read_only()
                    new_ws = getattr(new_client, "_ws", None)
                    if new_ws is None or not new_ws.is_authenticated:
                        raise LoginError("Reconnected client is not authenticated.")
                    new_queues: dict[int, asyncio.Queue[Any]] = {}
                    for aid, st in states.items():
                        new_queues[aid] = new_ws.subscribe_candles(aid, size)
                        await new_ws.send(MSG_SUBSCRIBE, st.sub_frame, high_res_diagnostic=True)
                    if ws is not None:
                        for aid in states:
                            with contextlib.suppress(Exception):
                                ws.unsubscribe_candles(aid, size)
                    active_client = new_client
                    ws = new_ws
                    for aid, st in states.items():
                        st.queue = new_queues[aid]
                    conn_state = str(getattr(ws, "connection_state", "AUTHENTICATED"))
                    session_reconnect_successes += 1
                    recovered_utc = datetime.now(UTC).isoformat()
                    outage_events.append({
                        "disconnected_at_utc": disconnected_at_utc,
                        "recovered_at_utc": recovered_utc,
                        "outage_duration_seconds": round(time.monotonic() - disconnected_mono, 3),
                        "reason": f"{type(disconnect_exc).__name__}: {disconnect_exc}",
                        "recovered": True,
                    })
                    reconnect_attempt_records.append({
                        "attempt": session_reconnect_attempts,
                        "at_utc": recovered_utc,
                        "outcome": "RECOVERED",
                        "error": None,
                    })
                    _emit_status("IN_PROGRESS")
                    _flush_all("IN_PROGRESS")
                    return True
                except Exception as rec_exc:  # noqa: BLE001
                    rec_err = f"{type(rec_exc).__name__}: {rec_exc}"
                    reconnect_attempt_records.append({
                        "attempt": session_reconnect_attempts,
                        "at_utc": datetime.now(UTC).isoformat(),
                        "outcome": "FAILED",
                        "error": rec_err,
                    })
                    if _is_non_recoverable_auth_or_policy_error(rec_exc):
                        status = "OBSERVATION_FAILED"
                        error_msg = rec_err
                        stop_event.set()
                        return False

            status = "OBSERVATION_FAILED"
            error_msg = (
                f"Session reconnection exhausted after {max_session_reconnects} attempts "
                f"(trigger={type(disconnect_exc).__name__}: {disconnect_exc})"
            )
            stop_event.set()
            return False

    async def _consume_stream(st: _SyncStreamState) -> None:
        nonlocal status
        while not stop_event.is_set() and time.monotonic() < deadline:
            if cancel_check is not None and cancel_check():
                status = "CANCELLED"
                stop_event.set()
                break
            remaining = max(0.05, min(0.5, deadline - time.monotonic()))
            try:
                payload = await asyncio.wait_for(st.queue.get(), timeout=remaining)
            except TimeoutError:
                if (
                    campaign_dir is not None
                    and any(s.pending_chunk for s in states.values())
                    and (time.monotonic() - last_flush_mono) >= bounded_flush_interval
                ):
                    _flush_all("IN_PROGRESS")
                _emit_status("IN_PROGRESS")
                continue
            if isinstance(payload, Exception):
                if await _attempt_shared_recovery(payload):
                    continue
                break
            raw = parse_candle_generated({"name": "candle-generated", "msg": payload})
            if raw is None:
                continue
            raw_aid = raw.get("active_id")
            raw_size = raw.get("size")
            if (raw_aid is not None and int(raw_aid) != st.active_id) or (
                raw_size is not None and int(raw_size) != size
            ):
                st.stream_identity_mismatches += 1
                continue
            arrival_ns = time.monotonic_ns()
            arrival_utc = datetime.now(UTC).isoformat()
            try:
                f_ts = int(raw["from"])
                t_ts = int(raw.get("to") or (f_ts + size))
                at_ns = int(raw.get("at") or 0)
                close_val = float(raw["close"])
            except (KeyError, TypeError, ValueError):
                continue

            bid_val = _optional_float(raw.get("bid"))
            ask_val = _optional_float(raw.get("ask"))
            dedup_key = (f_ts, at_ns, close_val, bid_val, ask_val)
            if dedup_key in st.recent_keys:
                st.duplicate_updates_suppressed += 1
                continue
            st.recent_keys.add(dedup_key)
            st.recent_key_order.append(dedup_key)
            if len(st.recent_key_order) > 512:
                st.recent_keys.discard(st.recent_key_order.pop(0))

            server_ns = getattr(ws, "server_time_ns", None)
            is_comp = bool(t_ts * 1_000_000_000 <= server_ns) if server_ns is not None else False
            prev_c = st.prev_close_by_from.get(f_ts)
            p_changed = prev_c is not None and abs(close_val - prev_c) > 1e-12
            st.prev_close_by_from[f_ts] = close_val

            has_orig_bid = bid_val is not None
            has_orig_ask = ask_val is not None
            genuine_ba = _has_genuine_bid_ask(raw)
            cur_conn = str(
                getattr(
                    ws, "connection_state", "AUTHENTICATED" if ws.is_authenticated else "UNKNOWN"
                )
            )
            st.last_received_utc = arrival_utc
            st.total_updates += 1
            if is_comp:
                st.completed_updates_count += 1
            else:
                st.partial_updates_count += 1
            if p_changed:
                st.price_change_updates_count += 1
            if genuine_ba:
                st.genuine_bid_ask_updates_count += 1
            if has_orig_bid:
                st.has_original_bid_count += 1
            if has_orig_ask:
                st.has_original_ask_count += 1
            st.updates_per_minute[str(f_ts)] = st.updates_per_minute.get(str(f_ts), 0) + 1

            rec = LiveUpdateRecord(
                sequence_index=st.total_updates,
                symbol=st.symbol,
                active_id=st.active_id,
                timeframe_seconds=size,
                broker_from_ts=f_ts,
                broker_to_ts=t_ts,
                broker_at_ts_ns=at_ns,
                local_arrival_utc=arrival_utc,
                local_arrival_mono_ns=arrival_ns,
                open=_optional_float(raw.get("open")),
                high=_optional_float(raw.get("max")),
                low=_optional_float(raw.get("min")),
                close=close_val,
                bid=bid_val,
                ask=ask_val,
                has_original_bid=has_orig_bid,
                has_original_ask=has_orig_ask,
                has_genuine_bid_ask=genuine_ba,
                volume=_optional_float(raw.get("volume")),
                is_complete=is_comp,
                price_changed=p_changed,
                connection_state=cur_conn,
            )
            if len(st.sample_records) < 25:
                st.sample_records.append(rec)
            st.pending_chunk.append(rec)
            if len(st.pending_chunk) >= bounded_chunk_size or (
                campaign_dir is not None
                and (time.monotonic() - last_flush_mono) >= bounded_flush_interval
            ):
                _flush_all("IN_PROGRESS")
            _emit_status("IN_PROGRESS")

    try:
        await asyncio.gather(*[_consume_stream(st) for st in states.values()])
    finally:
        if ws is not None:
            for aid in states:
                with contextlib.suppress(Exception):
                    ws.unsubscribe_candles(aid, size)
        for cleanup_fn in owned_cleanups:
            with contextlib.suppress(Exception):
                await cleanup_fn()
        if status == "OBSERVATION_COMPLETE" and all(
            st.total_updates == 0 for st in states.values()
        ):
            status = "EMPTY_OBSERVATION"
        with contextlib.suppress(Exception):
            _flush_all(status)
        _emit_status(status)

    ended_at_utc = datetime.now(UTC).isoformat()
    telemetry = (
        active_client.stream_candle_telemetry()
        if hasattr(active_client, "stream_candle_telemetry")
        else {}
    )
    sessions_meta = {
        str(aid): {
            "session_id": st.session_id,
            "symbol": st.symbol,
            "active_id": aid,
            "session_dir": str(st.session_dir) if st.session_dir is not None else None,
            "checkpoint_path": str(st.checkpoint_path) if st.checkpoint_path is not None else None,
            "checkpoint_sha256": (
                _sha256_bytes_file(st.checkpoint_path)
                if st.checkpoint_path is not None and st.checkpoint_path.is_file()
                else None
            ),
            "chunk_files": list(st.chunk_files),
            "chunk_sha256s": dict(st.chunk_sha256s),
            "total_updates": st.total_updates,
            "persisted_updates": st.persisted_updates,
            "partial_updates_count": st.partial_updates_count,
            "completed_updates_count": st.completed_updates_count,
            "price_change_updates_count": st.price_change_updates_count,
            "genuine_bid_ask_updates_count": st.genuine_bid_ask_updates_count,
            "has_original_bid_count": st.has_original_bid_count,
            "has_original_ask_count": st.has_original_ask_count,
            "duplicate_updates_suppressed": st.duplicate_updates_suppressed,
            "stream_identity_mismatches": st.stream_identity_mismatches,
            "last_received_utc": st.last_received_utc,
            "updates_per_minute": st.updates_per_minute,
        }
        for aid, st in states.items()
    }
    manifest = {
        "schema_version": 1,
        "campaign_id": resolved_campaign_id,
        "campaign_dir": str(campaign_dir) if campaign_dir is not None else None,
        "status": status,
        "started_at_utc": started_at_utc,
        "ended_at_utc": ended_at_utc,
        "timeframe_seconds": size,
        "duration_seconds": bounded_dur,
        "active_ids": list(active_ids),
        "sessions": sessions_meta,
        "session_reconnect_attempts": session_reconnect_attempts,
        "session_reconnect_successes": session_reconnect_successes,
        "outage_events": outage_events,
        "reconnect_attempt_records": reconnect_attempt_records,
        "telemetry": telemetry,
        "error": error_msg,
        "execution_authority": "NONE",
        "disposition": "NO_DEMONSTRATED_EDGE",
    }
    if manifest_path is not None:
        manifest_path.write_text(json.dumps(_sanitize(manifest), indent=2), encoding="utf-8")
    return manifest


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
