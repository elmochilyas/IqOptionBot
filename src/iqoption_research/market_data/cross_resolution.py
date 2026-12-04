"""Cross-resolution consistency verification (5-second to 1-minute aggregation).

Aggregates complete groups of 12 five-second candles into 1-minute OHLCV bars
and compares them against native 1-minute observations for the same instrument.
Never merges or equates EURUSD (Spot ID 1) and EURUSD_OP (Options ID 1861).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from iqoption_research.research.dataset_manager import ResearchDatasetManager


@dataclass(frozen=True, slots=True)
class _Bar:
    from_ts: int
    to_ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float | None


def _to_bar(item: Any, default_size: int) -> _Bar:
    if isinstance(item, Mapping):
        from_ts = int(item["from_ts"] if "from_ts" in item else item["from"])
        to_ts = int(item.get("to_ts") or item.get("to") or (from_ts + default_size))
        op = float(item["open"])
        hi = float(item["high"] if "high" in item else item["max"])
        lo = float(item["low"] if "low" in item else item["min"])
        cl = float(item["close"])
        vol_raw = item.get("volume")
    else:
        from_ts = int(item.from_ts)
        to_ts = int(getattr(item, "to_ts", from_ts + default_size))
        op = float(item.open)
        hi = float(item.high)
        lo = float(item.low)
        cl = float(item.close)
        vol_raw = getattr(item, "volume", None)
    vol = float(vol_raw) if vol_raw is not None and not isinstance(vol_raw, bool) else None
    return _Bar(from_ts=from_ts, to_ts=to_ts, open=op, high=hi, low=lo, close=cl, volume=vol)


def _decimal_places(value: float) -> int:
    text = format(Decimal(str(value)).normalize(), "f")
    if "." not in text:
        return 0
    return len(text.split(".", 1)[1].rstrip("0"))


def verify_5s_to_m1_consistency(
    s5_candles: Sequence[Any],
    m1_candles: Sequence[Any],
    *,
    symbol: str,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Verify consistency between 5-second candles and native 1-minute candles."""
    s5_by_ts: dict[int, _Bar] = {}
    s5_misaligned = 0
    s5_max_decimals = 0
    for item in s5_candles:
        bar = _to_bar(item, 5)
        if bar.from_ts % 5 != 0 or (bar.to_ts - bar.from_ts) != 5:
            s5_misaligned += 1
        s5_by_ts[bar.from_ts] = bar
        s5_max_decimals = max(
            s5_max_decimals,
            _decimal_places(bar.open),
            _decimal_places(bar.high),
            _decimal_places(bar.low),
            _decimal_places(bar.close),
        )

    m1_by_ts: dict[int, _Bar] = {}
    m1_misaligned = 0
    m1_max_decimals = 0
    for item in m1_candles:
        bar = _to_bar(item, 60)
        if bar.from_ts % 60 != 0 or (bar.to_ts - bar.from_ts) != 60:
            m1_misaligned += 1
        m1_by_ts[bar.from_ts] = bar
        m1_max_decimals = max(
            m1_max_decimals,
            _decimal_places(bar.open),
            _decimal_places(bar.high),
            _decimal_places(bar.low),
            _decimal_places(bar.close),
        )

    s5_buckets: dict[int, dict[int, _Bar]] = {}
    for ts, bar in s5_by_ts.items():
        minute_ts = (ts // 60) * 60
        s5_buckets.setdefault(minute_ts, {})[ts] = bar

    complete_s5_buckets: dict[int, list[_Bar]] = {}
    incomplete_buckets_count = 0
    missing_component_candles_count = 0
    for minute_ts, group in sorted(s5_buckets.items()):
        expected = [minute_ts + k * 5 for k in range(12)]
        present = [group[t] for t in expected if t in group]
        if len(present) == 12:
            complete_s5_buckets[minute_ts] = present
        else:
            incomplete_buckets_count += 1
            missing_component_candles_count += 12 - len(present)

    matched_minutes = sorted(set(complete_s5_buckets) & set(m1_by_ts))
    s5_only_complete_minutes = sorted(set(complete_s5_buckets) - set(m1_by_ts))
    m1_only_minutes = sorted(set(m1_by_ts) - set(complete_s5_buckets))

    open_diffs: list[float] = []
    high_diffs: list[float] = []
    low_diffs: list[float] = []
    close_diffs: list[float] = []
    exact_ohlc_matches = 0
    volume_compared_count = 0
    exact_volume_matches = 0
    max_volume_diff = 0.0
    sample_mismatches: list[dict[str, Any]] = []

    for minute_ts in matched_minutes:
        bars = complete_s5_buckets[minute_ts]
        native = m1_by_ts[minute_ts]
        agg_open = bars[0].open
        agg_high = max(b.high for b in bars)
        agg_low = min(b.low for b in bars)
        agg_close = bars[-1].close

        d_open = abs(agg_open - native.open)
        d_high = abs(agg_high - native.high)
        d_low = abs(agg_low - native.low)
        d_close = abs(agg_close - native.close)
        open_diffs.append(d_open)
        high_diffs.append(d_high)
        low_diffs.append(d_low)
        close_diffs.append(d_close)

        if max(d_open, d_high, d_low, d_close) <= tolerance:
            exact_ohlc_matches += 1
        elif len(sample_mismatches) < 20:
            sample_mismatches.append({
                "minute_ts": minute_ts,
                "agg_ohlc": [agg_open, agg_high, agg_low, agg_close],
                "m1_ohlc": [native.open, native.high, native.low, native.close],
                "diffs": [d_open, d_high, d_low, d_close],
            })

        if native.volume is not None and all(b.volume is not None for b in bars):
            agg_vol = sum(b.volume for b in bars if b.volume is not None)
            v_diff = abs(agg_vol - native.volume)
            volume_compared_count += 1
            max_volume_diff = max(max_volume_diff, v_diff)
            if v_diff <= tolerance:
                exact_volume_matches += 1

    all_diffs = open_diffs + high_diffs + low_diffs + close_diffs
    status = "CONSISTENT"
    if not matched_minutes:
        status = "NO_OVERLAPPING_COMPLETE_MINUTES"
    elif exact_ohlc_matches < len(matched_minutes) or s5_misaligned or m1_misaligned:
        status = "DISCREPANCIES_DETECTED"

    return {
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "symbol": symbol,
        "status": status,
        "s5_candle_count": len(s5_by_ts),
        "m1_candle_count": len(m1_by_ts),
        "complete_s5_groups": len(complete_s5_buckets),
        "incomplete_s5_groups": incomplete_buckets_count,
        "missing_component_candles_count": missing_component_candles_count,
        "matched_minute_buckets": len(matched_minutes),
        "s5_only_complete_minutes": len(s5_only_complete_minutes),
        "m1_only_minutes": len(m1_only_minutes),
        "s5_misaligned_count": s5_misaligned,
        "m1_misaligned_count": m1_misaligned,
        "exact_ohlc_matches": exact_ohlc_matches,
        "max_open_diff": max(open_diffs) if matched_minutes else None,
        "max_high_diff": max(high_diffs) if matched_minutes else None,
        "max_low_diff": max(low_diffs) if matched_minutes else None,
        "max_close_diff": max(close_diffs) if matched_minutes else None,
        "max_ohlc_diff": max(all_diffs) if matched_minutes else None,
        "mean_ohlc_diff": (sum(all_diffs) / len(all_diffs)) if matched_minutes else None,
        "volume_compared_count": volume_compared_count,
        "exact_volume_matches": exact_volume_matches,
        "volume_discrepancies_count": volume_compared_count - exact_volume_matches,
        "max_volume_diff": max_volume_diff if volume_compared_count else None,
        "s5_max_decimal_precision": s5_max_decimals,
        "m1_max_decimal_precision": m1_max_decimals,
        "precision_diff": abs(s5_max_decimals - m1_max_decimals),
        "sample_mismatches": sample_mismatches,
    }


def _complete_s5_minute_buckets(s5_candles: Sequence[Any]) -> set[int]:
    buckets: dict[int, set[int]] = {}
    for item in s5_candles:
        bar = _to_bar(item, 5)
        minute_ts = (bar.from_ts // 60) * 60
        buckets.setdefault(minute_ts, set()).add(bar.from_ts)
    return {
        m_ts for m_ts, ts_set in buckets.items() if all((m_ts + k * 5) in ts_set for k in range(12))
    }


def _active_id_set(candles: Sequence[Any]) -> set[int]:
    ids: set[int] = set()
    for c in candles:
        aid = c.get("active_id") if isinstance(c, Mapping) else getattr(c, "active_id", None)
        if aid is not None:
            ids.add(int(aid))
    return ids


def list_compatible_m1_references(
    root: Path,
    *,
    symbol: str,
    s5_snapshot_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return verified M1 snapshots for `symbol` ranked by overlapping complete S5 minutes."""
    manager = ResearchDatasetManager(root)
    all_snaps = manager.list_snapshots(exclude_confirmatory=True)
    s5_snaps = [
        s for s in all_snaps if s.manifest.symbol == symbol and s.manifest.candle_size_seconds == 5
    ]
    if not s5_snaps:
        return []

    if s5_snapshot_id is not None:
        chosen_s5 = next((s for s in s5_snaps if s.manifest.snapshot_id == s5_snapshot_id), None)
        if chosen_s5 is None:
            raise KeyError(f"5s snapshot not found for {symbol}: {s5_snapshot_id}")
    else:
        chosen_s5 = max(s5_snaps, key=lambda s: (s.manifest.created_at_utc, s.manifest.snapshot_id))

    chosen_s5.verify_integrity()
    s5_candles = chosen_s5.load_candles()
    s5_active_ids = _active_id_set(s5_candles)
    s5_complete_minutes = _complete_s5_minute_buckets(s5_candles)

    candidates: list[dict[str, Any]] = []
    for snap in all_snaps:
        if snap.manifest.symbol != symbol or snap.manifest.candle_size_seconds != 60:
            continue
        if (
            snap.manifest.to_ts < chosen_s5.manifest.from_ts
            or snap.manifest.from_ts > chosen_s5.manifest.to_ts
        ):
            continue
        try:
            snap.verify_integrity()
            m1_candles = snap.load_candles()
        except Exception:  # noqa: BLE001, S112
            continue
        m1_active_ids = _active_id_set(m1_candles)
        if s5_active_ids and m1_active_ids and s5_active_ids != m1_active_ids:
            continue
        m1_minutes = {_to_bar(c, 60).from_ts for c in m1_candles}
        overlap_count = len(s5_complete_minutes & m1_minutes)
        if overlap_count <= 0:
            continue
        candidates.append({
            "s5_snapshot_id": chosen_s5.manifest.snapshot_id,
            "m1_snapshot_id": snap.manifest.snapshot_id,
            "symbol": symbol,
            "active_ids": sorted(m1_active_ids),
            "overlap_complete_minutes": overlap_count,
            "is_dev_filtered": "dev_filtered" in snap.manifest.snapshot_id,
            "total_candles_retained": snap.manifest.total_candles_retained,
            "created_at_utc": snap.manifest.created_at_utc,
        })

    candidates.sort(
        key=lambda c: (
            c["overlap_complete_minutes"],
            1 if c["is_dev_filtered"] else 0,
            c["total_candles_retained"],
            c["created_at_utc"],
        ),
        reverse=True,
    )
    return candidates


def select_best_cross_resolution_snapshots(
    root: Path,
    *,
    symbol: str,
    s5_snapshot_id: str | None = None,
    m1_snapshot_id: str | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Select verified S5 and M1 snapshots with identical symbol/active_id and max overlap."""
    candidates = list_compatible_m1_references(root, symbol=symbol, s5_snapshot_id=s5_snapshot_id)
    if not candidates:
        raise ValueError(
            f"No verified M1 snapshot for {symbol} has overlapping complete minutes with the S5 pilot."
        )
    chosen_s5_id = str(candidates[0]["s5_snapshot_id"])
    if m1_snapshot_id is not None:
        matched = next((c for c in candidates if c["m1_snapshot_id"] == m1_snapshot_id), None)
        if matched is None:
            raise ValueError(
                f"Selected M1 snapshot {m1_snapshot_id} is not a verified overlapping reference for {symbol}."
            )
        return chosen_s5_id, m1_snapshot_id, candidates
    return chosen_s5_id, str(candidates[0]["m1_snapshot_id"]), candidates


def verify_5s_snapshot_against_m1_snapshot(
    root: Path,
    s5_snapshot_id: str,
    m1_snapshot_id: str,
    *,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Load a verified 5s snapshot and a verified M1 snapshot for the same symbol and compare."""
    manager = ResearchDatasetManager(root)
    snapshots = {
        s.manifest.snapshot_id: s for s in manager.list_snapshots(exclude_confirmatory=True)
    }
    if s5_snapshot_id not in snapshots:
        raise KeyError(f"5s snapshot not found: {s5_snapshot_id}")
    if m1_snapshot_id not in snapshots:
        raise KeyError(f"M1 snapshot not found: {m1_snapshot_id}")

    s5_snap = snapshots[s5_snapshot_id]
    m1_snap = snapshots[m1_snapshot_id]
    if s5_snap.manifest.symbol != m1_snap.manifest.symbol:
        raise ValueError(
            "Cross-resolution comparison requires identical instrument symbol; got "
            f"{s5_snap.manifest.symbol} vs {m1_snap.manifest.symbol}."
        )
    if s5_snap.manifest.candle_size_seconds != 5:
        raise ValueError(
            f"Expected 5s snapshot for s5_snapshot_id, got {s5_snap.manifest.candle_size_seconds}s."
        )
    if m1_snap.manifest.candle_size_seconds != 60:
        raise ValueError(
            f"Expected 60s snapshot for m1_snapshot_id, got {m1_snap.manifest.candle_size_seconds}s."
        )

    s5_snap.verify_integrity()
    m1_snap.verify_integrity()
    s5_candles = s5_snap.load_candles()
    m1_candles = m1_snap.load_candles()
    s5_aids = _active_id_set(s5_candles)
    m1_aids = _active_id_set(m1_candles)
    if s5_aids and m1_aids and s5_aids != m1_aids:
        raise ValueError(
            "Cross-resolution comparison requires identical active_id; got "
            f"{sorted(s5_aids)} vs {sorted(m1_aids)}."
        )
    result = verify_5s_to_m1_consistency(
        s5_candles,
        m1_candles,
        symbol=s5_snap.manifest.symbol,
        tolerance=tolerance,
    )
    result["s5_snapshot_id"] = s5_snapshot_id
    result["m1_snapshot_id"] = m1_snapshot_id
    return result
