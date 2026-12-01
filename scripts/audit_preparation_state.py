"""Read-only dataset, feature and collection-readiness audit for next-gen training.

Verifies the merged verified EURUSD M1 dataset against its manifest, audits the
causal feature schemas, and computes the additional genuine coverage required
for a confirmatory evaluation. It never writes to data/ or model artifacts.

Run: .venv/Scripts/python.exe scripts/audit_preparation_state.py
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.aligned_contract import FEATURES
from iqoption_research.research.features.pipeline import CausalFeaturePipeline

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "research_datasets" / "rds_eurusd_m1_20261121_105558_215496a1a71f"
DATASET = DATASET_DIR / "candles.parquet"
MANIFEST = DATASET_DIR / "manifest.json"
RECEIPTS = ROOT / "data" / "collection_receipts"
OUT = ROOT / "reports" / "prep_20261130"

PHASE30_SPLITS = {
    "train": (1_789_448_460, 1_792_558_740),
    "calibration": (1_792_558_800, 1_793_292_480),
    "selection": (1_793_292_540, 1_793_843_280),
    "test": (1_793_843_340, 1_794_577_200),
}
EVALUATED_WINDOW = (1_794_667_320, 1_795_211_940)
COLLECTION_START = 1_794_994_980  # first missing boundary after 2026-11-18T09:43Z
TARGET_MIN = 20_000
TARGET_MAX = 30_000
SECONDS_PER_WEEKDAY = 1440


def _utc(ts: int | float) -> str:
    return datetime.fromtimestamp(float(ts), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _candles(frame: pd.DataFrame) -> list[Candle]:
    return [
        Candle(
            active_id=int(row.active_id),
            symbol=str(row.symbol),
            size=CandleSize(int(row.size_seconds)),
            from_ts=int(row.from_ts),
            to_ts=int(row.to_ts),
            at_ts=int(row.at_ts),
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            volume=float(row.volume),
            bid=float(row.bid),
            ask=float(row.ask),
            is_complete=bool(row.is_complete),
            provenance="verified_research_dataset",
        )
        for row in frame.itertuples(index=False)
    ]


def _segments(frame: pd.DataFrame) -> list[dict[str, Any]]:
    closes = frame.to_ts.to_numpy()
    starts = frame.from_ts.to_numpy()
    breaks = np.flatnonzero(starts[1:] != closes[:-1])
    bounds = [0, *(int(b) + 1 for b in breaks), len(frame)]
    segments = []
    for left, right in itertools.pairwise(bounds):
        segments.append({
            "start_utc": _utc(int(starts[left])),
            "end_utc": _utc(int(closes[right - 1])),
            "bars": right - left,
            "start_ts": int(starts[left]),
            "end_ts": int(closes[right - 1]),
        })
    return segments


def _expected_account_minutes(start: datetime, end: datetime) -> int:
    """Minutes in [start, end] excluding the Fri 21:00 -> Sun 21:00 closure."""
    total = 0
    cursor = start
    while cursor < end:
        nxt = min(cursor + timedelta(days=1), end)
        weekday = cursor.weekday()  # Mon=0
        closed = weekday == 4 and cursor.hour >= 21  # Friday evening
        closed = closed or weekday == 5  # Saturday
        closed = closed or (weekday == 6 and cursor.hour < 21)  # Sunday before 21:00
        if not closed:
            total += int((nxt - cursor).total_seconds() // 60)
        cursor = nxt
    return total


def _feature_stats(matrix: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for index, name in enumerate(names):
        values = matrix[:, index]
        q = np.quantile(values, [0.01, 0.25, 0.5, 0.75, 0.99])
        out[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "p01": float(q[0]),
            "p25": float(q[1]),
            "median": float(q[2]),
            "p75": float(q[3]),
            "p99": float(q[4]),
            "max": float(values.max()),
            "zero_share": float(np.mean(np.isclose(values, 0.0, atol=0.0, rtol=0.0))),
            "finite": bool(np.isfinite(values).all()),
        }
    return out


def _correlations(matrix: np.ndarray, names: tuple[str, ...]) -> list[dict[str, Any]]:
    corr = np.corrcoef(matrix, rowvar=False)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = float(corr[i, j])
            if math.isfinite(value) and abs(value) >= 0.8:
                pairs.append({"left": names[i], "right": names[j], "pearson": value})
    return sorted(pairs, key=lambda p: -abs(p["pearson"]))


def _monthly_stability(
    matrix: np.ndarray, names: tuple[str, ...], closes: np.ndarray
) -> dict[str, Any]:
    months = np.array([datetime.fromtimestamp(int(ts), tz=UTC).strftime("%Y-%m") for ts in closes])
    stability: dict[str, Any] = {}
    for index, name in enumerate(names):
        means = {}
        for month in np.unique(months):
            values = matrix[months == month, index]
            means[month] = {"mean": float(values.mean()), "std": float(values.std())}
        spreads = [abs(v["mean"]) for v in means.values()]
        stability[name] = {
            "monthly": means,
            "max_abs_monthly_mean_gap": float(max(spreads) - min(spreads)) if spreads else None,
        }
    return stability


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    frame = pd.read_parquet(DATASET).sort_values("from_ts")
    candles = _candles(frame)

    checksum = _digest(DATASET)
    duplicates = int(frame.from_ts.duplicated().sum())
    segments = _segments(frame)
    gaps = []
    for left, right in itertools.pairwise(segments):
        gap_seconds = int(right["start_ts"] - left["end_ts"])
        gaps.append({
            "from_utc": left["end_utc"],
            "to_utc": right["start_utc"],
            "minutes": gap_seconds // 60,
        })

    receipts = sorted(RECEIPTS.glob("*.json")) if RECEIPTS.is_dir() else []
    split_overlap = {}
    for name, (split_start, split_end) in PHASE30_SPLITS.items():
        overlap_start = max(int(frame.from_ts.min()), split_start)
        overlap_end = min(int(frame.to_ts.max()), split_end)
        split_overlap[name] = {
            "requested": [_utc(split_start), _utc(split_end)],
            "overlap_seconds": max(0, overlap_end - overlap_start),
        }

    dataset_payload = {
        "dataset": str(DATASET.relative_to(ROOT)),
        "parquet_sha256": checksum,
        "manifest_sha256_checksum": manifest.get("sha256_checksum"),
        "checksum_matches_manifest": checksum == manifest.get("sha256_checksum"),
        "manifest_file_sha256": _digest(MANIFEST),
        "manifest_declared_self_sha256": manifest.get("manifest_sha256"),
        "created_at_utc": manifest.get("created_at_utc"),
        "symbol": manifest.get("symbol"),
        "timeframe_seconds": manifest.get("candle_size_seconds"),
        "rows": len(frame),
        "declared_total_discovered": manifest.get("total_candles_discovered"),
        "declared_duplicates_deduplicated": manifest.get("duplicate_boundaries_deduplicated"),
        "duplicate_boundary_rows_present": duplicates,
        "active_ids": sorted(int(v) for v in frame.active_id.unique()),
        "is_otc_values": sorted(bool(v) for v in frame.is_otc.unique()),
        "is_complete_values": sorted(bool(v) for v in frame.is_complete.unique()),
        "size_seconds": sorted(int(v) for v in frame.size_seconds.unique()),
        "zero_volume_rows": int((frame.volume == 0).sum()),
        "bid_equals_ask_rows": int((frame.bid == frame.ask).sum()),
        "first_candle_utc": _utc(int(frame.to_ts.min())),
        "last_candle_utc": _utc(int(frame.to_ts.max())),
        "segments": segments,
        "segment_count": len(segments),
        "gaps": gaps,
        "declared_scheduled_closures": manifest.get("scheduled_closures_count"),
        "declared_unscheduled_gaps": manifest.get("unscheduled_gaps_count"),
        "unscheduled_gap_details": manifest.get("unscheduled_gaps"),
        "source_files": len(manifest.get("source_files", [])),
        "provenance_breakdown": manifest.get("provenance_breakdown"),
        "receipt_count": len(receipts),
        "phase30_split_overlap": split_overlap,
        "evaluated_window": {
            "start_utc": _utc(EVALUATED_WINDOW[0]),
            "end_utc": _utc(EVALUATED_WINDOW[1]),
            "reusable_as_untouched_holdout": False,
            "note": "Already inspected in the 2026-11-30 controlled evaluation.",
        },
        "identity_a_training_window": (
            "UNRECORDED: artifact metadata has row counts but no timestamps; its save "
            "time does not prove which candles were used. Data after the save time is "
            "eligible, earlier data is not provably untouched."
        ),
    }

    rows = CausalFeaturePipeline(include_volume=True, include_quotes=False).transform(candles).rows
    records = [row for row in rows if not row.is_warmup]
    names13 = (*FEATURES, "log_volume", "volume_ratio_10")
    matrix13 = np.array([[row.features[name] for name in names13] for row in records])
    closes = np.array([row.candle_to_ts for row in records])
    matrix11 = matrix13[:, : len(FEATURES)]
    feature_payload = {
        "rows": len(records),
        "schema_base_11": list(FEATURES),
        "schema_with_volume_13": list(names13),
        "stats_13": _feature_stats(matrix13, names13),
        "stats_base_11": _feature_stats(matrix11, FEATURES),
        "strong_correlations": _correlations(matrix13, names13),
        "monthly_stability": _monthly_stability(matrix13, names13, closes),
        "availability": {
            "return_1": "close[F]/close[F-1]-1; lookback 2 bars",
            "log_return_1": "ln(close[F]/close[F-1]); lookback 2 bars",
            "intrabar_return": "close[F]/open[F]-1; lookback 1 bar",
            "sma_ratio_5": "close[F]/SMA5-1; lookback 5 bars",
            "sma_ratio_20": "close[F]/SMA20-1; lookback 20 bars",
            "volatility_10": "std of 10 one-bar returns; lookback 11 bars",
            "volatility_20": "std of 20 one-bar returns; lookback 21 bars",
            "candle_range": "(high-low)/open; lookback 1 bar",
            "body_to_range": "|close-open|/(high-low); lookback 1 bar",
            "upper_shadow_ratio": "(high-max(open,close))/(high-low); lookback 1 bar",
            "lower_shadow_ratio": "(min(open,close)-low)/(high-low); lookback 1 bar",
            "log_volume": "ln(volume+1); lookback 1 bar",
            "volume_ratio_10": "volume/mean(volume[-10:]); lookback 10 bars",
        },
        "missing_value_behavior": (
            "CausalFeaturePipeline emits 0.0 outside a warmup window and excludes warmup "
            "rows from datasets; volume/quote features fall back to 0/1 when unavailable."
        ),
        "scaling": "StandardScaler fitted on the training split only, persisted in the bundle.",
        "leakage_assessment": (
            "All formulas use only candles at or before F. Next-bar labels are never "
            "inputs. Deterministic tests perturb future candles and assert features are "
            "unchanged."
        ),
        "not_available": (
            "No executable bid/ask quotes (bid == ask in every row), no order book, no "
            "spread, and no broker latency; volume exists but is broker-reported and of "
            "unverified units."
        ),
    }

    weekly = 5 * SECONDS_PER_WEEKDAY - 180
    phase1 = _expected_account_minutes(
        datetime(2026, 11, 18, 9, 43, tzinfo=UTC), datetime(2026, 11, 30, 23, 59, tzinfo=UTC)
    )
    phase2 = _expected_account_minutes(
        datetime(2026, 12, 1, 0, 0, tzinfo=UTC), datetime(2026, 12, 20, 23, 59, tzinfo=UTC)
    )
    bytes_per_row = DATASET.stat().st_size / max(len(frame), 1)
    usable = max(s["end_ts"] for s in segments if s["bars"] >= 21)
    collection = {
        "last_candle_utc": _utc(int(frame.to_ts.max())),
        "last_usable_contiguous_candle_utc": _utc(usable),
        "missing_start_utc": _utc(COLLECTION_START),
        "weekly_expected_candles": weekly,
        "phase1": {
            "range": ["2026-11-18T09:43:00Z", "2026-11-30T23:59:00Z"],
            "expected_candles": phase1,
        },
        "phase2": {
            "range": ["2026-12-01T00:00:00Z", "2026-12-20T23:59:00Z"],
            "expected_candles": phase2,
        },
        "cumulative_expected": phase1 + phase2,
        "target_min": TARGET_MIN,
        "target_max": TARGET_MAX,
        "estimated_parquet_bytes": int((phase1 + phase2) * bytes_per_row),
        "bytes_per_row": bytes_per_row,
        "receipt_and_checkpoint_overhead": "negligible (< 5 MB total)",
        "dedup_rule": (
            "Identical (symbol, active_id, from_ts, to_ts, OHLCV) duplicates collapse to "
            "one candle; conflicting duplicates are quarantined, never averaged."
        ),
        "completion_criteria": [
            "`data collect verify` returns verified=true with receipts for every chunk",
            "every retained candle has active_id=1, symbol=EURUSD, size=60s, non-OTC, complete",
            "no duplicate from_ts; conflicting duplicates quarantined and reported",
            "gaps match scheduled weekend closures or are explicitly listed as unscheduled",
            f"cumulative usable rows >= {TARGET_MIN} after purge/embargo",
        ],
    }

    (OUT / "dataset_audit.json").write_text(
        json.dumps(dataset_payload, indent=2, default=str), encoding="utf-8"
    )
    (OUT / "feature_audit.json").write_text(
        json.dumps(feature_payload, indent=2, default=str), encoding="utf-8"
    )
    (OUT / "collection_plan.json").write_text(
        json.dumps(collection, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# Preparation audit — 2026-11-30",
        "",
        "Read-only audit of the verified dataset, feature schemas and collection gaps.",
        "",
        "## Dataset",
        "",
        f"- Rows: {len(frame):,} ({_utc(int(frame.to_ts.min()))} to {_utc(int(frame.to_ts.max()))})",
        f"- SHA-256 matches manifest: {dataset_payload['checksum_matches_manifest']}",
        f"- Duplicate boundaries present: {duplicates}; deduplicated at snapshot build: "
        f"{manifest.get('duplicate_boundaries_deduplicated')}",
        f"- Segments: {len(segments)}; scheduled closures: {manifest.get('scheduled_closures_count')}; "
        f"unscheduled gaps: {manifest.get('unscheduled_gaps_count')}",
        f"- Source files: {len(manifest.get('source_files', []))}; receipts: {len(receipts)}",
        f"- Provenance: {manifest.get('provenance_breakdown')}",
        "",
        "Segment endpoints and gaps are recorded in `dataset_audit.json`. The large "
        "2026-11-18T09:43Z gap is an unscheduled collection gap, not a market closure; "
        "that is why the evaluated window ended on 2026-11-18.",
        "",
        "## Feature schema",
        "",
        "| Feature | Lookback | Mean | Std | Zero share |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in names13:
        stats = feature_payload["stats_13"][name]
        lookback = {
            "return_1": 2,
            "log_return_1": 2,
            "volatility_10": 11,
            "volatility_20": 21,
            "sma_ratio_5": 5,
            "sma_ratio_20": 20,
        }.get(name, 1 if not name.startswith("volume") else 10)
        lines.append(
            f"| {name} | {lookback} | {stats['mean']:.6g} | {stats['std']:.6g} | "
            f"{stats['zero_share']:.2%} |"
        )
    lines.extend([
        "",
        "Strong feature correlations (|r| >= 0.8) and month-by-month stability are "
        "in `feature_audit.json`. Volume exists but bid == ask on every row, so "
        "spread, executable quotes and latency are unavailable and must not be "
        "modelled as if observed.",
        "",
        "## Collection scope",
        "",
        f"- Last usable contiguous candle: {_utc(usable)}",
        f"- Phase 1 (2026-11-18T09:43Z to 2026-11-30T23:59Z): ~{phase1:,} expected candles",
        f"- Phase 2 (2026-12-01 to 2026-12-20): ~{phase2:,} expected candles",
        f"- Cumulative: ~{phase1 + phase2:,}; targets {TARGET_MIN:,}-{TARGET_MAX:,}",
        f"- Estimated parquet storage: {int((phase1 + phase2) * bytes_per_row):,} bytes",
        "",
        "Exact commands, Collection Center settings, verification and completion "
        "criteria are in `docs/dataset_eligibility_and_collection_plan.md`.",
    ])
    (OUT / "preparation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {OUT}")
    print(f"checksum_match={dataset_payload['checksum_matches_manifest']} rows={len(frame)}")
    print(
        f"segments={len(segments)} gaps={len(gaps)} receipts={len(receipts)} "
        f"usable_end={_utc(usable)}"
    )
    print(
        f"collection phase1={phase1} phase2={phase2} bytes={int((phase1 + phase2) * bytes_per_row)}"
    )
    print(
        f"features={len(names13)} strong_correlations={len(feature_payload['strong_correlations'])}"
    )
    return 0 if dataset_payload["checksum_matches_manifest"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
