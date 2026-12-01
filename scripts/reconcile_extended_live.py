"""Reconcile the 92-candle difference between the merged and filtered snapshots.

Read-only. For every extended-live boundary: whether a legacy catalog source also
covers that timestamp, and which receipts/paths provide it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from iqoption_research.market_data.extended_store import inspect_session  # noqa: E402
from iqoption_research.research.dataset_manager import ResearchDatasetManager  # noqa: E402

MERGED = "rds_eurusd_m1_20261130_215218_50effebfbab5"
FILTERED = "rds_eurusd_m1_dev_filtered_20261201"


def main() -> None:
    mgr = ResearchDatasetManager(REPO)
    snaps = {s.manifest.snapshot_id: s for s in mgr.list_snapshots()}
    merged = snaps[MERGED]
    filtered = snaps[FILTERED]
    print("merged rows", merged.manifest.total_candles_retained)
    print("filtered rows", filtered.manifest.total_candles_retained)

    ext_records = [r for r in merged.manifest.source_files if r["source_type"] == "EXTENDED_SESSION"]
    legacy_records = [r for r in merged.manifest.source_files if r["source_type"] == "CATALOG_PARQUET"]
    print("extended sources", len(ext_records), "legacy sources", len(legacy_records))

    ext_bounds: dict[int, list[str]] = {}
    for rec in ext_records:
        info = inspect_session(REPO / "data/extended_collection" / str(rec["source_id"]))
        for b in info.get("boundaries") or []:
            ext_bounds.setdefault(int(b), []).append(str(rec["source_id"]))
    print("extended unique boundaries", len(ext_bounds))

    # Legacy coverage intervals from catalog metadata.
    legacy_intervals: list[tuple[int, int, str]] = []
    for rec in legacy_records:
        info = mgr._get_catalog()
        if info is None:
            break
        cat, _ = info
        entry = cat.get_dataset(str(rec["source_id"]))
        if entry is not None:
            legacy_intervals.append((int(entry.from_ts), int(entry.to_ts), str(rec["source_id"])))
    print("legacy intervals", len(legacy_intervals))

    covered_by_legacy = 0
    unique_ext: list[int] = []
    for ts in sorted(ext_bounds):
        hit = [sid for (f, t, sid) in legacy_intervals if f <= ts < t]
        if hit:
            covered_by_legacy += 1
        else:
            unique_ext.append(ts)
    print("extended boundaries also covered by legacy:", covered_by_legacy)
    print("extended-only boundaries:", len(unique_ext), unique_ext[:10])

    filtered_ts = {int(c.from_ts) for c in filtered.load_candles()}
    merged_ts = {int(c.from_ts) for c in merged.load_candles()}
    print("merged timestamps", len(merged_ts), "filtered timestamps", len(filtered_ts))
    print("removed timestamps", len(merged_ts - filtered_ts), sorted(merged_ts - filtered_ts)[:10])
    print("added timestamps", len(filtered_ts - merged_ts))
    print("filtered rows all catalog-sourced:", all(
        r["source_type"] == "CATALOG_PARQUET" for r in filtered.manifest.source_files
    ))
    print("filtered provenance:", json.dumps(filtered.manifest.provenance_breakdown))


if __name__ == "__main__":
    main()