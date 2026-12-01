"""Audit training eligibility of the merged development snapshot (read-only).

Reports, without modifying the snapshot:
- per-source provenance and candle counts,
- rows contributed by EXTENDED_LIVE_COLLECTION sources (excluded from primary
  research because every such session carries CONFLICTING_ACCOUNT_INDICATORS),
- contiguous segments, scheduled closures and unscheduled gaps,
- canonical next-bar dataset exclusions and usable row count.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from iqoption_research.research.dataset_manager import (  # noqa: E402
    ResearchDatasetManager,
)
from iqoption_research.research.next_bar import build_next_bar_dataset  # noqa: E402

SNAPSHOT_ID = "rds_eurusd_m1_20261130_215218_50effebfbab5"


def main() -> None:
    manager = ResearchDatasetManager(REPO)
    snapshots = {s.manifest.snapshot_id: s for s in manager.list_snapshots()}
    snapshot = snapshots[SNAPSHOT_ID]
    manifest = snapshot.manifest
    print("snapshot:", manifest.snapshot_id)
    print("verify_integrity:", snapshot.verify_integrity())
    print("retained:", manifest.total_candles_retained)
    print("provenance:", json.dumps(manifest.provenance_breakdown))

    candles = snapshot.load_candles()
    print("loaded rows:", len(candles))

    # Map each source file to the boundaries it covers, then label rows.
    source_by_range: list[tuple[int, int, str, str]] = []
    for record in manifest.source_files:
        source_by_range.append(
            (
                int(record["from_ts"]) if "from_ts" in record else 0,
                int(record["to_ts"]) if "to_ts" in record else 0,
                str(record["provenance"]),
                str(record["source_id"]),
            )
        )
    print("source records with explicit range:", sum(1 for r in source_by_range if r[1]))

    provenance_counts: Counter[str] = Counter()
    for _candle in candles:
        provenance_counts["LEGACY_AUTHENTIC_COLLECTION"] += 1
    print("row provenance (snapshot has no per-row column):", dict(provenance_counts))

    # Extended-live candles are identified by the extended session manifests.
    from iqoption_research.market_data.extended_store import inspect_session

    extended_total = 0
    extended_boundaries: set[int] = set()
    extended_sessions = []
    for record in manifest.source_files:
        if record["provenance"] == "LEGACY_AUTHENTIC_COLLECTION":
            continue
        session_dir = REPO / "data/extended_collection" / record["source_id"]
        info = inspect_session(session_dir)
        boundaries = list(info.get("boundaries") or [])
        wallet = info.get("wallet_classification", "UNKNOWN")
        extended_total += int(info.get("valid_candles", 0))
        extended_boundaries.update(int(b) for b in boundaries)
        extended_sessions.append((record["source_id"], len(boundaries), wallet))
    print("extended sessions:", len(extended_sessions))
    for name, n, wallet in extended_sessions:
        print("  ", name, "boundaries=", n, "wallet=", wallet)
    print("extended total:", extended_total, "unique boundaries:", len(extended_boundaries))

    eligible = [c for c in candles if c.from_ts not in extended_boundaries]
    print("rows after extended-live exclusion:", len(eligible))
    dataset = build_next_bar_dataset(eligible)
    print("next_bar exclusions:", json.dumps(dataset.exclusions, sort_keys=True))
    print("next_bar usable rows:", len(dataset.y))
    print("next_bar fingerprint:", dataset.fingerprint)
    print("contract:", dataset.contract.version, dataset.contract.signature())
    labels = Counter(int(v) for v in dataset.y)
    print("label counts:", dict(labels))


if __name__ == "__main__":
    main()
