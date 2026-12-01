"""Prepare the merged gap-aware development research dataset from local evidence.

Offline only: no broker connection, no collection, no checkpoint edits. Uses the
same ResearchDatasetManager.prepare_dataset service the Model Laboratory invokes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from iqoption_research.research.dataset_manager import (  # noqa: E402
    ResearchDatasetManager,
)


def main() -> None:
    manager = ResearchDatasetManager(REPO)
    before = sorted(s.manifest.snapshot_id for s in manager.list_snapshots())
    print("SNAPSHOTS BEFORE:", json.dumps(before, indent=2))

    snapshot = manager.prepare_dataset(gap_aware_development=True)
    manifest = snapshot.manifest
    print("MERGED_SNAPSHOT_ID:", manifest.snapshot_id)
    print("MANIFEST_PATH:", snapshot.manifest_path)
    print("PARQUET_PATH:", snapshot.parquet_path)
    print("VERIFY_INTEGRITY:", snapshot.verify_integrity())
    print("CANDLES_DISCOVERED:", manifest.total_candles_discovered)
    print("CANDLES_RETAINED:", manifest.total_candles_retained)
    print("DUPLICATES_DEDUPLICATED:", manifest.duplicate_boundaries_deduplicated)
    print("CONFLICTS_QUARANTINED:", manifest.conflicts_quarantined_count)
    print("SOURCE_FILES:", len(manifest.source_files))
    print("PROVENANCE:", json.dumps(manifest.provenance_breakdown, indent=2))
    print("RANGE:", manifest.from_utc, "->", manifest.to_utc)
    print("SCHEDULED_CLOSURES:", manifest.scheduled_closures_count)
    print("UNSCHEDULED_GAPS:", manifest.unscheduled_gaps_count)
    for gap in manifest.unscheduled_gaps:
        print("  gap", gap["from_utc"], "->", gap["to_utc"], gap["gap_type"])
    print("SHA256:", manifest.sha256_checksum)

    after = sorted(s.manifest.snapshot_id for s in manager.list_snapshots())
    print("SNAPSHOTS AFTER:", json.dumps(after, indent=2))
    print("NEW:", sorted(set(after) - set(before)))


if __name__ == "__main__":
    main()
