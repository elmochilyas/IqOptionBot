"""Execute the operator-authorised gap-aware development snapshot registration.

Uses the exact backend service invoked by Collection Center. Offline only: no
broker connection, no collection, no checkpoint edits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from iqoption_research.market_data.collection_engine import (  # noqa: E402
    HistoricalCollectionCoordinator,
)

JOB_ID = "collect_eurusd_20261130_165024_4fedb1f6"


def main() -> None:
    coordinator = HistoricalCollectionCoordinator(REPO)
    report = coordinator.verify_job_integrity(JOB_ID)
    print("verified:", report["verified"])
    print("status:", report["status"])
    print("classification:", report["coverage_classification"])
    print("candles:", report["unique_verified_candles"])
    snapshot = coordinator.create_snapshot_for_job(JOB_ID, integrity=report)
    print("SNAPSHOT_ID:", snapshot.snapshot_id)
    print("MANIFEST:", snapshot.manifest_path)
    print("CANDLE_COUNT:", len(snapshot.manifest.candles))
    print("SOURCE_FILES:", len(snapshot.manifest.source_files))
    print(
        "GAPS:",
        len(snapshot.manifest.scheduled_closures),
        "scheduled,",
        len(snapshot.manifest.unscheduled_gaps),
        "unscheduled",
    )
    print(
        json.dumps(
            {"snapshot_id": snapshot.snapshot_id, "manifest_path": str(snapshot.manifest_path)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
