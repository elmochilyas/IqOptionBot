"""Derive the eligible development partition manifest (offline, read-only source).

Writes data/research_partitions/<snapshot>_eligible.json. The frozen snapshot is
never modified.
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

SNAPSHOT_ID = "rds_eurusd_m1_20261130_215218_50effebfbab5"


def main() -> None:
    manager = ResearchDatasetManager(REPO)
    partition = manager.prepare_eligible_partition(SNAPSHOT_ID)
    keys = [
        "partition_id",
        "source_snapshot_id",
        "source_rows",
        "excluded_rows",
        "usable_rows",
        "exclusions",
        "label_counts",
        "contract_signature",
        "dataset_fingerprint",
        "manifest_path",
    ]
    print(json.dumps({k: partition[k] for k in keys}, indent=2))
    print("SPLITS:")
    print(json.dumps(partition["splits"], indent=2))
    print("EXCLUDED SESSIONS:")
    print(json.dumps(partition["excluded_sessions"], indent=2))


if __name__ == "__main__":
    main()
