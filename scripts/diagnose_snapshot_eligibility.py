"""Per-file eligibility diagnosis for snapshot registration rejection.

Read-only. Produces evidence for every receipt-bound parquet file of a job:
physical existence, on-disk sha256, receipt-bound sha256, catalog registration,
catalog sha256, and the exact eligibility reason produced by discovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from iqoption_research.research.dataset_manager import ResearchDatasetManager  # noqa: E402


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id")
    args = ap.parse_args()
    job_id = args.job_id

    ckpt = json.loads(
        (REPO / "data/collection_checkpoints" / f"{job_id}.json").read_text(encoding="utf-8")
    )
    mgr = ResearchDatasetManager(REPO)
    discovered = mgr.discover_sources()
    by_path = {str(s.path.resolve()).replace("\\", "/"): s for s in discovered}

    rows = []
    for rid in sorted(set(ckpt["receipt_ids"])):
        rpath = REPO / "data/collection_receipts" / f"{rid}.json"
        rdata = json.loads(rpath.read_text(encoding="utf-8"))
        rel = str(rdata.get("parquet_relative_path") or "")
        full = (REPO / rel).resolve() if rel else None
        key = str(full).replace("\\", "/") if full else ""
        src = by_path.get(key)
        disk = sha(full) if full and full.is_file() else None
        rows.append({
            "receipt": rid,
            "receipt_sha_field": str(rdata.get("receipt_sha256") or "")[:16],
            "parquet_relative_path": rel,
            "exists": bool(full and full.is_file()),
            "disk_sha256": disk,
            "receipt_parquet_sha256": rdata.get("parquet_sha256"),
            "disk_matches_receipt": disk == rdata.get("parquet_sha256"),
            "in_catalog": src is not None,
            "catalog_sha256": src.sha256_checksum if src else None,
            "catalog_matches_disk": bool(src and src.sha256_checksum == disk),
            "catalog_eligible": src.is_eligible if src else None,
            "exclusion_reason": src.exclusion_reason if src else "NOT_IN_CATALOG",
        })

    print(
        json.dumps(
            {"job": job_id, "checkpoint_status": ckpt.get("status"), "files": rows}, indent=2
        )
    )
    bad = [
        r for r in rows if not (r["exists"] and r["disk_matches_receipt"] and r["catalog_eligible"])
    ]
    print(f"\nTOTAL={len(rows)} FAILING={len(bad)}", file=sys.stderr)
    reasons: dict[str, int] = {}
    for r in bad:
        reasons[str(r["exclusion_reason"])] = reasons.get(str(r["exclusion_reason"]), 0) + 1
    print(json.dumps(reasons, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
