"""Gap-aware development snapshot registration regression (end-to-end).

Reproduces the exact operator failure: a PARTIALLY_COLLECTED job with verified
receipts and verified Parquet files was rejected with

    expected receipt-bound parquet files are missing or ineligible for snapshot

because the collection-coverage gate in ``ResearchDatasetManager`` rejected every
receipt-bound source of a job whose checkpoint status was not COMPLETED_VERIFIED.

The suite exercises the real backend services the Collection Center invokes:
verification, receipt binding, catalog selection, immutable snapshot
registration, Data Library visibility, and merged dataset preparation. Only the
minimum verified-candle floor is relaxed for fixture size; the production value
is asserted separately.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from iqoption_research.market_data.collection_engine import (
    CollectionCheckpoint,
    CollectionStatus,
    HistoricalCollectionCoordinator,
)
from iqoption_research.research.dataset_manager import (
    GAP_AWARE_MIN_VERIFIED_CANDLES,
    DatasetManagerError,
    ResearchDatasetManager,
    gap_aware_development_eligible,
)
from tests.unit.market_data.test_tampering import _auth_candles

START_TS = int(datetime.fromisoformat("2026-11-23T10:00:00+00:00").timestamp())
END_TS = START_TS + 120 * 60  # 120 M1 bars: 10:00Z .. 11:59Z
COLLECTED = 61 + 57  # two verified batches around a 2-bar confirmed source gap
# The two uncollected bars sit inside the requested range, not at its tail, so the
# gap is observable between retained candles rather than only at the boundary.
MISSING_TS = [START_TS + 61 * 60, START_TS + 62 * 60]  # 11:01Z, 11:02Z
SECOND_BATCH_TS = START_TS + 63 * 60  # 11:03Z, immediately after the 2-bar gap
JOB_START = "2026-11-23T10:00:00+00:00"
JOB_END = "2026-11-23T12:00:00+00:00"


def _snapshot_dirs(root: Path) -> list[Path]:
    return sorted((root / "data/research_datasets").glob("rds_*"))


def _build_partial_job(
    tmp_path: Path,
    *,
    confirmed: bool = True,
) -> tuple[HistoricalCollectionCoordinator, str]:
    """Create a PARTIALLY_COLLECTED job with verified receipts and Parquet files.

    ``confirmed=True`` records the two uncollected bars as confirmed source
    unavailability (the operator-approved gap-aware case). ``confirmed=False``
    leaves them unexplained, which every snapshot path must keep rejecting.
    """
    coord = HistoricalCollectionCoordinator(tmp_path)
    job_id, _, _ = coord.plan_collection(
        symbol="EURUSD",
        start_utc=JOB_START,
        end_utc=JOB_END,
        timeframe_seconds=60,
    )
    coord.record_collected_batch(job_id, _auth_candles(61, START_TS), is_synthetic=False)
    coord.record_collected_batch(job_id, _auth_candles(57, SECOND_BATCH_TS), is_synthetic=False)

    ckpt_path = coord.checkpoints_dir / f"{job_id}.json"
    ckpt = CollectionCheckpoint.load(ckpt_path)
    ckpt.status = CollectionStatus.PARTIALLY_COLLECTED.value
    if confirmed:
        ckpt.confirmed_unavailable_bars = [
            {
                "bar_ts": ts,
                "bar_utc": datetime.fromtimestamp(ts, UTC).isoformat(),
                "reason": "confirmed_source_unavailability",
                "provenance": "AUTHENTIC_BROKER_COLLECTION",
            }
            for ts in MISSING_TS
        ]
    ckpt.save(ckpt_path)
    return coord, job_id


@pytest.fixture()
def small_verified_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep fixture size small; the production floor is asserted separately."""
    from iqoption_research.research import dataset_manager

    monkeypatch.setattr(dataset_manager, "GAP_AWARE_MIN_VERIFIED_CANDLES", 100)


def test_production_gap_aware_floor_is_unchanged() -> None:
    """The admission floor must not be silently lowered by a fixture."""
    assert GAP_AWARE_MIN_VERIFIED_CANDLES == 10000


def test_gap_aware_policy_rejects_unexplained_or_unauthentic_reports() -> None:
    """The widened policy stays fail-closed for every non-qualifying report."""
    base = {
        "coverage_classification": "CONFIRMED_SOURCE_UNAVAILABILITY",
        "provenance_status": ["AUTHENTIC_BROKER_COLLECTION"],
        "coverage_gaps": [
            {"unexplained_open_bars": 0, "confirmed_source_gaps": [{"from_ts": 1, "to_ts": 2}]}
        ],
        "unique_verified_candles": 11930,
        "errors": [],
    }
    assert gap_aware_development_eligible(base) is True
    assert gap_aware_development_eligible(None) is False
    assert gap_aware_development_eligible({}) is False
    assert gap_aware_development_eligible({**base, "errors": ["checksum mismatch"]}) is False
    assert (
        gap_aware_development_eligible({
            **base,
            "coverage_classification": "INCOMPLETE_MARKET_COVERAGE",
        })
        is False
    )
    assert (
        gap_aware_development_eligible({**base, "provenance_status": ["SYNTHETIC_TEST_FIXTURE"]})
        is False
    )
    assert (
        gap_aware_development_eligible({
            **base,
            "coverage_gaps": [
                {"unexplained_open_bars": 1, "confirmed_source_gaps": [{"from_ts": 1}]}
            ],
        })
        is False
    )
    assert (
        gap_aware_development_eligible({**base, "coverage_gaps": [{"confirmed_source_gaps": []}]})
        is False
    )
    assert gap_aware_development_eligible({**base, "unique_verified_candles": 0}) is False
    # Complete coverage is still the complete-collection path's business.
    assert (
        gap_aware_development_eligible({
            **base,
            "coverage_classification": "COMPLETE_VERIFIED_COVERAGE",
        })
        is False
    )


def test_partial_job_is_rejected_without_confirmed_source_gaps(
    tmp_path: Path,
) -> None:
    """Unexplained missing bars keep the fail-closed behaviour."""
    coord, job_id = _build_partial_job(tmp_path, confirmed=False)
    report = coord.verify_job_integrity(job_id)
    assert report["verified"] is False
    assert gap_aware_development_eligible(report) is False

    with pytest.raises(ValueError, match=r"not eligible for an immutable research snapshot"):
        coord.create_snapshot_for_job(job_id)
    assert _snapshot_dirs(tmp_path) == []


def test_operator_cancelled_verification_creates_no_snapshot(tmp_path: Path) -> None:
    """A cancelled verification never yields a snapshot directory."""
    coord, job_id = _build_partial_job(tmp_path)
    report = coord.verify_job_integrity(job_id, cancel_token=lambda: True)
    assert report["verified"] is False
    assert report["status"] == "CANCELLED"
    assert _snapshot_dirs(tmp_path) == []


def test_gap_aware_snapshot_registers_partial_job(
    tmp_path: Path,
    small_verified_floor: None,
) -> None:
    """The exact operator failure: registration must now succeed."""
    coord, job_id = _build_partial_job(tmp_path)
    receipts_before = {p.name: p.read_bytes() for p in coord.receipts_dir.glob("rcpt_*.json")}
    checkpoint_before = (coord.checkpoints_dir / f"{job_id}.json").read_bytes()

    report = coord.verify_job_integrity(job_id)
    assert report["verified"] is False, "complete-collection verification must stay strict"
    assert report["status"] == "PARTIALLY_COLLECTED"
    assert report["coverage_classification"] == "CONFIRMED_SOURCE_UNAVAILABILITY"
    assert report["unique_verified_candles"] == COLLECTED
    assert report["errors"] == []
    assert gap_aware_development_eligible(report) is True
    assert len(report["verified_parquet_paths"]) == 2

    snapshot = coord.create_snapshot_for_job(job_id, integrity=report)

    # Immutable snapshot
    assert snapshot.verify_integrity() is True
    manifest = snapshot.manifest
    assert manifest.total_candles_retained == COLLECTED
    assert manifest.total_candles_discovered == COLLECTED
    assert manifest.duplicate_boundaries_deduplicated == 0
    assert manifest.conflicts_quarantined_count == 0
    assert len(manifest.source_files) == 2
    assert manifest.provenance_breakdown.get("LEGACY_AUTHENTIC_COLLECTION") == COLLECTED

    # Both missing boundaries are preserved, never bridged.
    scheduled_or_unscheduled = [
        (g["from_ts"], g["to_ts"])
        for g in [*manifest.scheduled_closures, *manifest.unscheduled_gaps]
    ]
    for ts in MISSING_TS:
        assert any(from_ts <= ts < to_ts for from_ts, to_ts in scheduled_or_unscheduled), (
            f"missing bar {ts} is not represented as a gap"
        )

    # Original collection state and durable evidence are untouched.
    ckpt = CollectionCheckpoint.load(coord.checkpoints_dir / f"{job_id}.json")
    assert ckpt.status == CollectionStatus.PARTIALLY_COLLECTED.value
    assert (coord.checkpoints_dir / f"{job_id}.json").read_bytes() == checkpoint_before
    assert {
        p.name: p.read_bytes() for p in coord.receipts_dir.glob("rcpt_*.json")
    } == receipts_before

    # Data Library visibility
    manager = ResearchDatasetManager(tmp_path)
    listed = {s.manifest.snapshot_id for s in manager.list_snapshots()}
    assert snapshot.manifest.snapshot_id in listed

    # Model Laboratory eligibility: gap-aware preparation succeeds, strict does not.
    with pytest.raises(DatasetManagerError):
        manager.prepare_dataset()
    merged = manager.prepare_dataset(
        gap_aware_development=True,
        snapshot_id="rds_eurusd_m1_test_merged_gap_aware",
    )
    assert merged.verify_integrity() is True
    assert merged.manifest.total_candles_retained == COLLECTED
    assert merged.manifest.snapshot_id != snapshot.manifest.snapshot_id
    assert merged.manifest.duplicate_boundaries_deduplicated == 0

    # Discovery keeps the strict inventory view separate from the authorized one.
    strict = {s.path.resolve() for s in manager.discover_sources() if s.is_eligible}
    gap_aware = {s.path.resolve() for s in manager.discover_sources(gap_aware_development=True)}
    job_paths = {(tmp_path / p).resolve() for p in report["verified_parquet_paths"]}
    assert job_paths.isdisjoint(strict)
    assert job_paths <= gap_aware


def test_missing_physical_parquet_blocks_registration(
    tmp_path: Path,
    small_verified_floor: None,
) -> None:
    """A receipt-bound file that no longer exists must fail closed."""
    coord, job_id = _build_partial_job(tmp_path)
    report = coord.verify_job_integrity(job_id)
    target = tmp_path / report["verified_parquet_paths"][0]
    target.unlink()

    with pytest.raises(ValueError, match=r"not found|missing or ineligible"):
        coord.create_snapshot_for_job(job_id, integrity=report)
    assert _snapshot_dirs(tmp_path) == []


def test_tampered_parquet_blocks_registration(
    tmp_path: Path,
    small_verified_floor: None,
) -> None:
    """A modified Parquet file is rejected by receipt-bound checksums."""
    coord, job_id = _build_partial_job(tmp_path)
    report = coord.verify_job_integrity(job_id)
    target = tmp_path / report["verified_parquet_paths"][0]
    target.write_bytes(target.read_bytes() + b"\x00")

    with pytest.raises(ValueError, match=r"checksum|missing or ineligible|stale"):
        coord.create_snapshot_for_job(job_id, integrity=report)
    assert _snapshot_dirs(tmp_path) == []


def test_tampered_receipt_blocks_registration(
    tmp_path: Path,
    small_verified_floor: None,
) -> None:
    """A receipt whose Parquet checksum no longer matches must fail closed."""
    coord, job_id = _build_partial_job(tmp_path)
    report = coord.verify_job_integrity(job_id)
    receipt_path = next(coord.receipts_dir.glob(f"rcpt_{job_id}_*.json"))
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    data["parquet_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match=r"checksum|ineligible|stale|invalid"):
        coord.create_snapshot_for_job(job_id, integrity=report)
    assert _snapshot_dirs(tmp_path) == []


def test_ineligible_provenance_blocks_registration(
    tmp_path: Path,
    small_verified_floor: None,
) -> None:
    """Synthetic-labelled provenance can never authorize a research snapshot."""
    coord, job_id = _build_partial_job(tmp_path)
    receipt_path = next(coord.receipts_dir.glob(f"rcpt_{job_id}_*.json"))
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    data["source_provenance"] = "SYNTHETIC_TEST_FIXTURE"
    receipt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    report = coord.verify_job_integrity(job_id)
    assert gap_aware_development_eligible(report) is False
    with pytest.raises(
        ValueError, match=r"not eligible for an immutable research snapshot|failed integrity"
    ):
        coord.create_snapshot_for_job(job_id, integrity=report)
    assert _snapshot_dirs(tmp_path) == []


def test_repeated_identical_acquisition_is_not_a_conflict(
    tmp_path: Path,
    small_verified_floor: None,
) -> None:
    """Re-acquiring byte-identical content is legitimate, not an integrity conflict."""
    coord, job_id = _build_partial_job(tmp_path)
    # A second job re-acquires exactly the same immutable candles. Its requested
    # range differs by one minute so the two job ids cannot collide.
    other_job, _, _ = coord.plan_collection(
        symbol="EURUSD",
        start_utc=JOB_START,
        end_utc="2026-11-23T12:01:00+00:00",
        timeframe_seconds=60,
    )
    coord.record_collected_batch(other_job, _auth_candles(COLLECTED, START_TS), is_synthetic=False)

    report = coord.verify_job_integrity(job_id)
    assert report["errors"] == []
    assert report["verified"] is False  # still partial: 2 bars remain uncollected
    assert report["unique_verified_candles"] == COLLECTED

    snapshot = coord.create_snapshot_for_job(job_id, integrity=report)
    # Identical observations must not be counted twice.
    assert snapshot.manifest.total_candles_retained == COLLECTED
    assert snapshot.manifest.duplicate_boundaries_deduplicated == 0

    other_report = coord.verify_job_integrity(other_job)
    assert other_report["errors"] == []


def test_conflicting_receipt_hash_for_one_path_blocks_registration(
    tmp_path: Path,
    small_verified_floor: None,
) -> None:
    """Two receipts claiming different content for one path is a genuine conflict."""
    coord, job_id = _build_partial_job(tmp_path)
    receipt_path = next(coord.receipts_dir.glob(f"rcpt_{job_id}_*.json"))
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    # A second receipt for the same path with a different claimed checksum.
    conflict = dict(data)
    conflict["receipt_id"] = str(data["receipt_id"]).replace(job_id, job_id + "_dup")
    conflict["parquet_sha256"] = "f" * 64
    conflict_path = coord.receipts_dir / f"{conflict['receipt_id']}.json"
    conflict_path.write_text(json.dumps(conflict, indent=2), encoding="utf-8")
    ckpt_path = coord.checkpoints_dir / f"{job_id}.json"
    ckpt = CollectionCheckpoint.load(ckpt_path)
    ckpt.receipt_ids = [*ckpt.receipt_ids, conflict["receipt_id"]]
    ckpt.save(ckpt_path)

    with pytest.raises(ValueError, match=r"conflicting|checksum|ineligible|invalid"):
        coord.create_snapshot_for_job(job_id)
    assert _snapshot_dirs(tmp_path) == []


def test_repeated_registration_is_safe_and_leaves_evidence_intact(
    tmp_path: Path,
    small_verified_floor: None,
) -> None:
    """Registering twice must not corrupt the first snapshot or the evidence.

    Snapshot ids are content-derived and time-stamped, so a second registration
    inside the same second is refused as an existing directory rather than
    overwriting an immutable snapshot. Either outcome leaves the first snapshot
    and all durable evidence byte-identical.
    """
    from iqoption_research.research.dataset_manager import DatasetManagerError

    coord, job_id = _build_partial_job(tmp_path)
    receipts_before = {p.name: p.read_bytes() for p in coord.receipts_dir.glob("rcpt_*.json")}
    first = coord.create_snapshot_for_job(job_id)
    try:
        coord.create_snapshot_for_job(job_id)
    except DatasetManagerError as exc:
        assert "already exists" in str(exc)
    assert first.verify_integrity() is True
    assert {
        p.name: p.read_bytes() for p in coord.receipts_dir.glob("rcpt_*.json")
    } == receipts_before
    ckpt = CollectionCheckpoint.load(coord.checkpoints_dir / f"{job_id}.json")
    assert ckpt.status == CollectionStatus.PARTIALLY_COLLECTED.value
    # Every registered snapshot on disk is still independently verifiable.
    manager = ResearchDatasetManager(tmp_path)
    for snapshot in manager.list_snapshots():
        assert snapshot.verify_integrity() is True
