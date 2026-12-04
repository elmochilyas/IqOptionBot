"""Research Dataset Manager: offline discovery, verification, deduplication, and snapshotting.

Enforces strict research data governance:
1. Discovers authentic EURUSD M1 datasets and V2 collection sessions.
2. Verifies cryptographic checksums, catalog bindings, and availability receipts.
3. Excludes empty sessions (0 candles), corrupted files, synthetic data, OTC, and unverified data.
4. Distinguishes legacy authentic historical data from live-observed collection with receipts.
5. Reconciles cross-session duplicate candle boundaries.
6. Quarantines conflicting OHLCV values rather than silently selecting one.
7. Analyzes continuity, distinguishing scheduled market closures from unscheduled intraday gaps.
8. Writes immutable, versioned, checksum-verified research dataset snapshots.
9. Never mutates original source data; never invents missing candles or timestamps.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pyarrow as pa
import pyarrow.parquet as pq

from iqoption_research.market_data.catalog import CatalogEntry, DatasetCatalog
from iqoption_research.market_data.extended_store import inspect_session
from iqoption_research.market_data.instruments import InstrumentRegistry
from iqoption_research.market_data.parquet_storage import (
    CANDLE_ARROW_SCHEMA,
    read_candles_parquet,
)
from iqoption_research.market_data.sessions import (
    GapClassification,
    get_market_schedule,
)
from iqoption_research.models.market import Candle
from iqoption_research.research.prospective import digest
from iqoption_research.research.reservations import R3_END, R3_START

logger = logging.getLogger(__name__)

DEFAULT_SNAPSHOTS_DIR: Final[Path] = Path("data/research_datasets")
PROVENANCE_LEGACY: Final[str] = "LEGACY_AUTHENTIC_COLLECTION"
PROVENANCE_EXTENDED_LIVE: Final[str] = "EXTENDED_LIVE_COLLECTION"
# Genuine demo/practice-account quotes remain authentic market evidence. Only
# synthetic test-fixture labels are ineligible; wallet classification is not
# treated as a synthetic-data proxy.
AUTHENTIC_SNAPSHOT_PROVENANCE: Final[frozenset[str]] = frozenset({
    PROVENANCE_LEGACY,
    PROVENANCE_EXTENDED_LIVE,
    "AUTHENTIC_BROKER_COLLECTION",
    "BROKER_HISTORICAL",
    "HISTORICAL",
    "HISTORICAL_REUSED",
})
SYNTHETIC_EVIDENCE_MARKERS: Final[tuple[str, ...]] = (
    "SYNTHETIC",
    "TEST_FIXTURE",
    "TEST_EVIDENCE",
    "FAKE",
    "FABRICAT",
    "SIMULAT",
)
# A demo/practice account may be labelled SIMULATED by an operator. That is a
# wallet classification, not a claim that the candles were fabricated. Only
# explicit fixture/synthetic labels are ineligible here.
INELIGIBLE_WALLET_MARKERS: Final[tuple[str, ...]] = (
    "SYNTHETIC",
    "TEST_FIXTURE",
    "TEST_EVIDENCE",
    "FAKE_CANDLE",
)


GAP_AWARE_MIN_VERIFIED_CANDLES: Final[int] = 10000


def _is_sunday_reopen_boundary_gap(gap_item: Mapping[str, Any]) -> bool:
    """True iff an unexplained source gap is strictly a 60s Sun 17:00 America/New_York bar."""
    from zoneinfo import ZoneInfo

    try:
        from_ts = int(gap_item["from_ts"])
        to_ts = int(gap_item["to_ts"])
    except (KeyError, TypeError, ValueError):
        return False
    if (to_ts - from_ts) != 60:
        return False
    dt_ny = datetime.fromtimestamp(from_ts, UTC).astimezone(ZoneInfo("America/New_York"))
    return dt_ny.weekday() == 6 and dt_ny.hour == 17 and dt_ny.minute == 0


def gap_aware_development_eligible(report: Mapping[str, Any] | None) -> bool:
    """Whether a collection job may back a gap-aware development research snapshot.

    The policy is intentionally narrow. A job qualifies only when its integrity
    report carries no integrity errors, its provenance is authentic broker
    collection, it contributes at least :data:`GAP_AWARE_MIN_VERIFIED_CANDLES`
    verified candles, and every uncovered market-open bar is either:
    - classified as confirmed source unavailability (never unexplained), or
    - strictly a single-minute Sunday 17:00 America/New_York reopen boundary.

    A job failing this predicate stays rejected by every snapshot path.
    """
    from iqoption_research.market_data.collection_engine import (
        COVERAGE_CLASSIFIED_UNAVAILABLE,
        COVERAGE_CLASSIFIED_UNEXPLAINED,
    )

    if not report:
        return False
    if report.get("errors"):
        return False
    classification = str(report.get("coverage_classification") or "")
    if classification not in {COVERAGE_CLASSIFIED_UNAVAILABLE, COVERAGE_CLASSIFIED_UNEXPLAINED}:
        return False
    if "AUTHENTIC_BROKER_COLLECTION" not in (report.get("provenance_status") or []):
        return False
    tf_sec = int(report.get("timeframe_seconds") or 60)
    if tf_sec <= 0:
        return False
    confirmed_gaps = 0
    sunday_reopen_gaps = 0
    for gap in report.get("coverage_gaps") or []:
        unexplained_cnt = int(gap.get("unexplained_open_bars") or 0)
        if unexplained_cnt > 0:
            if classification != COVERAGE_CLASSIFIED_UNEXPLAINED:
                return False
            unexplained_list = gap.get("unexplained_source_gaps") or []
            accounted_bars = 0
            for item in unexplained_list:
                if not _is_sunday_reopen_boundary_gap(item):
                    return False
                span = int(item["to_ts"]) - int(item["from_ts"])
                if span % tf_sec != 0:
                    return False
                accounted_bars += span // tf_sec
            if accounted_bars != unexplained_cnt:
                return False
            sunday_reopen_gaps += unexplained_cnt
        confirmed_gaps += len(gap.get("confirmed_source_gaps") or [])
    if confirmed_gaps + sunday_reopen_gaps <= 0:
        return False
    if classification == COVERAGE_CLASSIFIED_UNEXPLAINED and sunday_reopen_gaps == 0:
        return False
    return int(report.get("unique_verified_candles") or 0) >= GAP_AWARE_MIN_VERIFIED_CANDLES


class DatasetManagerError(Exception):
    """Base exception for research dataset preparation errors."""


class DatasetIntegrityError(DatasetManagerError):
    """Raised when source or snapshot checksum/integrity verification fails."""


class ConflictingDataError(DatasetManagerError):
    """Raised when conflicting market data cannot be reconciled."""


@dataclass(frozen=True, slots=True)
class DiscoveredSource:
    """A discovered candidate dataset or collection session."""

    source_id: str
    source_type: str  # "CATALOG_PARQUET" | "EXTENDED_SESSION"
    path: Path
    candle_count: int
    from_ts: int
    to_ts: int
    from_utc: str
    to_utc: str
    is_eligible: bool
    exclusion_reason: str | None
    provenance_class: str
    wallet_classification: str
    sha256_checksum: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "path": str(self.path),
            "candle_count": self.candle_count,
            "from_ts": self.from_ts,
            "to_ts": self.to_ts,
            "from_utc": self.from_utc,
            "to_utc": self.to_utc,
            "is_eligible": self.is_eligible,
            "exclusion_reason": self.exclusion_reason,
            "provenance_class": self.provenance_class,
            "wallet_classification": self.wallet_classification,
            "sha256_checksum": self.sha256_checksum,
        }


@dataclass(frozen=True, slots=True)
class QuarantinedConflict:
    """A boundary timestamp with conflicting OHLCV across sources, quarantined from training."""

    boundary_ts: int
    boundary_utc: str
    sources: list[dict[str, Any]]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "boundary_ts": self.boundary_ts,
            "boundary_utc": self.boundary_utc,
            "sources": self.sources,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class GapRecord:
    """An observed time gap between consecutive candles."""

    from_ts: int
    to_ts: int
    from_utc: str
    to_utc: str
    duration_seconds: int
    gap_type: str  # "SCHEDULED_WEEKEND_CLOSURE" | "UNSCHEDULED_INTRADAY_GAP"

    @property
    def gap_minutes(self) -> int:
        return self.duration_seconds // 60

    @property
    def classification(self) -> str:
        return self.gap_type

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_ts": self.from_ts,
            "to_ts": self.to_ts,
            "from_utc": self.from_utc,
            "to_utc": self.to_utc,
            "duration_seconds": self.duration_seconds,
            "gap_minutes": self.gap_minutes,
            "gap_type": self.gap_type,
            "classification": self.classification,
        }


@dataclass(frozen=True, slots=True)
class ResearchDatasetManifest:
    """Tamper-evident specification of a prepared research dataset snapshot."""

    snapshot_id: str
    created_at_utc: str
    dataset_version: str
    symbol: str
    candle_size_seconds: int
    from_ts: int
    to_ts: int
    from_utc: str
    to_utc: str
    total_candles_discovered: int
    total_candles_retained: int
    duplicate_boundaries_deduplicated: int
    conflicts_quarantined_count: int
    conflicts_quarantined: list[dict[str, Any]]
    unscheduled_gaps_count: int
    unscheduled_gaps: list[dict[str, Any]]
    scheduled_closures_count: int
    scheduled_closures: list[dict[str, Any]]
    provenance_breakdown: dict[str, int]
    source_files: list[dict[str, Any]]
    eligibility_rules: list[str]
    sha256_checksum: str
    wallet_classification: str = "UNKNOWN_WALLET_EVIDENCE"

    @property
    def total_candles(self) -> int:
        return self.total_candles_retained

    @property
    def deduplicated_boundaries_count(self) -> int:
        return self.duplicate_boundaries_deduplicated

    @property
    def quarantined_conflicts_count(self) -> int:
        return self.conflicts_quarantined_count

    @property
    def quarantined_conflict_timestamps(self) -> list[int]:
        return [c.get("boundary_ts", c.get("timestamp", 0)) for c in self.conflicts_quarantined]

    @property
    def weekend_closures(self) -> list[dict[str, Any]]:
        return self.scheduled_closures

    @property
    def intraday_gaps(self) -> list[dict[str, Any]]:
        return self.unscheduled_gaps

    @property
    def date_range_start_utc(self) -> str:
        return self.from_utc

    @property
    def date_range_end_utc(self) -> str:
        return self.to_utc

    @property
    def parquet_sha256(self) -> str:
        return self.sha256_checksum

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResearchDatasetSnapshot:
    """In-memory representation of a verified research dataset snapshot."""

    manifest: ResearchDatasetManifest
    parquet_path: Path
    manifest_path: Path

    @property
    def candles_path(self) -> Path:
        return self.parquet_path

    @property
    def path(self) -> Path:
        return self.parquet_path.parent

    def verify_integrity(self) -> bool:
        """Verify cryptographic integrity of both the manifest and the candles Parquet file."""
        if not self.manifest_path.is_file() or not self.parquet_path.is_file():
            return False
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False

        claimed_manifest_sha = data.get("manifest_sha256")
        if not claimed_manifest_sha or not isinstance(claimed_manifest_sha, str):
            return False

        clean_data = {k: v for k, v in data.items() if k != "manifest_sha256"}
        if digest(clean_data) != claimed_manifest_sha:
            return False

        parquet_bytes = self.parquet_path.read_bytes()
        actual_parquet_sha = hashlib.sha256(parquet_bytes).hexdigest()
        if actual_parquet_sha != self.manifest.sha256_checksum:
            return False
        return actual_parquet_sha == data.get("sha256_checksum")

    def load_candles(self) -> list[Candle]:
        """Load and verify all candles from the snapshot Parquet file."""
        return read_candles_parquet(
            self.parquet_path,
            expected_symbol=self.manifest.symbol,
            verify_checksum=True,
            expected_checksum=self.manifest.sha256_checksum,
        )


class ResearchDatasetManager:
    """Manages offline research dataset discovery, validation, deduplication, and snapshotting."""

    ELIGIBILITY_RULES: Final[list[str]] = [
        "symbol == 'EURUSD' and active_id == 1",
        "candle_size_seconds == 60 (M1 timeframe)",
        "is_otc == False (zero OTC fallback allowed)",
        "is_synthetic == False (authentic broker quotes only)",
        "candle_count > 0 and valid_candles > 0 (empty sessions excluded)",
        "structural_integrity_passed == True / VERIFIED status",
        "file SHA-256 matches catalog or receipt inventory",
    ]

    def __init__(self, root: Path | None = None) -> None:
        self.root = root.resolve() if root is not None else Path().resolve()

    def _get_catalog(self) -> tuple[DatasetCatalog, Path] | None:
        """Locate and return the primary DatasetCatalog instance and its base directory."""
        catalog_candidates = [
            self.root / "data" / "datasets" / "catalog.db",
            self.root / "datasets" / "catalog.db",
            self.root / "data" / "catalog.db",
            self.root / "catalog.db",
        ]
        for p in catalog_candidates:
            if p.is_file():
                try:
                    return DatasetCatalog(p), p.parent
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Error loading catalog at %s: %s", p, exc)
        return None

    def _validate_catalog_parquet_source(self, s: DiscoveredSource) -> CatalogEntry:
        """Validate a CATALOG_PARQUET source strictly against the trusted DatasetCatalog.

        Requires matching dataset ID, source path, symbol, instrument ID, timeframe,
        synthetic/OTC flags, candle count, structural-integrity status, and checksums.
        Rejects missing or mismatched catalog entries.
        Do not trust caller-supplied is_eligible, provenance_class, or checksum fields.
        """
        cat_info = self._get_catalog()
        if cat_info is None:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} rejected: "
                f"no dataset catalog database found under {self.root}"
            )
        cat, catalog_base = cat_info
        entry = cat.get_dataset(s.source_id)
        if entry is None:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} is not registered in catalog ({cat.db_path})"
            )
        if s.source_id != entry.dataset_id:
            raise DatasetIntegrityError(
                f"Catalog parquet source ID mismatch: caller claimed {s.source_id}, "
                f"catalog entry has {entry.dataset_id}"
            )

        # Resolve expected paths from entry.file_path
        entry_p = Path(entry.file_path)
        valid_paths: list[Path] = []
        if entry_p.is_absolute():
            valid_paths.append(entry_p.resolve())
        else:
            valid_paths.append((catalog_base / entry_p).resolve())
            valid_paths.append((self.root / entry_p).resolve())

        if not s.path.exists():
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} file does not exist: {s.path}"
            )
        s_path_resolved = s.path.resolve()
        if s_path_resolved not in valid_paths:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} path mismatch: "
                f"path {s.path} (resolved {s_path_resolved}) does not match catalog registered path"
            )
        if not s.path.is_file():
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} path is not a file: {s.path}"
            )

        # Verify symbol and active_id against registered regular-market instruments
        from iqoption_research.market_data.instruments import InstrumentRegistry

        try:
            inst = InstrumentRegistry.get(entry.symbol)
        except Exception as exc:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} instrument mismatch: unsupported instrument; "
                f"catalog symbol={entry.symbol}, active_id={entry.active_id}"
            ) from exc
        if inst.is_otc or entry.active_id != inst.active_id:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} instrument mismatch: "
                f"catalog symbol={entry.symbol}, active_id={entry.active_id} "
                f"(expected {inst.symbol} / {inst.active_id}, non-OTC)"
            )

        # Verify timeframe (M1=60s for all regular instruments; S5=5s only for EURUSD/EURUSD_OP)
        allowed_tfs = {5, 60} if inst.symbol in {"EURUSD", "EURUSD_OP"} else {60}
        if entry.candle_size_seconds not in allowed_tfs:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} timeframe mismatch: "
                f"catalog candle_size_seconds={entry.candle_size_seconds} not in {sorted(allowed_tfs)}"
            )

        # Verify synthetic / OTC flags
        if entry.is_otc:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} has is_otc=True in catalog (OTC prohibited)"
            )
        if entry.is_synthetic:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} has is_synthetic=True in catalog "
                "(synthetic prohibited)"
            )

        # Verify candle count
        if entry.candle_count <= 0:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} has non-positive candle count in catalog "
                f"({entry.candle_count})"
            )
        if s.candle_count != entry.candle_count:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} candle count mismatch: "
                f"caller claimed {s.candle_count}, catalog has {entry.candle_count}"
            )

        # Verify structural integrity
        if not entry.structural_integrity_passed:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} structural integrity failed in catalog"
            )

        # Verify actual file on disk
        actual_sha = hashlib.sha256(s.path.read_bytes()).hexdigest()
        if actual_sha != entry.sha256_checksum:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} file checksum mismatch: "
                f"actual {actual_sha} != catalog {entry.sha256_checksum}"
            )
        if s.sha256_checksum and s.sha256_checksum != entry.sha256_checksum:
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} caller checksum mismatch: "
                f"caller claimed {s.sha256_checksum}, catalog has {entry.sha256_checksum}"
            )

        # Verify Parquet table rows
        try:
            pq_file = pq.ParquetFile(s.path)
            if pq_file.metadata.num_rows != entry.candle_count:
                raise DatasetIntegrityError(
                    f"Catalog parquet source {s.source_id} row count mismatch: "
                    f"file has {pq_file.metadata.num_rows}, catalog has {entry.candle_count}"
                )
        except Exception as exc:
            if isinstance(exc, DatasetIntegrityError):
                raise
            raise DatasetIntegrityError(
                f"Catalog parquet source {s.source_id} corrupt: {exc}"
            ) from exc

        # Verify metadata sidecar if catalog entry specifies metadata_sha256
        if entry.metadata_sha256:
            meta_path = s.path.with_suffix(".meta.json")
            if not meta_path.is_file():
                raise DatasetIntegrityError(
                    f"Catalog parquet source {s.source_id} missing sidecar metadata file: "
                    f"{meta_path}"
                )
            actual_meta_sha = hashlib.sha256(meta_path.read_bytes()).hexdigest()
            if actual_meta_sha != entry.metadata_sha256:
                raise DatasetIntegrityError(
                    f"Catalog parquet source {s.source_id} sidecar checksum mismatch: "
                    f"actual {actual_meta_sha} != catalog {entry.metadata_sha256}"
                )

        return entry

    def _collection_eligibility(
        self, *, verify: bool = True, gap_aware_development: bool = False
    ) -> dict[Path, str | None]:
        """Apply the complete-job policy to receipt-bound historical sources.

        Legacy catalog files retain their established policy. A repeated file
        may qualify through any fully verified acquisition, never through a
        checkpoint's cached completion flag alone.

        ``gap_aware_development`` additionally accepts sources bound to a job that
        satisfies :func:`gap_aware_development_eligible`, the operator-approved
        policy for gap-aware development research snapshots. It always runs a
        fresh integrity verification: the widened acceptance set must never rest
        on a checkpoint's cached completion flag.
        """
        from iqoption_research.market_data.collection_engine import HistoricalCollectionCoordinator

        bindings: dict[Path, set[str]] = {}
        for path in (self.root / "data/collection_receipts").glob("rcpt_*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                target = (self.root / data["parquet_relative_path"]).resolve()
                bindings.setdefault(target, set()).add(str(data["job_id"]))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if not bindings:
            return {}
        all_jobs = {job for jobs in bindings.values() for job in jobs}
        if not verify and not gap_aware_development:
            # Discovery is an inventory estimate, never snapshot authorization.
            # Do not compete with an active Collection Center verification.
            complete: set[str] = set()
            for job in all_jobs:
                try:
                    checkpoint = json.loads(
                        (self.root / "data/collection_checkpoints" / f"{job}.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    if checkpoint.get("status") in {"COMPLETED_VERIFIED", "COMPLETED"}:
                        complete.add(job)
                except (OSError, ValueError):
                    continue
            return {
                path: None if jobs & complete else "INELIGIBLE_COLLECTION_COVERAGE_OR_INTEGRITY"
                for path, jobs in bindings.items()
            }
        coordinator = HistoricalCollectionCoordinator(self.root)
        reports = {job: coordinator.verify_job_integrity(job) for job in sorted(all_jobs)}
        verified_paths: dict[str, set[str]] = {
            job: {
                str((self.root / p).resolve())
                for p in reports[job].get("verified_parquet_paths", [])
            }
            for job in all_jobs
        }
        acceptable: set[str] = set()
        for job in all_jobs:
            report = reports[job]
            if report.get("verified") or (
                gap_aware_development and gap_aware_development_eligible(report)
            ):
                acceptable.add(job)
        return {
            path: (
                None
                if any(
                    job in acceptable and str(path) in verified_paths[job] for job in jobs_of_path
                )
                else "INELIGIBLE_COLLECTION_COVERAGE_OR_INTEGRITY"
            )
            for path, jobs_of_path in bindings.items()
        }

    def discover_sources(self, *, gap_aware_development: bool = False) -> list[DiscoveredSource]:
        """Scan data catalogs and extended collection directories for potential datasets.

        ``gap_aware_development`` widens the collection-coverage gate for
        receipt-bound sources so a gap-aware development snapshot can be built
        from independently verified observations of a partially collected job.
        Every other eligibility rule is unchanged.
        """
        sources: list[DiscoveredSource] = []
        collection_eligibility = self._collection_eligibility(
            verify=gap_aware_development,
            gap_aware_development=gap_aware_development,
        )

        # 1. Discover catalogued Parquet datasets (e.g. data/datasets/catalog.db)
        cat_info = self._get_catalog()
        if cat_info is not None:
            catalog, catalog_base = cat_info
            try:
                for entry in catalog.find_datasets():
                    entry_path = Path(entry.file_path)
                    if entry_path.is_absolute():
                        parquet_full = entry_path
                    elif (catalog_base / entry_path).is_file():
                        parquet_full = catalog_base / entry_path
                    elif (self.root / entry_path).is_file():
                        parquet_full = self.root / entry_path
                    else:
                        parquet_full = catalog_base / entry_path
                    is_eligible = True
                    reason = None

                    try:
                        inst = InstrumentRegistry.get(entry.symbol)
                        symbol_ok = (not inst.is_otc) and (entry.active_id == inst.active_id)
                    except Exception:  # noqa: BLE001
                        symbol_ok = False

                    if not symbol_ok:
                        is_eligible = False
                        reason = f"INELIGIBLE_SYMBOL_{entry.symbol}_{entry.active_id}"
                    elif entry.is_otc:
                        is_eligible = False
                        reason = "INELIGIBLE_OTC_SUBSTITUTION_FORBIDDEN"
                    elif entry.is_synthetic:
                        is_eligible = False
                        reason = "INELIGIBLE_SYNTHETIC_DATA"
                    elif entry.candle_size_seconds not in {5, 60}:
                        is_eligible = False
                        reason = f"INELIGIBLE_TIMEFRAME_{entry.candle_size_seconds}"
                    elif entry.candle_size_seconds == 5 and entry.symbol not in {
                        "EURUSD",
                        "EURUSD_OP",
                    }:
                        is_eligible = False
                        reason = f"INELIGIBLE_5S_SYMBOL_{entry.symbol}"
                    elif entry.candle_count <= 0:
                        is_eligible = False
                        reason = "INELIGIBLE_EMPTY_DATASET"
                    elif not entry.structural_integrity_passed:
                        is_eligible = False
                        reason = "INELIGIBLE_FAILED_STRUCTURAL_INTEGRITY"
                    elif not parquet_full.is_file():
                        is_eligible = False
                        reason = "INELIGIBLE_FILE_NOT_FOUND"
                    else:
                        # Verify on-disk checksum
                        actual_sha = hashlib.sha256(parquet_full.read_bytes()).hexdigest()
                        if actual_sha != entry.sha256_checksum:
                            is_eligible = False
                            reason = "INELIGIBLE_CHECKSUM_MISMATCH"

                    collection_reason = collection_eligibility.get(parquet_full.resolve())
                    if collection_reason:
                        is_eligible = False
                        reason = collection_reason
                    sources.append(
                        DiscoveredSource(
                            source_id=entry.dataset_id,
                            source_type="CATALOG_PARQUET",
                            path=parquet_full,
                            candle_count=entry.candle_count,
                            from_ts=entry.from_ts,
                            to_ts=entry.to_ts,
                            from_utc=entry.from_utc,
                            to_utc=entry.to_utc,
                            is_eligible=is_eligible,
                            exclusion_reason=reason,
                            provenance_class=PROVENANCE_LEGACY,
                            wallet_classification="UNKNOWN",
                            sha256_checksum=entry.sha256_checksum,
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error reading catalog at %s: %s", catalog.db_path, exc)

        # 2. Discover Extended Collection sessions (e.g. data/extended_collection/collection_*)
        extended_candidates = [
            self.root / "data" / "extended_collection",
            self.root / "extended_collection",
        ]
        extended_dir = next((p for p in extended_candidates if p.is_dir()), None)
        if extended_dir is not None:
            for session_dir in sorted(extended_dir.glob("collection_*")):
                if not session_dir.is_dir():
                    continue
                try:
                    info = inspect_session(session_dir)
                    valid_candles = info.get("valid_candles", 0)
                    boundaries = info.get("boundaries", [])
                    earliest = min(boundaries) if boundaries else 0
                    latest = max(boundaries) if boundaries else 0
                    earliest_utc = (
                        datetime.fromtimestamp(earliest, UTC).isoformat() if earliest else ""
                    )
                    latest_utc = datetime.fromtimestamp(latest, UTC).isoformat() if latest else ""

                    is_eligible = True
                    reason = None
                    if valid_candles == 0:
                        is_eligible = False
                        reason = "INELIGIBLE_EMPTY_ZERO_CANDLES"
                    elif info.get("integrity") not in ("VERIFIED", "VERIFIED_PARTIAL"):
                        is_eligible = False
                        reason = f"INELIGIBLE_INTEGRITY_{info.get('integrity')}"
                    elif info.get("symbol"):
                        try:
                            inst = InstrumentRegistry.get(str(info.get("symbol")))
                            if inst.is_otc:
                                is_eligible = False
                                reason = "INELIGIBLE_OTC_SUBSTITUTION_FORBIDDEN"
                        except Exception:  # noqa: BLE001
                            is_eligible = False
                            reason = f"INELIGIBLE_SYMBOL_{info.get('symbol')}"
                    else:
                        is_eligible = False
                        reason = f"INELIGIBLE_SYMBOL_{info.get('symbol')}"

                    sources.append(
                        DiscoveredSource(
                            source_id=info.get("session_id", session_dir.name),
                            source_type="EXTENDED_SESSION",
                            path=session_dir,
                            candle_count=valid_candles,
                            from_ts=earliest,
                            to_ts=latest,
                            from_utc=earliest_utc,
                            to_utc=latest_utc,
                            is_eligible=is_eligible,
                            exclusion_reason=reason,
                            provenance_class=PROVENANCE_EXTENDED_LIVE,
                            wallet_classification=info.get("wallet_classification", "UNKNOWN"),
                            sha256_checksum=hashlib.sha256(
                                (session_dir / "manifest.json").read_bytes()
                                if (session_dir / "manifest.json").is_file()
                                else (session_dir / "session.json").read_bytes()
                            ).hexdigest(),
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    sources.append(
                        DiscoveredSource(
                            source_id=session_dir.name,
                            source_type="EXTENDED_SESSION",
                            path=session_dir,
                            candle_count=0,
                            from_ts=0,
                            to_ts=0,
                            from_utc="",
                            to_utc="",
                            is_eligible=False,
                            exclusion_reason=f"INELIGIBLE_INSPECTION_FAILED_{type(exc).__name__}",
                            provenance_class=PROVENANCE_EXTENDED_LIVE,
                            wallet_classification="UNKNOWN",
                            sha256_checksum="",
                        )
                    )

        return sorted(sources, key=lambda s: s.source_id)

    def prepare_dataset(
        self,
        sources: list[DiscoveredSource] | None = None,
        *,
        output_dir: Path | None = None,
        snapshot_id: str | None = None,
        max_gap_minutes: int = 10,
        gap_aware_development: bool = False,
        purpose: str = "DEVELOPMENT",
    ) -> ResearchDatasetSnapshot:
        """Merge, deduplicate, conflict-quarantine, and snapshot eligible research data.

        Returns an immutable ResearchDatasetSnapshot with tamper-evident manifest.
        """
        catalog_entries_by_source_id: dict[str, CatalogEntry] = {}

        if sources is None:
            all_sources = self.discover_sources(gap_aware_development=gap_aware_development)
            sources = [s for s in all_sources if s.is_eligible]
            collection_eligibility = self._collection_eligibility(
                gap_aware_development=gap_aware_development
            )
            sources = [s for s in sources if not collection_eligibility.get(s.path.resolve())]
            cat_info = self._get_catalog()
            if cat_info is not None:
                cat, _ = cat_info
                for s in sources:
                    if s.source_type == "CATALOG_PARQUET":
                        entry = cat.get_dataset(s.source_id)
                        if entry is not None:
                            catalog_entries_by_source_id[s.source_id] = entry
        else:
            # Enforce documented eligibility rules on caller-supplied sources
            collection_eligibility = self._collection_eligibility(
                gap_aware_development=gap_aware_development
            )
            for s in sources:
                reason = collection_eligibility.get(s.path.resolve())
                if reason:
                    raise DatasetIntegrityError(f"{s.source_id}: {reason}")
                if not s.is_eligible:
                    raise DatasetIntegrityError(
                        f"Ineligible source supplied to prepare_dataset: {s.source_id} "
                        f"({s.exclusion_reason})"
                    )
                if s.candle_count <= 0:
                    raise DatasetIntegrityError(
                        f"Empty source (0 candles) supplied to prepare_dataset: {s.source_id}"
                    )
                if not s.path.exists():
                    raise DatasetIntegrityError(f"Source path does not exist: {s.path}")
                if s.source_type == "EXTENDED_SESSION":
                    try:
                        info = inspect_session(s.path)
                    except Exception as exc:
                        raise DatasetIntegrityError(
                            f"Extended session source {s.source_id} failed inspection: {exc}"
                        ) from exc

                    integrity = info.get("integrity")
                    if integrity not in (
                        "VERIFIED",
                        "VERIFIED_PARTIAL",
                        "VERIFIED_PARTIAL / INTERRUPTED_OR_ACTIVE",
                    ):
                        raise DatasetIntegrityError(
                            f"Extended session source {s.source_id} integrity invalid: {integrity}"
                        )
                    valid_candles = info.get("valid_candles", 0)
                    if valid_candles <= 0:
                        raise DatasetIntegrityError(
                            f"Extended session source {s.source_id} contains zero valid candles"
                        )
                    sym = str(info.get("symbol") or "")
                    try:
                        inst = InstrumentRegistry.get(sym)
                    except Exception as exc:
                        raise DatasetIntegrityError(
                            f"Extended session source {s.source_id} unsupported symbol {sym!r}"
                        ) from exc
                    if inst.is_otc:
                        raise DatasetIntegrityError(
                            f"Extended session {s.source_id} has is_otc=True (OTC prohibited)"
                        )
                    if info.get("is_otc"):
                        raise DatasetIntegrityError(
                            f"Extended session {s.source_id} has is_otc=True (OTC prohibited)"
                        )
                    if info.get("is_synthetic"):
                        raise DatasetIntegrityError(
                            f"Extended session {s.source_id} has is_synthetic=True "
                            "(synthetic prohibited)"
                        )
                    if info.get("uncommitted_files"):
                        raise DatasetIntegrityError(
                            f"Extended session {s.source_id} contains uncommitted files: "
                            f"{info.get('uncommitted_files')}"
                        )
                    if s.candle_count != valid_candles:
                        raise DatasetIntegrityError(
                            f"Extended session source {s.source_id} candle count mismatch: "
                            f"caller claimed {s.candle_count}, inspected {valid_candles}"
                        )
                    # Check checksum
                    manifest_p = s.path / "manifest.json"
                    session_p = s.path / "session.json"
                    actual_sha = hashlib.sha256(
                        manifest_p.read_bytes() if manifest_p.is_file() else session_p.read_bytes()
                    ).hexdigest()
                    if s.sha256_checksum and s.sha256_checksum != actual_sha:
                        raise DatasetIntegrityError(
                            f"Extended session source {s.source_id} checksum mismatch: "
                            f"caller claimed {s.sha256_checksum}, inspected {actual_sha}"
                        )
                    inspected_wallet = info.get("wallet_classification", "UNKNOWN")
                    if s.wallet_classification and s.wallet_classification != inspected_wallet:
                        raise DatasetIntegrityError(
                            f"Extended session source {s.source_id} wallet mismatch: "
                            f"caller={s.wallet_classification}, inspected={inspected_wallet}"
                        )
                elif s.source_type == "CATALOG_PARQUET":
                    entry = self._validate_catalog_parquet_source(s)
                    catalog_entries_by_source_id[s.source_id] = entry

        if not sources:
            raise DatasetManagerError("No eligible authentic datasets available for preparation")

        out_base = (
            output_dir.resolve()
            if output_dir is not None
            else (self.root / DEFAULT_SNAPSHOTS_DIR).resolve()
        )
        out_base.mkdir(parents=True, exist_ok=True)

        # 1. Load candles from all eligible sources
        # Map: from_ts -> list of (Candle, source_id, provenance_class)
        boundary_candles: dict[int, list[tuple[Candle, str, str]]] = {}
        total_discovered = 0
        source_manifest_records: list[dict[str, Any]] = []

        for src in sources:
            loaded_for_src: list[Candle] = []
            if src.source_type == "CATALOG_PARQUET":
                entry = catalog_entries_by_source_id.get(src.source_id)
                if entry is None:
                    entry = self._validate_catalog_parquet_source(src)
                    catalog_entries_by_source_id[src.source_id] = entry
                loaded_for_src = read_candles_parquet(
                    src.path,
                    catalog_entry=entry,
                    verify_checksum=True,
                )
            elif src.source_type == "EXTENDED_SESSION":
                # Load candles from receipts
                for receipt_path in sorted((src.path / "receipts").glob("*.json")):
                    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
                    catalog_dict = receipt_data["catalog_entry"]
                    entry = CatalogEntry(**catalog_dict)
                    parquet_file = (src.path / "datasets" / entry.file_path).resolve()
                    if parquet_file.is_file():
                        page_candles = read_candles_parquet(parquet_file, catalog_entry=entry)
                        loaded_for_src.extend(page_candles)

            total_discovered += len(loaded_for_src)
            source_manifest_records.append({
                "source_id": src.source_id,
                "source_type": src.source_type,
                "path": str(src.path),
                "candle_count": len(loaded_for_src),
                "sha256": src.sha256_checksum,
                "provenance": src.provenance_class,
                "wallet_classification": src.wallet_classification,
            })

            for c in loaded_for_src:
                boundary_candles.setdefault(c.from_ts, []).append((
                    c,
                    src.source_id,
                    src.provenance_class,
                ))

        # 2. Cross-session Deduplication and Conflict Quarantine
        retained_candles: list[Candle] = []
        provenance_counts: dict[str, int] = {
            PROVENANCE_LEGACY: 0,
            PROVENANCE_EXTENDED_LIVE: 0,
        }
        quarantined_conflicts: list[QuarantinedConflict] = []
        duplicate_count = 0

        for from_ts in sorted(boundary_candles.keys()):
            items = boundary_candles[from_ts]
            if len(items) == 1:
                c, _, prov = items[0]
                retained_candles.append(c)
                provenance_counts[prov] = provenance_counts.get(prov, 0) + 1
                continue

            # Multiple records for this boundary: compare OHLCV
            first_c = items[0][0]
            has_conflict = False
            for other_c, _other_src, _ in items[1:]:
                if (
                    abs(first_c.open - other_c.open) > 1e-7
                    or abs(first_c.high - other_c.high) > 1e-7
                    or abs(first_c.low - other_c.low) > 1e-7
                    or abs(first_c.close - other_c.close) > 1e-7
                    or first_c.volume != other_c.volume
                ):
                    has_conflict = True
                    break

            if has_conflict:
                # Conflict detected: quarantine this boundary! Do not silently choose one.
                sources_detail = [
                    {
                        "source_id": s_id,
                        "open": c.open,
                        "high": c.high,
                        "low": c.low,
                        "close": c.close,
                        "volume": c.volume,
                        "provenance": prov,
                    }
                    for c, s_id, prov in items
                ]
                quarantined_conflicts.append(
                    QuarantinedConflict(
                        boundary_ts=from_ts,
                        boundary_utc=datetime.fromtimestamp(from_ts, UTC).isoformat(),
                        sources=sources_detail,
                        reason="OHLCV_DISAGREEMENT_ACROSS_SOURCES",
                    )
                )
            else:
                # Identical OHLCV across sources: deduplicate!
                duplicate_count += len(items) - 1
                # Prefer EXTENDED_LIVE provenance if available among duplicates
                best_item = next(
                    (it for it in items if it[2] == PROVENANCE_EXTENDED_LIVE), items[0]
                )
                c, _, prov = best_item
                retained_candles.append(c)
                provenance_counts[prov] = provenance_counts.get(prov, 0) + 1

        # 3. Sort retained candles chronologically
        retained_candles.sort(key=lambda c: c.from_ts)

        if not retained_candles:
            raise DatasetManagerError(
                "No valid non-conflicting candles remained after deduplication and quarantine"
            )

        from iqoption_research.research.reservations import assert_development_snapshot_allowed

        assert_development_snapshot_allowed(
            self.root,
            from_ts=retained_candles[0].from_ts,
            to_ts=retained_candles[-1].to_ts,
            purpose=purpose,
            snapshot_id=snapshot_id,
        )

        # 4. Gap and Market Closure Analysis
        scheduled_closures: list[GapRecord] = []
        unscheduled_gaps: list[GapRecord] = []

        for i in range(len(retained_candles) - 1):
            curr_to = retained_candles[i].to_ts
            next_from = retained_candles[i + 1].from_ts
            diff = next_from - curr_to
            if diff > 0 and (diff >= 60 or max_gap_minutes > 0):
                start_dt = datetime.fromtimestamp(curr_to, UTC)
                end_dt = datetime.fromtimestamp(next_from, UTC)
                classification = get_market_schedule(retained_candles[0].symbol).classify_gap(
                    start_dt, end_dt
                )
                gap_rec = GapRecord(
                    from_ts=curr_to,
                    to_ts=next_from,
                    from_utc=start_dt.isoformat(),
                    to_utc=end_dt.isoformat(),
                    duration_seconds=diff,
                    gap_type=classification.value,
                )
                if classification == GapClassification.SCHEDULED_WEEKEND_CLOSURE:
                    scheduled_closures.append(gap_rec)
                else:
                    unscheduled_gaps.append(gap_rec)

        # 5. Write Immutable Snapshot Parquet
        now_utc = datetime.now(UTC)
        date_str = now_utc.strftime("%Y%m%d_%H%M%S")
        if snapshot_id is None:
            content_digest = hashlib.sha256(
                f"{retained_candles[0].from_ts}_{retained_candles[-1].to_ts}_{len(retained_candles)}".encode()
            ).hexdigest()[:12]
            tf_sec = int(retained_candles[0].size)
            tf_tag = "m1" if tf_sec == 60 else f"s{tf_sec}"
            snapshot_id = (
                f"rds_{retained_candles[0].symbol.lower()}_{tf_tag}_{date_str}_{content_digest}"
            )
        else:
            if ".." in snapshot_id or "/" in snapshot_id or "\\" in snapshot_id:
                raise DatasetManagerError(
                    f"Directory traversal detected in snapshot_id: {snapshot_id!r}"
                )
            if not all(c.isalnum() or c in ("_", "-") for c in snapshot_id):
                raise DatasetManagerError(f"Invalid characters in snapshot_id: {snapshot_id!r}")
            resolved_snapshot = (out_base / snapshot_id).resolve()
            try:
                resolved_snapshot.relative_to(out_base.resolve())
            except ValueError as exc:
                raise DatasetManagerError(
                    f"Path traversal attempt in snapshot_id: {snapshot_id!r}"
                ) from exc

        snapshot_dir = out_base / snapshot_id
        if snapshot_dir.exists():
            raise DatasetManagerError(f"Snapshot directory already exists: {snapshot_dir}")

        import shutil

        staging_dir = (
            out_base / f".tmp_{snapshot_id}_{hashlib.sha256(str(now_utc).encode()).hexdigest()[:8]}"
        )
        staging_dir.mkdir(parents=True, exist_ok=False)

        try:
            parquet_path = staging_dir / "candles.parquet"
            manifest_path = staging_dir / "manifest.json"

            # Build Arrow Table
            arrays = {
                "symbol": pa.array([c.symbol for c in retained_candles], type=pa.string()),
                "active_id": pa.array([c.active_id for c in retained_candles], type=pa.int32()),
                "is_otc": pa.array([False for _ in retained_candles], type=pa.bool_()),
                "size_seconds": pa.array([c.size.value for c in retained_candles], type=pa.int32()),
                "from_ts": pa.array([c.from_ts for c in retained_candles], type=pa.int64()),
                "to_ts": pa.array([c.to_ts for c in retained_candles], type=pa.int64()),
                "at_ts": pa.array([c.at_ts for c in retained_candles], type=pa.int64()),
                "open": pa.array([c.open for c in retained_candles], type=pa.float64()),
                "high": pa.array([c.high for c in retained_candles], type=pa.float64()),
                "low": pa.array([c.low for c in retained_candles], type=pa.float64()),
                "close": pa.array([c.close for c in retained_candles], type=pa.float64()),
                "volume": pa.array([c.volume for c in retained_candles], type=pa.int64()),
                "bid": pa.array(
                    [c.bid if c.bid is not None else 0.0 for c in retained_candles],
                    type=pa.float64(),
                ),
                "ask": pa.array(
                    [c.ask if c.ask is not None else 0.0 for c in retained_candles],
                    type=pa.float64(),
                ),
                "is_complete": pa.array([c.is_complete for c in retained_candles], type=pa.bool_()),
                "original_index": pa.array(list(range(len(retained_candles))), type=pa.int32()),
            }
            table = pa.Table.from_arrays(
                [arrays[field.name] for field in CANDLE_ARROW_SCHEMA],
                schema=CANDLE_ARROW_SCHEMA,
            )
            pq.write_table(table, parquet_path, compression="snappy")
            parquet_sha = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

            # Aggregate Wallet Classification
            wallet_vals = {s.wallet_classification for s in sources if s.wallet_classification}
            if not wallet_vals or wallet_vals == {"UNKNOWN"}:
                agg_wallet = "UNKNOWN_WALLET_EVIDENCE"
            elif wallet_vals == {"PRACTICE"}:
                agg_wallet = "PRACTICE"
            elif wallet_vals == {"REAL"}:
                agg_wallet = "REAL"
            elif wallet_vals.issubset({"PRACTICE", "REAL"}):
                agg_wallet = f"MIXED_WALLET_EVIDENCE: {sorted(wallet_vals)}"
            else:
                known = [w for w in wallet_vals if w != "UNKNOWN"]
                if not known:
                    agg_wallet = "UNKNOWN_WALLET_EVIDENCE"
                elif set(known) == {"PRACTICE"}:
                    agg_wallet = "PRACTICE"
                elif set(known) == {"REAL"}:
                    agg_wallet = "REAL"
                else:
                    agg_wallet = f"MIXED_WALLET_EVIDENCE: {sorted(wallet_vals)}"

            # Build Manifest
            manifest = ResearchDatasetManifest(
                snapshot_id=snapshot_id,
                created_at_utc=now_utc.isoformat(),
                dataset_version="1.0",
                symbol=retained_candles[0].symbol,
                candle_size_seconds=int(retained_candles[0].size),
                from_ts=retained_candles[0].from_ts,
                to_ts=retained_candles[-1].to_ts,
                from_utc=datetime.fromtimestamp(retained_candles[0].from_ts, UTC).isoformat(),
                to_utc=datetime.fromtimestamp(retained_candles[-1].to_ts, UTC).isoformat(),
                total_candles_discovered=total_discovered,
                total_candles_retained=len(retained_candles),
                duplicate_boundaries_deduplicated=duplicate_count,
                conflicts_quarantined_count=len(quarantined_conflicts),
                conflicts_quarantined=[c.to_dict() for c in quarantined_conflicts],
                unscheduled_gaps_count=len(unscheduled_gaps),
                unscheduled_gaps=[g.to_dict() for g in unscheduled_gaps],
                scheduled_closures_count=len(scheduled_closures),
                scheduled_closures=[g.to_dict() for g in scheduled_closures],
                provenance_breakdown=provenance_counts,
                source_files=source_manifest_records,
                eligibility_rules=self.ELIGIBILITY_RULES,
                sha256_checksum=parquet_sha,
                wallet_classification=agg_wallet,
            )

            manifest_dict = manifest.to_dict()
            manifest_dict["manifest_sha256"] = digest(manifest_dict)
            manifest_path.write_text(
                json.dumps(manifest_dict, indent=2, sort_keys=True), encoding="utf-8"
            )

            # Atomic move
            staging_dir.rename(snapshot_dir)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

        final_parquet = snapshot_dir / "candles.parquet"
        final_manifest = snapshot_dir / "manifest.json"

        return ResearchDatasetSnapshot(
            manifest=manifest,
            parquet_path=final_parquet,
            manifest_path=final_manifest,
        )

    def prepare_eligible_partition(
        self,
        snapshot_id: str,
        *,
        exclude_provenance: Sequence[str] = ("EXTENDED_LIVE_COLLECTION",),
        split_edges: tuple[float, float, float, float] = (0.60, 0.75, 0.85, 1.0),
        embargo_bars: int = 1,
        output_dir: Path | None = None,
        purpose: str = "DEVELOPMENT",
    ) -> dict[str, Any]:
        """Derive an eligible development partition manifest from a frozen snapshot.

        The source snapshot is never modified. Rows contributed by excluded
        provenance classes (by default EXTENDED_LIVE_COLLECTION sessions, every
        one of which carries CONFLICTING_ACCOUNT_INDICATORS) are dropped, the
        canonical next-bar dataset is rebuilt, and a purged chronological split
        plan is recorded for pre-registration.
        """
        from iqoption_research.research.next_bar import (
            build_next_bar_dataset,
            chronological_split_plan,
        )

        snapshot = next(
            (s for s in self.list_snapshots() if s.manifest.snapshot_id == snapshot_id),
            None,
        )
        if snapshot is None:
            raise DatasetManagerError(f"Snapshot not found: {snapshot_id}")
        if not snapshot.verify_integrity():
            raise DatasetIntegrityError(f"Snapshot integrity verification failed: {snapshot_id}")

        manifest = snapshot.manifest
        from iqoption_research.research.reservations import assert_development_snapshot_allowed

        assert_development_snapshot_allowed(
            self.root,
            from_ts=manifest.from_ts,
            to_ts=manifest.to_ts,
            purpose=purpose,
            snapshot_id=snapshot_id,
        )
        manifest_json = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
        excluded_boundaries: dict[str, list[int]] = {}
        for record in manifest.source_files:
            if record.get("provenance") not in exclude_provenance:
                continue
            if record.get("source_type") != "EXTENDED_SESSION":
                continue
            info = inspect_session(
                self.root / "data/extended_collection" / str(record["source_id"])
            )
            excluded_boundaries[str(record["source_id"])] = sorted(
                int(b) for b in info.get("boundaries") or []
            )
        excluded_ts = {b for values in excluded_boundaries.values() for b in values}

        candles = [c for c in snapshot.load_candles() if c.from_ts not in excluded_ts]
        dataset = build_next_bar_dataset(candles)
        splits = chronological_split_plan(dataset, edges=split_edges, embargo_bars=embargo_bars)

        partition_manifest: dict[str, Any] = {
            "partition_id": f"{snapshot_id}_eligible",
            "source_snapshot_id": snapshot_id,
            "source_snapshot_sha256": manifest.sha256_checksum,
            "source_snapshot_manifest_sha256": manifest_json.get("manifest_sha256"),
            "contract": dataset.contract.to_dict(),
            "contract_signature": dataset.contract.signature(),
            "dataset_fingerprint": dataset.fingerprint,
            "excluded_provenance": list(exclude_provenance),
            "excluded_sessions": excluded_boundaries,
            "excluded_rows": len(excluded_ts),
            "source_rows": len(candles),
            "usable_rows": len(dataset.y),
            "exclusions": dataset.exclusions,
            "label_counts": {
                "up": int((dataset.y == 1).sum()),
                "down": int((dataset.y == 0).sum()),
                "tie": int((dataset.y == -1).sum()),
            },
            "split_edges": list(split_edges),
            "embargo_bars": embargo_bars,
            "splits": {
                name: {
                    "rows": len(indices),
                    "feature_start_min": int(dataset.feature_start[indices].min()),
                    "feature_start_max": int(dataset.feature_start[indices].max()),
                    "expiry_min": int(dataset.expiry[indices].min()),
                    "expiry_max": int(dataset.expiry[indices].max()),
                }
                for name, indices in splits.items()
            },
            "governance": {
                "development_partitions": ["train", "calibration", "selection"],
                "reserved_confirmatory_partition": "test",
                "test_partition_must_not_be_used_for_selection": True,
            },
        }

        out_base = (
            output_dir.resolve()
            if output_dir is not None
            else (self.root / "data/research_partitions").resolve()
        )
        out_base.mkdir(parents=True, exist_ok=True)
        out_path = out_base / f"{partition_manifest['partition_id']}.json"
        out_path.write_text(
            json.dumps(partition_manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        partition_manifest["manifest_path"] = str(out_path)
        return partition_manifest

    def list_snapshots(
        self,
        base_dir: Path | None = None,
        *,
        exclude_confirmatory: bool = False,
    ) -> list[ResearchDatasetSnapshot]:
        """Scan and verify existing research dataset snapshots."""
        snapshots_dir = (
            base_dir.resolve()
            if base_dir is not None
            else (self.root / DEFAULT_SNAPSHOTS_DIR).resolve()
        )
        if not snapshots_dir.is_dir():
            return []

        snapshots: list[ResearchDatasetSnapshot] = []
        for s_dir in sorted(snapshots_dir.glob("rds_*"), reverse=True):
            if not s_dir.is_dir():
                continue
            manifest_file = s_dir / "manifest.json"
            parquet_file = s_dir / "candles.parquet"
            if not manifest_file.is_file() or not parquet_file.is_file():
                continue
            try:
                data = json.loads(manifest_file.read_text(encoding="utf-8"))
                if exclude_confirmatory:
                    start_ts = int(data["from_ts"])
                    end_ts = int(data["to_ts"])
                    r3_start_ts = int(datetime.fromisoformat(R3_START).timestamp())
                    r3_end_ts = int(datetime.fromisoformat(R3_END).timestamp())
                    if start_ts <= r3_end_ts and end_ts >= r3_start_ts:
                        continue
                claimed_sha = data.get("manifest_sha256")
                clean_data = {k: v for k, v in data.items() if k != "manifest_sha256"}
                if (
                    not claimed_sha
                    or not isinstance(claimed_sha, str)
                    or digest(clean_data) != claimed_sha
                ):
                    logger.warning("Manifest integrity mismatch or missing digest in %s", s_dir)
                    continue
                # Verify Parquet checksum
                actual_parquet_sha = hashlib.sha256(parquet_file.read_bytes()).hexdigest()
                if actual_parquet_sha != data["sha256_checksum"]:
                    logger.warning("Parquet checksum mismatch in %s", s_dir)
                    continue

                manifest = ResearchDatasetManifest(
                    snapshot_id=data["snapshot_id"],
                    created_at_utc=data["created_at_utc"],
                    dataset_version=data["dataset_version"],
                    symbol=data["symbol"],
                    candle_size_seconds=data["candle_size_seconds"],
                    from_ts=data["from_ts"],
                    to_ts=data["to_ts"],
                    from_utc=data["from_utc"],
                    to_utc=data["to_utc"],
                    total_candles_discovered=data["total_candles_discovered"],
                    total_candles_retained=data["total_candles_retained"],
                    duplicate_boundaries_deduplicated=data["duplicate_boundaries_deduplicated"],
                    conflicts_quarantined_count=data["conflicts_quarantined_count"],
                    conflicts_quarantined=data.get("conflicts_quarantined", []),
                    unscheduled_gaps_count=data["unscheduled_gaps_count"],
                    unscheduled_gaps=data.get("unscheduled_gaps", []),
                    scheduled_closures_count=data["scheduled_closures_count"],
                    scheduled_closures=data.get("scheduled_closures", []),
                    provenance_breakdown=data["provenance_breakdown"],
                    source_files=data["source_files"],
                    eligibility_rules=data.get("eligibility_rules", []),
                    sha256_checksum=data["sha256_checksum"],
                    wallet_classification=data.get(
                        "wallet_classification", "UNKNOWN_WALLET_EVIDENCE"
                    ),
                )
                snapshots.append(
                    ResearchDatasetSnapshot(
                        manifest=manifest,
                        parquet_path=parquet_file,
                        manifest_path=manifest_file,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load snapshot at %s: %s", s_dir, exc)

        return snapshots

    @staticmethod
    def _contains_synthetic_evidence_marker(
        value: Any,
        markers: tuple[str, ...] = SYNTHETIC_EVIDENCE_MARKERS,
    ) -> bool:
        text = str(value or "").upper()
        return any(marker in text for marker in markers)

    def snapshot_is_genuine(self, snapshot: ResearchDatasetSnapshot) -> bool:
        """Return True only for checksum-valid, authentic, non-synthetic snapshots.

        Genuine market data captured from a demo/practice broker account carries
        a wallet classification such as PRACTICE or DEMO and is still acceptable
        evidence. Explicit synthetic/test-fixture provenance, OTC/synthetic flags,
        and corrupted files are not.
        """
        manifest = snapshot.manifest
        if not snapshot.verify_integrity():
            return False
        if manifest.candle_size_seconds <= 0:
            return False
        # OTC symbols are not genuine exchange-rate coverage even when the
        # manifest omits an explicit is_otc flag.
        if "OTC" in str(manifest.symbol).upper():
            return False
        if manifest.total_candles_retained <= 0 or manifest.to_ts <= manifest.from_ts:
            return False
        if self._contains_synthetic_evidence_marker(
            manifest.wallet_classification, INELIGIBLE_WALLET_MARKERS
        ):
            return False

        try:
            raw = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False
        if raw.get("is_synthetic") is True or raw.get("is_otc") is True:
            return False

        provenance = raw.get("provenance_breakdown", manifest.provenance_breakdown)
        if not isinstance(provenance, dict) or not provenance:
            return False
        for label, count in provenance.items():
            if self._contains_synthetic_evidence_marker(label):
                return False
            if str(label) not in AUTHENTIC_SNAPSHOT_PROVENANCE:
                return False
            # prepare_dataset records both supported provenance classes, with a
            # zero count for the class that contributed no candles. Zero is not
            # synthetic evidence.
            if isinstance(count, int) and count < 0:
                return False

        sources = raw.get("source_files", manifest.source_files)
        if not isinstance(sources, list) or not sources:
            return False
        for source in sources:
            if not isinstance(source, dict):
                return False
            if source.get("is_synthetic") is True or source.get("is_otc") is True:
                return False
            source_provenance = source.get("provenance")
            if source_provenance is not None:
                if self._contains_synthetic_evidence_marker(source_provenance):
                    return False
                if str(source_provenance) not in AUTHENTIC_SNAPSHOT_PROVENANCE:
                    return False
        return True

    build_snapshot = prepare_dataset
