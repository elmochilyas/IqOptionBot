"""Multi-asset historical backfill orchestration (Milestone 4, Workstream B).

Reuses HistoricalCollectionCoordinator sequentially over a single authorized
read-only broker session without re-prompting for credentials per asset.
Unverified or unregistered instruments fail closed per asset without blocking
verified assets or fabricating active IDs.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from iqoption_research.connectors.iqoption.exceptions import UnsupportedInstrumentError
from iqoption_research.market_data.collection_engine import (
    CollectionProgress,
    HistoricalCollectionCoordinator,
)
from iqoption_research.market_data.instruments import InstrumentRegistry

DEFAULT_BATCH_REPORTS_DIR: Final[Path] = Path("data/collection_reports")
OPTIONS_PRODUCT_RESEARCH_SYMBOLS: Final[tuple[str, ...]] = (
    "EURUSD_OP",
    "EURGBP_OP",
    "USDJPY_OP",
    "GBPUSD_OP",
)
PILOT_START_UTC: Final[str] = "2026-10-15T12:01:00+00:00"
PILOT_END_UTC: Final[str] = "2026-10-15T14:01:00+00:00"
FULL_CAMPAIGN_START_UTC: Final[str] = "2026-10-15T12:01:00+00:00"
FULL_CAMPAIGN_END_UTC: Final[str] = "2026-11-30T16:48:00+00:00"
IDENTITY_ENVELOPE_LIMITATION: Final[str] = (
    "Broker candle response envelopes omit active_id; instrument identity relies on "
    "correlated request_id and registered active_id provenance."
)


@dataclass(frozen=True, slots=True)
class AssetBackfillReport:
    """Outcome for a single asset within a multi-asset backfill run."""

    symbol: str
    status: str  # "COMPLETED_VERIFIED" | "BLOCKED_UNVERIFIED" | "FAILED" | "CANCELLED"
    job_id: str | None = None
    product_classification: str = "SPOT"
    retained_candles: int = 0
    gap_count: int | None = None
    verified: bool = False
    snapshot_id: str | None = None
    identity_limitation: str = IDENTITY_ENVELOPE_LIMITATION
    failed_stage: str | None = None
    exception_type: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MultiAssetBackfillResult:
    """Aggregated outcome across all requested assets."""

    start_utc: str
    end_utc: str
    timeframe_seconds: int
    asset_reports: tuple[AssetBackfillReport, ...] = field(default_factory=tuple)
    report_path: str | None = None

    @property
    def completed_count(self) -> int:
        return sum(
            1 for r in self.asset_reports if r.status in {"COMPLETED_VERIFIED", "ALREADY_COVERED"}
        )

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.asset_reports if r.status == "FAILED")

    @property
    def blocked_count(self) -> int:
        return sum(1 for r in self.asset_reports if r.status == "BLOCKED_UNVERIFIED")

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "timeframe_seconds": self.timeframe_seconds,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "blocked_count": self.blocked_count,
            "report_path": self.report_path,
            "asset_reports": [r.to_dict() for r in self.asset_reports],
        }


class MultiAssetBackfillCoordinator:
    """Coordinates sequential multi-asset backfill over one shared client session."""

    def __init__(self, coordinator: HistoricalCollectionCoordinator) -> None:
        self.coordinator = coordinator

    @staticmethod
    def validate_requested_symbols(
        symbols: list[str] | tuple[str, ...],
    ) -> tuple[list[str], list[AssetBackfillReport]]:
        """Partition requested symbols into verified canonical symbols vs blocked."""
        verified: list[str] = []
        blocked: list[AssetBackfillReport] = []
        seen: set[str] = set()
        for raw in symbols:
            cleaned = str(raw).strip().upper()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            try:
                inst = InstrumentRegistry.get(cleaned)
            except UnsupportedInstrumentError as exc:
                blocked.append(
                    AssetBackfillReport(
                        symbol=cleaned,
                        status="BLOCKED_UNVERIFIED",
                        error=(
                            f"Unverified/unregistered instrument {cleaned!r}: {exc}. "
                            "Verify active_id via read-only broker discovery before collection."
                        ),
                    )
                )
                continue
            if inst.is_otc:
                blocked.append(
                    AssetBackfillReport(
                        symbol=inst.symbol,
                        status="BLOCKED_UNVERIFIED",
                        error=f"OTC instrument {inst.symbol!r} is excluded from regular-market backfill.",
                    )
                )
                continue
            if inst.symbol not in verified:
                verified.append(inst.symbol)
        return verified, blocked

    async def run_backfill(
        self,
        *,
        symbols: list[str] | tuple[str, ...],
        start_utc: str,
        end_utc: str,
        client: Any,
        timeframe_seconds: int = 60,
        account_id: str | None = None,
        account_label: str | None = None,
        is_synthetic: bool = False,
        operator_authorized: bool = False,
        register_snapshots: bool = True,
        cancel_token: Callable[[], bool] | None = None,
        progress_cb: Callable[[str, CollectionProgress], None] | None = None,
    ) -> MultiAssetBackfillResult:
        """Plan, collect, verify, and optionally snapshot each verified asset sequentially."""
        verified_symbols, reports = self.validate_requested_symbols(symbols)

        for sym in verified_symbols:
            if cancel_token is not None and cancel_token():
                reports.append(
                    AssetBackfillReport(
                        symbol=sym,
                        status="CANCELLED",
                        error="Cancelled by operator before asset start.",
                    )
                )
                continue

            job_id: str | None = None
            stage = "PLANNING"
            retained = 0
            gap_count: int | None = None
            is_verified = False
            inst = InstrumentRegistry.get(sym)
            try:
                job_id, missing, _ = self.coordinator.plan_collection(
                    symbol=sym,
                    start_utc=start_utc,
                    end_utc=end_utc,
                    timeframe_seconds=timeframe_seconds,
                    account_id=account_id,
                    account_label=account_label,
                    is_synthetic=is_synthetic,
                )

                if not missing:
                    from iqoption_research.market_data.sessions import parse_explicit_utc_datetime
                    from iqoption_research.research.dataset_manager import ResearchDatasetManager

                    req_s = int(parse_explicit_utc_datetime(start_utc).timestamp())
                    req_e = int(parse_explicit_utc_datetime(end_utc).timestamp())
                    dm = ResearchDatasetManager(self.coordinator.repo_root)
                    covering = [
                        s.manifest.snapshot_id
                        for s in dm.list_snapshots(exclude_confirmatory=True)
                        if s.manifest.symbol == sym
                        and s.manifest.candle_size_seconds == timeframe_seconds
                        and s.manifest.to_ts > req_s
                        and s.manifest.from_ts < req_e
                        and dm.snapshot_is_genuine(s)
                    ]
                    reports.append(
                        AssetBackfillReport(
                            symbol=sym,
                            status="ALREADY_COVERED",
                            job_id=job_id,
                            product_classification=inst.product_classification,
                            retained_candles=0,
                            gap_count=0,
                            verified=True,
                            snapshot_id=covering[-1] if covering else None,
                            identity_limitation=(
                                "Requested range already 100% covered by verified snapshots: "
                                + (", ".join(covering) if covering else "verified local coverage")
                            ),
                        )
                    )
                    continue

                stage = "COLLECTION"

                def _asset_progress(prog: CollectionProgress, _sym: str = sym) -> None:
                    if progress_cb is not None:
                        progress_cb(_sym, prog)

                final_prog = await self.coordinator.execute_collection(
                    job_id=job_id,
                    client=client,
                    cancel_token=cancel_token,
                    progress_cb=_asset_progress,
                    is_synthetic=is_synthetic,
                    operator_authorized=operator_authorized,
                    account_id=account_id,
                    account_label=account_label,
                )
                retained = int(getattr(final_prog, "candles_collected", 0) or 0)

                stage = "INTEGRITY_VERIFICATION"
                integrity = self.coordinator.verify_job_integrity(job_id)
                is_verified = bool(integrity.get("verified", False))
                gap_count = int(integrity.get("unexplained_gaps") or 0) if is_verified else None
                retained = int(
                    integrity.get("unique_verified_candles")
                    or integrity.get("unique_candles")
                    or retained
                )
                coll_failure = getattr(final_prog, "failure_reason", None)

                snapshot_id: str | None = None
                if register_snapshots and is_verified and not is_synthetic:
                    stage = "SNAPSHOT_REGISTRATION"
                    snap = self.coordinator.create_snapshot_for_job(job_id, integrity=integrity)
                    snapshot_id = snap.manifest.snapshot_id

                status = "COMPLETED_VERIFIED" if is_verified else "FAILED"
                err_detail = "; ".join(integrity.get("errors", []))
                if coll_failure and coll_failure not in err_detail:
                    err_detail = (
                        f"{coll_failure}; {err_detail}" if err_detail else str(coll_failure)
                    )
                reports.append(
                    AssetBackfillReport(
                        symbol=sym,
                        status=status,
                        job_id=job_id,
                        product_classification=inst.product_classification,
                        retained_candles=retained,
                        gap_count=gap_count,
                        verified=is_verified,
                        snapshot_id=snapshot_id,
                        identity_limitation=IDENTITY_ENVELOPE_LIMITATION,
                        failed_stage=None if is_verified else "INTEGRITY_VERIFICATION",
                        error=None if is_verified else err_detail,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                reports.append(
                    AssetBackfillReport(
                        symbol=sym,
                        status="FAILED",
                        job_id=job_id,
                        product_classification=inst.product_classification,
                        retained_candles=retained,
                        gap_count=gap_count if is_verified else None,
                        verified=is_verified,
                        identity_limitation=IDENTITY_ENVELOPE_LIMITATION,
                        failed_stage=stage,
                        exception_type=type(exc).__name__,
                        error=str(exc),
                    )
                )

        report_dir = self.coordinator.repo_root / DEFAULT_BATCH_REPORTS_DIR
        report_dir.mkdir(parents=True, exist_ok=True)
        report_file = (
            report_dir / f"multi_asset_batch_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.json"
        )
        result = MultiAssetBackfillResult(
            start_utc=start_utc,
            end_utc=end_utc,
            timeframe_seconds=timeframe_seconds,
            asset_reports=tuple(reports),
            report_path=str(report_file),
        )
        report_file.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        return result
