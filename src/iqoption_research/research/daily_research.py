"""Operator-confirmed daily collection and frozen dispersion evaluation."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from iqoption_research.market_data.collection_engine import (
    CollectionStatus,
    HistoricalCollectionCoordinator,
)
from iqoption_research.market_data.cross_resolution import verify_5s_to_m1_consistency
from iqoption_research.market_data.instruments import InstrumentRegistry
from iqoption_research.ml.forward_evaluation import (
    DEFAULT_FORWARD_MODELS_DIR,
    _sha256_file,
    export_forward_evidence,
)
from iqoption_research.ml.frozen_dispersion_evaluation import (
    evaluate_dispersion_forward_incremental,
    resolve_effective_prospective_cutoff,
)
from iqoption_research.ml.prediction_evidence import load_trial_predictions_parquet
from iqoption_research.ml.predictive_research_matrix import MAX_FEATURE_LOOKBACK_SECONDS
from iqoption_research.research.dataset_manager import (
    ResearchDatasetManager,
    ResearchDatasetSnapshot,
)
from iqoption_research.research.high_res_dataset import (
    list_s5_research_datasets,
    prepare_s5_research_dataset,
)
from iqoption_research.research.reservations import (
    R2_END,
    R3_START,
    ReservationError,
    load_reservations,
)

CAMPAIGN_START_UTC = datetime(2026, 12, 2, 15, 20, tzinfo=UTC)
DAILY_RUNS_DIR = Path("data/daily_research/runs")
FROZEN_REFERENCES: tuple[tuple[str, str], ...] = (
    ("fwd_disp_volatility_20261202_153218_7c1408e7", "VOLATILITY"),
    ("fwd_disp_magnitude_abs_20261202_153417_a09d3413", "MAGNITUDE_ABS"),
)
_ACTIVE_RUN_LOCK = threading.Lock()
_DAY_SECONDS = 24 * 60 * 60


def _ts(value: datetime) -> int:
    return int(value.astimezone(UTC).timestamp())


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _missing_intervals(
    start_ts: int,
    end_ts: int,
    timeframe_seconds: int,
    covered: set[int],
) -> list[dict[str, Any]]:
    if timeframe_seconds <= 0 or start_ts >= end_ts:
        return []
    start_ts = ((start_ts + timeframe_seconds - 1) // timeframe_seconds) * timeframe_seconds
    end_ts = (end_ts // timeframe_seconds) * timeframe_seconds
    intervals: list[dict[str, Any]] = []
    gap_start: int | None = None
    cursor = start_ts
    while cursor < end_ts:
        if cursor not in covered and gap_start is None:
            gap_start = cursor
        elif cursor in covered and gap_start is not None:
            intervals.append({
                "from_ts": gap_start,
                "to_ts": cursor,
                "from_utc": _iso(gap_start),
                "to_utc": _iso(cursor),
                "expected_candles_count": (cursor - gap_start) // timeframe_seconds,
            })
            gap_start = None
        cursor += timeframe_seconds
    if gap_start is not None:
        intervals.append({
            "from_ts": gap_start,
            "to_ts": end_ts,
            "from_utc": _iso(gap_start),
            "to_utc": _iso(end_ts),
            "expected_candles_count": (end_ts - gap_start) // timeframe_seconds,
        })
    return intervals


def _safe_snapshots(
    root: Path,
    *,
    start_ts: int,
    end_ts: int,
) -> list[ResearchDatasetSnapshot]:
    manager = ResearchDatasetManager(root)
    candidates = manager.list_snapshots(exclude_confirmatory=True)
    safe: list[ResearchDatasetSnapshot] = []
    for snapshot in candidates:
        manifest = snapshot.manifest
        if manifest.to_ts > end_ts or manifest.to_ts <= start_ts or manifest.from_ts >= end_ts:
            continue
        if manager.snapshot_is_genuine(snapshot):
            safe.append(snapshot)
    return safe


def _reference_status(root: Path, frozen_model_id: str, objective: str) -> dict[str, Any]:
    bundle_dir = root / DEFAULT_FORWARD_MODELS_DIR / frozen_model_id
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        return {
            "frozen_model_id": frozen_model_id,
            "objective": objective,
            "verified": False,
            "error": f"Missing frozen reference manifest: {manifest_path}",
        }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("frozen_model_id") != frozen_model_id
        or manifest.get("objective") != objective
        or int(manifest.get("horizon_seconds", 0)) != 300
        or manifest.get("bundle_type") != "DISPERSION_REGRESSION"
    ):
        return {
            "frozen_model_id": frozen_model_id,
            "objective": objective,
            "verified": False,
            "error": "Pinned frozen reference identity does not match its manifest.",
        }
    artifact_path = bundle_dir / str(manifest.get("artifact_file", "artifact.joblib"))
    artifact_sha = _sha256_file(artifact_path)
    if artifact_sha != str(manifest.get("artifact_sha256", "")):
        raise ValueError(
            f"Frozen artifact SHA-256 mismatch for {frozen_model_id}: "
            f"expected {manifest.get('artifact_sha256')}, got {artifact_sha}"
        )
    cutoff_ts, amendment = resolve_effective_prospective_cutoff(bundle_dir, manifest)
    prediction_path = bundle_dir / "predictions" / "cumulative_predictions.parquet"
    prediction_manifest_path = bundle_dir / "predictions" / "cumulative_predictions.manifest.json"
    latest_decision_ts: int | None = None
    observation_count = 0
    if prediction_path.is_file() or prediction_manifest_path.is_file():
        predictions, prediction_manifest = load_trial_predictions_parquet(
            prediction_path, prediction_manifest_path
        )
        if not predictions.empty:
            if predictions["decision_ts"].duplicated().any():
                raise ValueError(f"Duplicate frozen-evaluation timestamps in {prediction_path}")
            timestamps = predictions["decision_ts"].astype("int64")
            if bool((timestamps <= cutoff_ts).any()):
                raise ValueError(
                    f"Frozen evaluation contains a pre-cutoff timestamp for {frozen_model_id}"
                )
            latest_decision_ts = int(timestamps.max())
            observation_count = len(predictions)
        if prediction_manifest.get("objective") not in (None, objective):
            raise ValueError(f"Prediction objective mismatch for {frozen_model_id}")
        summary_path = bundle_dir / "cumulative_summary.json"
        if observation_count and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                summary.get("frozen_model_id") != frozen_model_id
                or summary.get("objective") != objective
                or int(summary.get("total_observations", -1)) != observation_count
            ):
                raise ValueError(f"Cumulative summary mismatch for {frozen_model_id}")
        elif observation_count:
            raise ValueError(f"Cumulative summary missing for {frozen_model_id}")
    return {
        "frozen_model_id": frozen_model_id,
        "objective": objective,
        "verified": True,
        "artifact_sha256": artifact_sha,
        "manifest_sha256": _sha256_file(manifest_path),
        "effective_prospective_cutoff_ts": cutoff_ts,
        "effective_prospective_cutoff_utc": _iso(cutoff_ts),
        "actual_freeze_utc": manifest.get("created_at_utc"),
        "latest_successful_decision_ts": latest_decision_ts,
        "latest_successful_decision_utc": _iso(latest_decision_ts) if latest_decision_ts else None,
        "cumulative_observations": observation_count,
        "cutoff_amended": amendment is not None,
    }


def build_daily_research_plan(root: Path, *, now: datetime | None = None) -> dict[str, Any]:
    """Build a broker-free preview from checksum-verified, non-confirmatory snapshots."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    now_ts = _ts(current)
    completed_day_end = (now_ts // _DAY_SECONDS) * _DAY_SECONDS
    r2_end_ts = _ts(datetime.fromisoformat(R2_END))
    requested_end_ts = min(completed_day_end, r2_end_ts)
    reservation_exhausted = now_ts >= r2_end_ts

    refs: list[dict[str, Any]] = []
    for model_id, objective in FROZEN_REFERENCES:
        try:
            refs.append(_reference_status(root, model_id, objective))
        except Exception as exc:  # noqa: BLE001 - preview must expose all reference verification failures
            refs.append({
                "frozen_model_id": model_id,
                "objective": objective,
                "verified": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
    errors = [ref["error"] for ref in refs if not ref.get("verified")]
    anchors = [
        int(ref["latest_successful_decision_ts"] or ref["effective_prospective_cutoff_ts"])
        for ref in refs
        if ref.get("verified")
    ]
    earliest_anchor = min(anchors, default=_ts(CAMPAIGN_START_UTC) + MAX_FEATURE_LOOKBACK_SECONDS)
    requested_start_ts = max(
        _ts(CAMPAIGN_START_UTC),
        earliest_anchor - MAX_FEATURE_LOOKBACK_SECONDS,
    )
    snapshots = _safe_snapshots(
        root,
        start_ts=requested_start_ts,
        end_ts=max(requested_start_ts, requested_end_ts),
    )
    coordinator = HistoricalCollectionCoordinator(root)
    coverage: list[dict[str, Any]] = []
    for symbol in ("EURUSD", "EURUSD_OP"):
        active_id = int(InstrumentRegistry.get(symbol).active_id)
        for timeframe_seconds in (5, 60):
            covered: set[int] = set()
            latest_boundary: int | None = None
            for snapshot in snapshots:
                manifest = snapshot.manifest
                if manifest.symbol != symbol or manifest.candle_size_seconds != timeframe_seconds:
                    continue
                for candle in snapshot.load_candles():
                    if (
                        candle.active_id == active_id
                        and candle.is_complete
                        and requested_start_ts <= candle.from_ts < requested_end_ts
                    ):
                        covered.add(candle.from_ts)
                        latest_boundary = max(latest_boundary or 0, candle.to_ts)
            gaps = _missing_intervals(
                requested_start_ts,
                requested_end_ts,
                timeframe_seconds,
                covered,
            )
            expected_open = coordinator.expected_open_bar_count(symbol, gaps, timeframe_seconds)
            coverage.append({
                "symbol": symbol,
                "timeframe_seconds": timeframe_seconds,
                "latest_verified_boundary_utc": _iso(latest_boundary) if latest_boundary else None,
                "verified_candles_in_campaign": len(covered),
                "missing_intervals": gaps,
                "expected_missing_candles": expected_open,
            })

    failed_statuses = {
        CollectionStatus.PENDING.value,
        CollectionStatus.IN_PROGRESS.value,
        CollectionStatus.FAILED.value,
        CollectionStatus.UNVERIFIED.value,
        CollectionStatus.PARTIALLY_COLLECTED.value,
        CollectionStatus.PAUSED.value,
        CollectionStatus.INTERRUPTED.value,
        CollectionStatus.CANCELLED.value,
        CollectionStatus.SOURCE_UNAVAILABLE.value,
    }
    pending_jobs = [
        {
            "job_id": job.job_id,
            "symbol": job.symbol,
            "timeframe_seconds": job.timeframe_seconds,
            "status": job.status.value,
            "requested_from_utc": job.requested_from_utc,
            "requested_to_utc": job.requested_to_utc,
            "failure_reason": job.failure_reason,
        }
        for job in coordinator.list_jobs()
        if job.status.value in failed_statuses
    ]

    try:
        load_reservations(root, create_if_missing=False)
    except (FileNotFoundError, ReservationError, ValueError) as exc:
        errors.append(f"Reservation guard unavailable: {exc}")

    return {
        "generated_at_utc": current.isoformat(),
        "requested_start_utc": _iso(requested_start_ts),
        "requested_end_utc": _iso(requested_end_ts),
        "reservation_start_utc": _iso(_ts(CAMPAIGN_START_UTC)),
        "r2_end_utc": _iso(r2_end_ts),
        "r3_protected_start_utc": R3_START,
        "requested_interval_is_complete": requested_end_ts == completed_day_end,
        "feature_warmup_seconds": MAX_FEATURE_LOOKBACK_SECONDS,
        "feature_warmup_start_utc": _iso(requested_start_ts),
        "coverage": coverage,
        "frozen_references": refs,
        "pending_jobs": pending_jobs,
        "reservation_exhausted": reservation_exhausted,
        "can_run": not errors
        and requested_end_ts > requested_start_ts
        and not reservation_exhausted,
        "errors": errors,
        "acquisition_required": any(row["missing_intervals"] for row in coverage),
        "expected_total_missing_candles": sum(row["expected_missing_candles"] for row in coverage),
        "verified_snapshot_count": len(snapshots),
    }


def _persist_run(root: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at_utc"] = datetime.now(UTC).isoformat()
    _atomic_json(root / DAILY_RUNS_DIR / f"{manifest['run_id']}.json", manifest)


def _latest_resumable_run(root: Path, plan: dict[str, Any]) -> dict[str, Any] | None:
    runs_dir = root / DAILY_RUNS_DIR
    if not runs_dir.is_dir():
        return None
    for path in sorted(runs_dir.glob("daily_*.json"), reverse=True):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            manifest.get("status") in {"FAILED", "CANCELLED", "INTERRUPTED", "RUNNING"}
            and manifest.get("requested_end_utc") == plan["requested_end_utc"]
            and manifest.get("requested_start_utc") == plan["requested_start_utc"]
        ):
            manifest["status"] = "RUNNING"
            manifest["resumed_at_utc"] = datetime.now(UTC).isoformat()
            return manifest
    return None


def _check_cancel(cancel_check: Callable[[], bool]) -> None:
    if cancel_check():
        raise InterruptedError("Daily research update cancelled by operator.")


def _report_progress(
    progress: Callable[[str, str], None] | None,
    stage: str,
    detail: str,
) -> None:
    if progress is not None:
        progress(stage, detail)


def _snapshots_for_research(root: Path) -> list[ResearchDatasetSnapshot]:
    manager = ResearchDatasetManager(root)
    return [
        snapshot
        for snapshot in manager.list_snapshots(exclude_confirmatory=True)
        if manager.snapshot_is_genuine(snapshot)
    ]


def _snapshot_candles(
    snapshots: Sequence[ResearchDatasetSnapshot],
    *,
    symbol: str,
    timeframe_seconds: int,
    start_ts: int,
    end_ts: int,
) -> list[Any]:
    by_ts: dict[int, Any] = {}
    for snapshot in snapshots:
        manifest = snapshot.manifest
        if manifest.symbol != symbol or manifest.candle_size_seconds != timeframe_seconds:
            continue
        for candle in snapshot.load_candles():
            if not (start_ts <= candle.from_ts < end_ts) or not candle.is_complete:
                continue
            previous = by_ts.get(candle.from_ts)
            signature = (
                candle.open,
                candle.high,
                candle.low,
                candle.close,
                candle.volume,
                candle.active_id,
            )
            if previous is not None and signature != (
                previous.open,
                previous.high,
                previous.low,
                previous.close,
                previous.volume,
                previous.active_id,
            ):
                raise ValueError(
                    f"Conflicting verified {symbol} {timeframe_seconds}s candles at "
                    f"{_iso(candle.from_ts)}"
                )
            by_ts[candle.from_ts] = candle
    return [by_ts[t] for t in sorted(by_ts)]


async def run_daily_research_update(
    root: Path,
    *,
    client: Any | None,
    account_id: str | None,
    cancel_check: Callable[[], bool] = lambda: False,
    progress: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Run collection, verification, preparation, and incremental frozen evaluation."""
    if not _ACTIVE_RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("A daily research operation is already active.")
    run: dict[str, Any] | None = None
    try:
        plan = build_daily_research_plan(root)
        if not plan["can_run"]:
            raise ValueError("; ".join(plan["errors"]) or "Daily research window is unavailable.")
        if plan["acquisition_required"] and client is None:
            raise ValueError("A read-only broker client is required for the missing intervals.")

        run = _latest_resumable_run(root, plan)
        if run is None:
            run = {
                "schema_version": 1,
                "run_id": f"daily_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}",
                "status": "RUNNING",
                "current_stage": "PLANNING",
                "created_at_utc": datetime.now(UTC).isoformat(),
                "requested_start_utc": plan["requested_start_utc"],
                "requested_end_utc": plan["requested_end_utc"],
                "actual_intervals": {},
                "stage_statuses": {},
                "collection_job_ids": [],
                "verified_snapshot_ids": [],
                "prepared_dataset_id": None,
                "frozen_reference_ids": [mid for mid, _ in FROZEN_REFERENCES],
                "evaluation_results": {},
                "evidence_paths": {},
                "failure": None,
                "cancellation": None,
                "plan": plan,
            }
        _persist_run(root, run)
        coordinator = HistoricalCollectionCoordinator(root)
        collection_stages = (
            ("S5_COLLECTION", 5),
            ("M1_COLLECTION", 60),
        )
        for stage, timeframe_seconds in collection_stages:
            _check_cancel(cancel_check)
            run["current_stage"] = stage
            stage_state = run["stage_statuses"].get(stage)
            if stage_state == "COMPLETED":
                continue
            run["stage_statuses"][stage] = "RUNNING"
            _persist_run(root, run)
            _report_progress(progress, stage, "Collecting the planned instruments.")

            for symbol in ("EURUSD", "EURUSD_OP"):
                _check_cancel(cancel_check)
                key = f"{symbol}_{timeframe_seconds}"
                prior = run.setdefault("actual_intervals", {}).get(key, {})
                if prior.get("status") in {"COMPLETED_VERIFIED", "ALREADY_COVERED"}:
                    continue
                start_utc = plan["requested_start_utc"]
                end_utc = plan["requested_end_utc"]
                start_ts = _ts(datetime.fromisoformat(start_utc))
                end_ts = _ts(datetime.fromisoformat(end_utc))
                missing = coordinator.inspect_coverage(symbol, start_ts, end_ts, timeframe_seconds)
                if not missing:
                    prior.update({
                        "requested_from_utc": start_utc,
                        "requested_to_utc": end_utc,
                        "actual_from_utc": start_utc,
                        "actual_to_utc": end_utc,
                        "status": "ALREADY_COVERED",
                        "verified": True,
                    })
                    run["actual_intervals"][key] = prior
                    _persist_run(root, run)
                    continue

                jobs = [
                    job
                    for job in coordinator.list_jobs()
                    if job.symbol == symbol
                    and job.timeframe_seconds == timeframe_seconds
                    and job.requested_from_utc == start_utc
                    and job.requested_to_utc == end_utc
                ]
                jobs.sort(key=lambda job: job.job_id, reverse=True)
                unavailable = next(
                    (job for job in jobs if job.status == CollectionStatus.SOURCE_UNAVAILABLE),
                    None,
                )
                if unavailable is not None:
                    prior.update({
                        "job_id": unavailable.job_id,
                        "status": "HISTORICAL_DATA_UNAVAILABLE",
                        "error": unavailable.failure_reason,
                        "requested_from_utc": start_utc,
                        "requested_to_utc": end_utc,
                    })
                    run["actual_intervals"][key] = prior
                    run["stage_statuses"][stage] = "FAILED"
                    _persist_run(root, run)
                    raise ValueError(
                        f"{symbol} {timeframe_seconds}s historical interval is unavailable: "
                        f"{unavailable.failure_reason or unavailable.job_id}"
                    )

                resumable = next(
                    (
                        job
                        for job in jobs
                        if job.status
                        in {
                            CollectionStatus.PENDING,
                            CollectionStatus.IN_PROGRESS,
                            CollectionStatus.CANCELLED,
                            CollectionStatus.INTERRUPTED,
                            CollectionStatus.PARTIALLY_COLLECTED,
                            CollectionStatus.PAUSED,
                            CollectionStatus.FAILED,
                            CollectionStatus.UNVERIFIED,
                        }
                    ),
                    None,
                )
                if resumable is not None:
                    job_id = resumable.job_id
                    if job_id not in run["collection_job_ids"]:
                        run["collection_job_ids"].append(job_id)
                    prior.update({
                        "job_id": job_id,
                        "requested_from_utc": start_utc,
                        "requested_to_utc": end_utc,
                        "status": "IN_PROGRESS",
                    })
                    run["actual_intervals"][key] = prior
                    _persist_run(root, run)
                    stale_cancel = coordinator.capture_stale_cancel_token(job_id)
                    final_progress = await coordinator.resume_collection(
                        job_id=job_id,
                        client=client,
                        operator_authorized=True,
                        account_id=account_id,
                        account_label=account_id,
                        cancel_token=cancel_check,
                        stale_cancel_token=stale_cancel,
                    )
                else:
                    job_id, _, _ = coordinator.plan_collection(
                        symbol=symbol,
                        start_utc=start_utc,
                        end_utc=end_utc,
                        timeframe_seconds=timeframe_seconds,
                        account_id=account_id,
                        account_label=account_id,
                    )
                    run["collection_job_ids"].append(job_id)
                    run["actual_intervals"][key] = {
                        "job_id": job_id,
                        "requested_from_utc": start_utc,
                        "requested_to_utc": end_utc,
                        "status": "IN_PROGRESS",
                    }
                    _persist_run(root, run)
                    final_progress = await coordinator.execute_collection(
                        job_id=job_id,
                        client=client,
                        operator_authorized=True,
                        account_id=account_id,
                        account_label=account_id,
                        cancel_token=cancel_check,
                    )
                _check_cancel(cancel_check)
                integrity = coordinator.verify_job_integrity(job_id, cancel_token=cancel_check)
                if not integrity.get("verified"):
                    error = "; ".join(integrity.get("errors", [])) or str(
                        integrity.get("coverage_explanation") or final_progress.failure_reason
                    )
                    prior.update({
                        "job_id": job_id,
                        "status": "INTEGRITY_VERIFICATION_FAILED",
                        "verified": False,
                        "error": error,
                    })
                    run["actual_intervals"][key] = prior
                    run["stage_statuses"][stage] = "FAILED"
                    _persist_run(root, run)
                    raise ValueError(f"{stage} {symbol} failed integrity verification: {error}")
                snapshot = coordinator.create_snapshot_for_job(job_id, integrity=integrity)
                timestamps = [int(value) for value in integrity.get("verified_timestamps", [])]
                prior.update({
                    "job_id": job_id,
                    "status": "COMPLETED_VERIFIED",
                    "verified": True,
                    "actual_from_utc": _iso(min(timestamps)) if timestamps else None,
                    "actual_to_utc": _iso(max(timestamps) + timeframe_seconds)
                    if timestamps
                    else None,
                    "snapshot_id": snapshot.manifest.snapshot_id,
                    "verified_candle_count": len(timestamps),
                })
                run["actual_intervals"][key] = prior
                run["verified_snapshot_ids"].append(snapshot.manifest.snapshot_id)
                _persist_run(root, run)
            run["stage_statuses"][stage] = "COMPLETED"
            _persist_run(root, run)

        _check_cancel(cancel_check)
        run["current_stage"] = "CROSS_RESOLUTION"
        run["stage_statuses"]["CROSS_RESOLUTION"] = "RUNNING"
        _persist_run(root, run)
        snapshots = _snapshots_for_research(root)
        cross_reports: dict[str, dict[str, Any]] = {}
        interval_start = _ts(datetime.fromisoformat(plan["requested_start_utc"]))
        interval_end = _ts(datetime.fromisoformat(plan["requested_end_utc"]))
        for symbol in ("EURUSD", "EURUSD_OP"):
            s5 = _snapshot_candles(
                snapshots,
                symbol=symbol,
                timeframe_seconds=5,
                start_ts=interval_start,
                end_ts=interval_end,
            )
            m1 = _snapshot_candles(
                snapshots,
                symbol=symbol,
                timeframe_seconds=60,
                start_ts=interval_start,
                end_ts=interval_end,
            )
            result = verify_5s_to_m1_consistency(s5, m1, symbol=symbol)
            result["verified"] = result["status"] == "CONSISTENT"
            cross_reports[symbol] = result
            if not result["verified"]:
                raise ValueError(
                    f"Cross-resolution mismatch for {symbol}: {result['status']} "
                    f"({result['matched_minute_buckets']} matched minutes)."
                )
        report_dir = root / "reports" / "daily_research" / str(run["run_id"])
        report_dir.mkdir(parents=True, exist_ok=True)
        for symbol, report in cross_reports.items():
            path = report_dir / f"cross_resolution_{symbol}.json"
            _atomic_json(path, report)
            run["evidence_paths"][f"cross_resolution_{symbol}"] = str(path)
        run["stage_statuses"]["CROSS_RESOLUTION"] = "COMPLETED"
        _persist_run(root, run)

        _check_cancel(cancel_check)
        run["current_stage"] = "DATASET_PREPARATION"
        run["stage_statuses"]["DATASET_PREPARATION"] = "RUNNING"
        _persist_run(root, run)
        eurusd_s5 = sorted(
            (
                s
                for s in snapshots
                if s.manifest.symbol == "EURUSD" and s.manifest.candle_size_seconds == 5
            ),
            key=lambda s: (s.manifest.from_ts, s.manifest.snapshot_id),
        )
        eurusd_m1 = sorted(
            (
                s
                for s in snapshots
                if s.manifest.symbol == "EURUSD" and s.manifest.candle_size_seconds == 60
            ),
            key=lambda s: (s.manifest.from_ts, s.manifest.snapshot_id),
        )
        op_s5 = sorted(
            (
                s
                for s in snapshots
                if s.manifest.symbol == "EURUSD_OP" and s.manifest.candle_size_seconds == 5
            ),
            key=lambda s: (s.manifest.from_ts, s.manifest.snapshot_id),
        )
        s5_ids = [s.manifest.snapshot_id for s in eurusd_s5]
        m1_ids = [s.manifest.snapshot_id for s in eurusd_m1]
        op_ids = [s.manifest.snapshot_id for s in op_s5]
        if not s5_ids or not m1_ids or not op_ids:
            raise ValueError("Missing verified EURUSD S5/M1 or EURUSD_OP S5 snapshots.")
        matching = next(
            (
                manifest
                for manifest in list_s5_research_datasets(root)
                if manifest.target_symbol == "EURUSD"
                and manifest.reservation_breakdown.get("R3", 0) == 0
                and manifest.s5_snapshot_ids == s5_ids
                and manifest.m1_snapshot_ids == m1_ids
                and manifest.aux_op_s5_snapshot_ids == op_ids
            ),
            None,
        )
        if matching is None:
            dataset = prepare_s5_research_dataset(
                root,
                target_symbol="EURUSD",
                m1_snapshot_ids=m1_ids,
                s5_snapshot_ids=s5_ids,
                aux_op_s5_snapshot_ids=op_ids,
                purpose="DEVELOPMENT",
            )
            dataset_id = dataset.manifest.dataset_id
        else:
            dataset_id = matching.dataset_id
        run["prepared_dataset_id"] = dataset_id
        run["stage_statuses"]["DATASET_PREPARATION"] = "COMPLETED"
        _persist_run(root, run)

        _check_cancel(cancel_check)
        run["current_stage"] = "FROZEN_EVALUATION"
        run["stage_statuses"]["FROZEN_EVALUATION"] = "RUNNING"
        _persist_run(root, run)
        evaluation_results = run.setdefault("evaluation_results", {})
        for frozen_model_id, objective in FROZEN_REFERENCES:
            _check_cancel(cancel_check)
            run["current_stage"] = f"EVALUATION_{objective}"
            run["stage_statuses"][f"EVALUATION_{objective}"] = "RUNNING"
            _persist_run(root, run)
            ref = _reference_status(root, frozen_model_id, objective)
            if not ref.get("verified"):
                raise ValueError(
                    f"Frozen reference verification failed for {frozen_model_id}: "
                    f"{ref.get('error', 'unknown error')}"
                )
            result = evaluate_dispersion_forward_incremental(root, frozen_model_id, dataset_id)
            export_path = export_forward_evidence(root, frozen_model_id)
            evaluation_results[frozen_model_id] = {
                "status": result["status"],
                "new_observations": result["newly_evaluated_count"],
                "cumulative_observations": result["total_observations"],
                "non_overlapping_observations": result["non_overlapping_observations"],
                "distinct_eval_dates": result["distinct_eval_days"],
                "dataset_id": dataset_id,
                "artifact_sha256": ref["artifact_sha256"],
                "evidence_path": str(export_path),
                "summary_path": str(
                    root / DEFAULT_FORWARD_MODELS_DIR / frozen_model_id / "cumulative_summary.json"
                ),
            }
            run["evidence_paths"][frozen_model_id] = str(export_path)
            run["stage_statuses"][f"EVALUATION_{objective}"] = "COMPLETED"
            _persist_run(root, run)

        no_new = all(
            int(item.get("new_observations", 0)) == 0 for item in evaluation_results.values()
        )
        run["status"] = "NO_NEW_OBSERVATIONS" if no_new else "COMPLETED"
        run["stage_statuses"]["FROZEN_EVALUATION"] = "COMPLETED"
        run["current_stage"] = "COMPLETED"
        _persist_run(root, run)
        _report_progress(
            progress,
            "COMPLETED",
            "NO_NEW_OBSERVATIONS" if no_new else "Daily research update completed.",
        )
        return run
    except InterruptedError as exc:
        if run is not None:
            run["status"] = "CANCELLED"
            current_stage = str(run.get("current_stage", "PLANNING"))
            if run.get("stage_statuses", {}).get(current_stage) == "RUNNING":
                run["stage_statuses"][current_stage] = "CANCELLED"
            run["cancellation"] = str(exc)
            _persist_run(root, run)
        raise
    except Exception as exc:
        if run is not None:
            run["status"] = "FAILED"
            failed_stage = str(run.get("current_stage", "PLANNING"))
            if run.get("stage_statuses", {}).get(failed_stage) == "RUNNING":
                run["stage_statuses"][failed_stage] = "FAILED"
            run["failure"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "stage": failed_stage,
            }
            _persist_run(root, run)
        raise
    finally:
        _ACTIVE_RUN_LOCK.release()


def read_research_campaign(root: Path) -> dict[str, Any]:
    """Read persisted frozen-evidence metrics for the Overview dashboard."""
    references: list[dict[str, Any]] = []
    for frozen_model_id, objective in FROZEN_REFERENCES:
        bundle_dir = root / DEFAULT_FORWARD_MODELS_DIR / frozen_model_id
        manifest_path = bundle_dir / "manifest.json"
        summary_path = bundle_dir / "cumulative_summary.json"
        if not manifest_path.is_file():
            references.append({
                "frozen_model_id": frozen_model_id,
                "objective": objective,
                "available": False,
            })
            continue
        try:
            integrity = _reference_status(root, frozen_model_id, objective)
            if not integrity.get("verified"):
                raise ValueError(str(integrity.get("error", "reference verification failed")))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cutoff_ts, _ = resolve_effective_prospective_cutoff(bundle_dir, manifest)
            if not summary_path.is_file():
                references.append({
                    "frozen_model_id": frozen_model_id,
                    "objective": objective,
                    "available": False,
                    "actual_freeze_utc": manifest.get("created_at_utc"),
                    "effective_prospective_cutoff_utc": _iso(cutoff_ts),
                    "error": "Cumulative summary is missing.",
                })
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                summary.get("frozen_model_id") != frozen_model_id
                or summary.get("objective") != objective
                or int(summary.get("total_observations", -1))
                != int(integrity["cumulative_observations"])
            ):
                raise ValueError(
                    f"Cumulative summary identity/count mismatch for {frozen_model_id}"
                )
            daily_metrics: dict[str, Any] | None = None
            daily_series: list[dict[str, Any]] = []
            prediction_path = bundle_dir / "predictions" / "cumulative_predictions.parquet"
            prediction_manifest_path = (
                bundle_dir / "predictions" / "cumulative_predictions.manifest.json"
            )
            if prediction_path.is_file() and prediction_manifest_path.is_file():
                predictions, _ = load_trial_predictions_parquet(
                    prediction_path, prediction_manifest_path
                )
                if not predictions.empty:
                    if bool((predictions["decision_ts"].astype("int64") <= cutoff_ts).any()):
                        raise ValueError(
                            f"Pre-cutoff prediction found in {frozen_model_id} evidence."
                        )
                    day = predictions["decision_ts"].map(
                        lambda ts: datetime.fromtimestamp(int(ts), UTC).strftime("%Y-%m-%d")
                    )
                    for eval_date, indices in day.groupby(day).groups.items():
                        daily_rows = predictions.loc[indices]
                        daily_series.append({
                            "date": str(eval_date),
                            "rmse": float(
                                ((daily_rows["y_true"] - daily_rows["pred_hgb"]) ** 2).mean()
                                ** 0.5
                            ),
                        })
                    last_date = str(day.max())
                    last = predictions.loc[day == last_date]
                    daily_metrics = {
                        "date": last_date,
                        "count": len(last),
                        "rmse": float(((last["y_true"] - last["pred_hgb"]) ** 2).mean() ** 0.5),
                        "mae": float((last["y_true"] - last["pred_hgb"]).abs().mean()),
                    }
                    target_variance = float(last["y_true"].var(ddof=0))
                    daily_metrics["r2"] = (
                        1.0
                        - float(((last["y_true"] - last["pred_hgb"]) ** 2).sum())
                        / float(((last["y_true"] - last["y_true"].mean()) ** 2).sum())
                        if len(last) > 1 and target_variance > 1e-30
                        else None
                    )
            references.append({
                "frozen_model_id": frozen_model_id,
                "objective": objective,
                "available": True,
                "actual_freeze_utc": manifest.get("created_at_utc"),
                "effective_prospective_cutoff_utc": _iso(cutoff_ts),
                "summary": summary,
                "daily_metrics": daily_metrics,
                "daily_series": daily_series,
                "evidence_path": str(bundle_dir / f"evidence_export_{frozen_model_id}.json"),
            })
        except Exception as exc:  # noqa: BLE001 - show invalid or incomplete persisted evidence as N/A
            references.append({
                "frozen_model_id": frozen_model_id,
                "objective": objective,
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
    latest_run: dict[str, Any] | None = None
    run_dir = root / DAILY_RUNS_DIR
    if run_dir.is_dir():
        for path in sorted(run_dir.glob("daily_*.json"), reverse=True):
            try:
                latest_run = json.loads(path.read_text(encoding="utf-8"))
                break
            except (OSError, ValueError):
                continue
    return {
        "verdict": "NO_DEMONSTRATED_EDGE",
        "execution_authority": "NONE",
        "execution_enabled": False,
        "references": references,
        "latest_daily_run": latest_run,
        "minimum_eval_days": 10,
        "minimum_non_overlapping_observations": 1000,
    }


def run_daily_research_update_sync(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Synchronous adapter for background worker threads."""
    return asyncio.run(run_daily_research_update(*args, **kwargs))
