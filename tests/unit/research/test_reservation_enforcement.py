"""Deterministic tests for backend R3 confirmatory reservation enforcement."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.ml.experiment_matrix import ExperimentRunnerV3
from iqoption_research.ml.experiment_runner import ExperimentRunner
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import DiscoveredSource, ResearchDatasetManager
from iqoption_research.research.reservations import (
    R2_END,
    R2_START,
    R3_START,
    ReservationError,
    ensure_reservation_file,
    load_reservations,
)


def _r3_candles(count: int = 10) -> list[Candle]:
    start_ts = int(datetime.fromisoformat(R3_START).timestamp())
    return [
        Candle(
            symbol="EURUSD",
            active_id=1,
            size=CandleSize(60),
            from_ts=start_ts + i * 60,
            to_ts=start_ts + (i + 1) * 60,
            at_ts=start_ts + (i + 1) * 60,
            open=1.1000,
            high=1.1005,
            low=1.0995,
            close=1.1002,
            bid=1.1001,
            ask=1.1003,
            volume=10.0,
        )
        for i in range(count)
    ]


def _make_r3_source(
    tmp_path: Path,
    mgr: ResearchDatasetManager,
    name: str,
    candles: list[Candle],
    monkeypatch: pytest.MonkeyPatch,
) -> DiscoveredSource:
    base_dir = tmp_path / "data" / "datasets"
    cat = DatasetCatalog(base_dir / "catalog.db")
    res = write_candles_parquet(candles, base_dir, source="iqoption", catalog=cat)
    parquet_path = next(base_dir.rglob("*.parquet"))
    sha = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    monkeypatch.setattr(mgr, "_collection_eligibility", lambda **_kw: {})
    return DiscoveredSource(
        source_id=res.catalog_entry.dataset_id,
        source_type="CATALOG_PARQUET",
        path=parquet_path,
        candle_count=len(candles),
        from_ts=candles[0].from_ts,
        to_ts=candles[-1].to_ts,
        from_utc=datetime.fromtimestamp(candles[0].from_ts, UTC).isoformat(),
        to_utc=datetime.fromtimestamp(candles[-1].to_ts, UTC).isoformat(),
        is_eligible=True,
        exclusion_reason=None,
        provenance_class="LEGACY_AUTHENTIC_COLLECTION",
        wallet_classification="PRACTICE",
        sha256_checksum=sha,
    )


def test_prepare_dataset_rejects_r3_for_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ensure_reservation_file(tmp_path)
    mgr = ResearchDatasetManager(tmp_path)
    src = _make_r3_source(tmp_path, mgr, "r3_dev_attempt", _r3_candles(5), monkeypatch)
    with pytest.raises(ReservationError, match="R3"):
        mgr.prepare_dataset([src], snapshot_id="rds_should_fail")


def test_prepare_eligible_partition_rejects_r3_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ensure_reservation_file(tmp_path)
    mgr = ResearchDatasetManager(tmp_path)
    src = _make_r3_source(tmp_path, mgr, "r3_dummy", _r3_candles(12), monkeypatch)
    snap = mgr.prepare_dataset([src], snapshot_id="rds_r3_isolated", purpose="CONFIRMATORY")
    with pytest.raises(ReservationError, match="R3"):
        mgr.prepare_eligible_partition(snap.manifest.snapshot_id)


def test_experiment_runner_rejects_r3_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ensure_reservation_file(tmp_path)
    mgr = ResearchDatasetManager(tmp_path)
    src = _make_r3_source(tmp_path, mgr, "r3_runner", _r3_candles(12), monkeypatch)
    snap = mgr.prepare_dataset([src], snapshot_id="rds_r3_runner", purpose="CONFIRMATORY")
    runner = ExperimentRunner(tmp_path)
    with pytest.raises(ReservationError, match="R3"):
        runner.run_suite(snapshot_id=snap.manifest.snapshot_id)


def test_experiment_matrix_runner_rejects_r3_candles(tmp_path: Path) -> None:
    runner = ExperimentRunnerV3(tmp_path)
    with pytest.raises(ReservationError, match="R3"):
        runner.run_suite(_r3_candles(10), enforce_development_partition=True)


def test_corrupt_reservation_file_fails_closed(tmp_path: Path) -> None:
    target = ensure_reservation_file(tmp_path)
    target.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid reservation file"):
        load_reservations(tmp_path)


def test_r2_is_allowed_for_development_and_nov30_gap_is_recorded(tmp_path: Path) -> None:
    manifest = load_reservations(tmp_path)
    r2_from = int(datetime.fromisoformat(R2_START).timestamp())
    r2_to = int(datetime.fromisoformat(R2_END).timestamp())
    res = manifest.assert_development_allowed(
        r2_from, r2_to, purpose="DEVELOPMENT", snapshot_id="r2"
    )
    assert res["allowed"] is True
    assert manifest.uncovered_intervals
    assert manifest.uncovered_intervals[0]["m1_bar_count"] == 432
