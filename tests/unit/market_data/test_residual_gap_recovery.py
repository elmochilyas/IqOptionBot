"""Offline regressions for residual-gap recovery and strict dataset admission."""

import hashlib
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from iqoption_research.market_data.collection_engine import (
    CollectionCheckpoint,
    HistoricalCollectionCoordinator,
)
from iqoption_research.research.dataset_manager import ResearchDatasetManager
from tests.unit.market_data.test_coordinator import _make_auth_candles


@pytest.mark.parametrize("inclusive", [True, False])
@pytest.mark.parametrize("available", [True, False])
@pytest.mark.asyncio
async def test_two_sunday_gaps_at_finished_cursor(tmp_path, inclusive, available):
    coord = HistoricalCollectionCoordinator(tmp_path)
    first, second = 1795384800, 1795989600
    job, _, _ = coord.plan_collection(
        symbol="EURUSD",
        start_utc=datetime.fromtimestamp(first, UTC).isoformat(),
        end_utc=datetime.fromtimestamp(second + 120, UTC).isoformat(),
        timeframe_seconds=60,
    )
    bars = coord._open_bars_in("EURUSD", first, second + 120, 60)
    # One receipt per contiguous segment, excluding both first reopening candles.
    segments = []
    for ts in bars:
        if ts in (first, second):
            continue
        if not segments or ts != segments[-1][-1].from_ts + 60:
            segments.append([])
        segments[-1].extend(_make_auth_candles(1, ts))
    for segment in segments:
        coord.record_collected_batch(job, segment)
    checkpoint_path = coord.checkpoints_dir / f"{job}.json"
    ckpt = CollectionCheckpoint.load(checkpoint_path)
    ckpt.status = "PARTIALLY_COLLECTED"
    ckpt.current_interval_index = len(ckpt.missing_intervals)
    ckpt.current_interval_cursor = None
    ckpt.latest_collected_ts = 0
    ckpt.last_receipt_sha256 = None
    ckpt.save(checkpoint_path)
    before = {p: p.read_bytes() for p in coord.receipts_dir.glob("*.json")}
    calls = []

    class Broker:
        _settings = SimpleNamespace(max_candles=500)

        def assert_read_only(self):
            pass

        async def get_candles(self, symbol, *, size, count, endtime):
            calls.append((count, endtime))
            candidates = _make_auth_candles(3, endtime - 120)
            if not available:
                candidates = [c for c in candidates if c.from_ts not in (first, second)]
            candidates = [
                c for c in candidates if c.from_ts <= endtime and (inclusive or c.from_ts < endtime)
            ]
            return SimpleNamespace(candle_list=candidates[-count:])

    result = await coord.resume_collection(job, Broker(), operator_authorized=True)
    report = coord.verify_job_integrity(job)
    assert calls == [(2, first + 60), (2, second + 60)]
    assert report["verified"] is available
    assert report["errors"] == []
    assert report["uncovered_open_bars"] == (0 if available else 2)
    assert report["latest_verified_utc"] == datetime.fromtimestamp(second + 60, UTC).isoformat()
    assert result.last_receipt_sha256 is not None
    assert before == {p: p.read_bytes() for p in before}
    for p in coord.receipts_dir.glob("*.json"):
        assert len(hashlib.sha256(p.read_bytes()).hexdigest()) == 64
    eligibility = ResearchDatasetManager(tmp_path)._collection_eligibility()
    assert all(reason is None for reason in eligibility.values()) is available
    calls.clear()
    await coord.resume_collection(job, Broker(), operator_authorized=True)
    assert calls == ([] if available else [(2, first + 60), (2, second + 60)])
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("ts", [1795384800, 1795989600])
def test_sunday_reopening_is_half_open(ts):
    assert not HistoricalCollectionCoordinator._bar_is_open("EURUSD", ts - 60)
    assert HistoricalCollectionCoordinator._bar_is_open("EURUSD", ts)


@pytest.mark.parametrize(
    "errors,expected",
    [
        ([], "INCOMPLETE_MARKET_COVERAGE"),
        (["Parquet checksum mismatch"], "CRYPTOGRAPHIC_INTEGRITY_FAILURE"),
        (["receipt missing"], "RECEIPT_VALIDATION_FAILURE"),
        (["account provenance mismatch"], "CONFLICTING_PROVENANCE"),
    ],
)
def test_failure_reason_distinguishes_integrity_and_coverage(errors, expected):
    _, reason = HistoricalCollectionCoordinator._classify_failure({
        "errors": errors,
        "uncovered_open_bars": 2,
    })
    assert reason.startswith(expected + ": ")
    assert reason.strip().split(": ", 1)[1]
