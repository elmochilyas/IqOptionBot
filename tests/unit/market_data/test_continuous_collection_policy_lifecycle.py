"""Offline lifecycle tests for Continuous Read-Only vs Legacy Phase 38 collection policy."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from iqoption_research.market_data.collection_policy import CONTINUOUS_POLICY, LEGACY_POLICY
from iqoption_research.market_data.extended import ExtendedCollection, ScheduledMarketClosure
from iqoption_research.market_data.fetch import CandleFetchResult
from iqoption_research.market_data.validation import assess_data_quality
from iqoption_research.models.clock import BrokerClockDiagnostics, BrokerClockSyncStatus
from iqoption_research.models.market import Candle, CandleSize


class _FakeClock:
    def __init__(self, start_wall: float) -> None:
        self.wall_now = start_wall
        self.mono_now = 1000.0

    def wall(self) -> float:
        return self.wall_now

    def mono(self) -> float:
        return self.mono_now

    def advance(self, seconds: float) -> None:
        self.wall_now += seconds
        self.mono_now += seconds


class _FakeReadOnlyBroker:
    def __init__(self, clock: _FakeClock) -> None:
        self._clock = clock
        self.is_authenticated = True
        self.is_failed = False
        self.read_only_asserted = False

    def assert_read_only(self) -> None:
        self.read_only_asserted = True

    @property
    def clock_diagnostics(self) -> BrokerClockDiagnostics:
        return BrokerClockDiagnostics(
            status=BrokerClockSyncStatus.SYNCHRONIZED_AND_FRESH,
            age_seconds=0.1,
            last_synced_mono_ns=int(self._clock.mono_now * 1e9),
            skew_ms=0.0,
            server_time_ns=int(self._clock.wall_now * 1e9),
            total_uncertainty_ms=10,
            is_fresh=True,
            step_detected=False,
        )

    async def get_candles(
        self, symbol: str, *, size: int, count: int, endtime: int
    ) -> CandleFetchResult:
        # Advance simulated clock by 60s on each poll so tests run instantaneously
        candles = (
            Candle(
                symbol=symbol,
                active_id=1,
                size=CandleSize(size),
                from_ts=endtime - 60,
                to_ts=endtime,
                at_ts=endtime,
                open=1.1000,
                high=1.1005,
                low=1.0995,
                close=1.1002,
                bid=1.1001,
                ask=1.1003,
                volume=10,
            ),
        )
        self._clock.advance(60.0)
        mono_ns = int(self._clock.mono_now * 1e9)
        return CandleFetchResult(
            symbol=symbol,
            size=CandleSize(size),
            candles=candles,
            errors=(),
            quality=assess_data_quality(list(candles), expected_size=size),
            fetched_at=datetime.fromtimestamp(self._clock.wall_now, UTC),
            raw_count=len(candles),
            source="iqoption",
            completion_clock_ns=mono_ns,
            recv_mono_ns=mono_ns,
            parsed_mono_ns=mono_ns,
            request_completion_mono_ns=mono_ns,
            request_id=f"req_{endtime}",
            server_time_fresh=True,
            clock_diagnostics=self.clock_diagnostics,
        )


def test_legacy_policy_preserves_120m_limit_and_rejects_until_stopped(tmp_path: Path) -> None:
    acct = uuid.uuid4().hex
    with pytest.raises(ValueError, match="15, 30, 60 or 120"):
        ExtendedCollection(tmp_path, 240, acct, policy=LEGACY_POLICY)
    with pytest.raises(ValueError, match="until-manually-stopped"):
        LEGACY_POLICY.validate(0, until_stopped=True)


@pytest.mark.asyncio
async def test_continuous_policy_runs_past_120m_and_stops_at_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Tuesday 2026-12-01 10:00:00 UTC (market open)
    start_ts = datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp()
    clock = _FakeClock(start_ts)

    async def _fast_sleep(_delay: float) -> None:
        clock.advance(60.0)

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)
    acct = uuid.uuid4().hex
    col = ExtendedCollection(
        tmp_path,
        240,
        acct,
        policy=CONTINUOUS_POLICY,
        target_eligible_candles=3,
        wall=clock.wall,
        mono=clock.mono,
    )
    assert col.deadline - clock.mono() == 240 * 60
    # Verify UNKNOWN wallet does not count received candles as research-eligible
    assert col.state["research_eligible_candles"] == 0
    col.state["wallet_classification"] = "PRACTICE"
    broker = _FakeReadOnlyBroker(clock)
    await asyncio.wait_for(col.observe(broker), timeout=2.0)
    assert broker.read_only_asserted is True
    assert col.state["termination_reason"] == "TARGET_REACHED"
    assert col.state["research_eligible_candles"] == 3
    assert len(col.seen) == 3


@pytest.mark.asyncio
async def test_continuous_policy_completes_240m_past_legacy_120m_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start_ts = datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp()
    clock = _FakeClock(start_ts)

    async def _advance_sleep(delay: float) -> None:
        clock.advance(min(30.0, max(1.0, delay)))

    monkeypatch.setattr(asyncio, "sleep", _advance_sleep)
    acct = uuid.uuid4().hex
    col = ExtendedCollection(
        tmp_path,
        240,
        acct,
        policy=CONTINUOUS_POLICY,
        wall=clock.wall,
        mono=clock.mono,
    )
    broker = _FakeReadOnlyBroker(clock)
    await col.observe(broker)
    assert col.state["termination_reason"] == "DURATION_LIMIT"
    assert clock.mono() - 1000.0 >= 240 * 60
    assert len(col.seen) > 120


@pytest.mark.asyncio
async def test_until_stopped_cancels_cleanly_on_operator_stop(tmp_path: Path) -> None:
    start_ts = datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp()
    clock = _FakeClock(start_ts)
    acct = uuid.uuid4().hex
    cancel_file = tmp_path / "STOP"
    col = ExtendedCollection(
        tmp_path,
        None,
        acct,
        policy=CONTINUOUS_POLICY,
        until_stopped=True,
        wall=clock.wall,
        mono=clock.mono,
    )
    assert col.deadline == float("inf")
    cancel_file.write_text("STOP", encoding="utf-8")
    broker = _FakeReadOnlyBroker(clock)
    await col.observe(broker, cancel_file=cancel_file)
    assert col.state["termination_reason"] == "OPERATOR_CANCELLED"


@pytest.mark.asyncio
async def test_continuous_collection_stops_on_scheduled_market_closure(tmp_path: Path) -> None:
    # Saturday 2026-12-05 12:00:00 UTC (regular EURUSD market closed)
    sat_ts = datetime(2026, 12, 5, 12, 0, tzinfo=UTC).timestamp()
    clock = _FakeClock(sat_ts)
    acct = uuid.uuid4().hex
    col = ExtendedCollection(
        tmp_path,
        480,
        acct,
        policy=CONTINUOUS_POLICY,
        wall=clock.wall,
        mono=clock.mono,
    )
    broker = _FakeReadOnlyBroker(clock)
    with pytest.raises(ScheduledMarketClosure):
        await col.observe(broker)
    assert col.state["termination_reason"] == "SCHEDULED_MARKET_CLOSURE"
