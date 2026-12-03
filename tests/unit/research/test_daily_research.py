"""Offline tests for daily research planning and recovery."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.desktop.overview_panel import OverviewPanel
from iqoption_research.market_data.collection_engine import (
    CollectionStatus,
    HistoricalCollectionCoordinator,
)
from iqoption_research.market_data.instruments import InstrumentRegistry
from iqoption_research.research import daily_research


def test_missing_intervals_handles_complete_partial_and_disjoint_coverage() -> None:
    assert daily_research._missing_intervals(0, 20, 5, {0, 5, 10, 15}) == []

    intervals = daily_research._missing_intervals(0, 30, 5, {5, 20})

    assert [(item["from_ts"], item["to_ts"]) for item in intervals] == [
        (0, 5),
        (10, 20),
        (25, 30),
    ]
    assert [item["expected_candles_count"] for item in intervals] == [1, 2, 1]


def test_daily_plan_uses_verified_coverage_by_symbol_and_timeframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = int(datetime(2026, 12, 2, 15, 20, tzinfo=UTC).timestamp())
    cutoff = start + 15 * 60
    expected_end = int(datetime(2026, 12, 3, tzinfo=UTC).timestamp())

    def fake_reference(_root: Path, model_id: str, objective: str) -> dict[str, Any]:
        return {
            "frozen_model_id": model_id,
            "objective": objective,
            "verified": True,
            "effective_prospective_cutoff_ts": cutoff,
            "latest_successful_decision_ts": None,
        }

    def snapshot(symbol: str, timeframe: int, timestamps: list[int]) -> Any:
        active_id = int(InstrumentRegistry.get(symbol).active_id)
        candles = [
            SimpleNamespace(
                active_id=active_id,
                from_ts=ts,
                to_ts=ts + timeframe,
                is_complete=True,
            )
            for ts in timestamps
        ]
        return SimpleNamespace(
            manifest=SimpleNamespace(
                symbol=symbol,
                candle_size_seconds=timeframe,
                from_ts=min(timestamps),
                to_ts=max(timestamps) + timeframe,
            ),
            load_candles=lambda: candles,
        )

    snapshots = [
        snapshot("EURUSD", 5, [start, start + 10]),
        snapshot("EURUSD_OP", 5, [start + 5]),
        snapshot("EURUSD", 60, [start]),
        snapshot("EURUSD_OP", 60, [start + 60]),
    ]

    class FakeCoordinator:
        def __init__(self, _root: Path) -> None:
            pass

        @staticmethod
        def expected_open_bar_count(
            _symbol: str, intervals: list[dict[str, Any]], _timeframe: int
        ) -> int:
            return sum(int(interval["expected_candles_count"]) for interval in intervals)

        @staticmethod
        def list_jobs() -> list[Any]:
            return [
                SimpleNamespace(
                    job_id="job-pending",
                    symbol="EURUSD",
                    timeframe_seconds=5,
                    status=CollectionStatus.PENDING,
                    requested_from_utc="start",
                    requested_to_utc="end",
                    failure_reason=None,
                )
            ]

    monkeypatch.setattr(daily_research, "_reference_status", fake_reference)
    monkeypatch.setattr(daily_research, "_safe_snapshots", lambda *_args, **_kwargs: snapshots)
    monkeypatch.setattr(daily_research, "HistoricalCollectionCoordinator", FakeCoordinator)
    monkeypatch.setattr(daily_research, "load_reservations", lambda *_args, **_kwargs: None)

    plan = daily_research.build_daily_research_plan(
        tmp_path, now=datetime(2026, 12, 3, 0, 0, tzinfo=UTC)
    )

    assert plan["requested_start_utc"] == datetime.fromtimestamp(start, UTC).isoformat()
    assert plan["requested_end_utc"] == datetime.fromtimestamp(expected_end, UTC).isoformat()
    assert plan["requested_interval_is_complete"] is True
    by_key = {
        (item["symbol"], item["timeframe_seconds"]): item
        for item in plan["coverage"]
    }
    assert by_key["EURUSD", 5]["verified_candles_in_campaign"] == 2
    assert by_key["EURUSD_OP", 5]["verified_candles_in_campaign"] == 1
    assert by_key["EURUSD", 60]["verified_candles_in_campaign"] == 1
    assert by_key["EURUSD_OP", 60]["verified_candles_in_campaign"] == 1
    assert plan["pending_jobs"][0]["job_id"] == "job-pending"


def test_collection_service_rejects_future_end_boundary(tmp_path: Path) -> None:
    coordinator = HistoricalCollectionCoordinator(tmp_path)

    with pytest.raises(ValueError, match="latest completed"):
        coordinator.plan_collection(
            symbol="EURUSD",
            start_utc="2030-01-01T00:00:00+00:00",
            end_utc="2030-01-01T00:01:00+00:00",
            timeframe_seconds=60,
        )


def test_missing_dashboard_evidence_is_displayed_as_na(tmp_path: Path) -> None:
    campaign = daily_research.read_research_campaign(tmp_path)
    display = OverviewPanel._format_research_campaign(campaign, {})

    assert display.count("Metrics: N/A") == 2
    assert "None" not in display
    assert "improvement=" not in display
