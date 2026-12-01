"""Existing runtime/inference/PAPER results are unchanged by passive observation."""

from __future__ import annotations

import json

import pytest

from iqoption_research.bot.runtime import ContinuousBotRuntime, RuntimeConfig
from iqoption_research.desktop_observation.journal import (
    COMPARISONS_FILE,
    DECISIONS_FILE,
    SidecarJournal,
)
from iqoption_research.desktop_observation.service import DesktopObservationService, NullAdapter
from iqoption_research.ml.fixtures import SyntheticMarketConfig, generate_synthetic_candles


@pytest.mark.asyncio
async def test_runtime_existing_signals_reach_shadow_without_changing_paper(tmp_path, monkeypatch):
    monkeypatch.delenv("IQRESEARCH_DESKTOP_SHADOW", raising=False)
    journal = SidecarJournal(tmp_path / "desktop")
    service = DesktopObservationService(NullAdapter(), journal=journal, interval_seconds=0.01)
    monkeypatch.setattr(DesktopObservationService, "from_environment", lambda **_kwargs: service)
    candles = list(
        generate_synthetic_candles(
            SyntheticMarketConfig(symbol="EURUSD", n_bars=40, seed=99)
        ).candles
    )
    baseline = ContinuousBotRuntime(
        config=RuntimeConfig(dev_mock=True), sessions_dir=tmp_path / "baseline"
    )
    # Reuse the existing runtime test baseline model for both runs.
    bundle = baseline._prepare_model_bundle()
    baseline.model_bundle = bundle
    observed = ContinuousBotRuntime(
        config=RuntimeConfig(dev_mock=True, desktop_observation_shadow=True),
        model_bundle=bundle,
        sessions_dir=tmp_path / "observed",
    )
    assert not service.is_running
    await baseline.run(candles_iterable=candles)
    await observed.run(candles_iterable=candles)
    assert not service.is_running
    original = baseline.controller.engine.history
    wrapped = observed.controller.engine.history
    assert len(original) == len(wrapped) > 0
    assert [step.signal for step in original] == [step.signal for step in wrapped]
    assert [step.portfolio_balance for step in original] == [
        step.portfolio_balance for step in wrapped
    ]
    decisions = [
        json.loads(line)["record"]
        for line in (journal.directory / DECISIONS_FILE).read_text().splitlines()
    ]
    comparisons = [
        json.loads(line)["record"]
        for line in (journal.directory / COMPARISONS_FILE).read_text().splitlines()
    ]
    assert len(decisions) == len(wrapped) == len(comparisons)
    assert all(item["status"] == "REJECTED" for item in comparisons)
    assert any(step.signal is not None for step in wrapped)
    assert all(item["source"] == "paper_engine_process_candle" for item in decisions)
