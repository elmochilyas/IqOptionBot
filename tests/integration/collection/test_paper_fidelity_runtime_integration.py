"""Offline integration coverage for corrected PAPER runtime fidelity.

The fixtures are deterministic, local, and explicitly simulated. They exercise
real runtime/controller/engine/journal code but never open a broker socket,
submit a broker order, or claim Demo equivalence.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from iqoption_research.bot.controller import BotConfig, BotController, BotMode
from iqoption_research.bot.runtime import ContinuousBotRuntime, RuntimeConfig
from iqoption_research.desktop_observation.paper import wrap_paper_engine
from iqoption_research.execution.risk import RiskConfig
from iqoption_research.inference.frozen_policy import (
    PHASE30_CONTRACT_HASH,
    PHASE30_SOURCE,
)
from iqoption_research.inference.pipeline import ModelInferencePipeline
from iqoption_research.ml.calibration.calibrator import ProbabilityCalibrator
from iqoption_research.ml.tracking.artifacts import ModelBundle
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.streaming.buffer import BufferStatus
from iqoption_research.streaming.events import (
    StreamValidationResult,
    StreamValidationVerdict,
)

CALIBRATED_BUNDLE_DIGEST = "077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450"


class _StaticModel:
    name = "OfflineCalibratedFixtureModel"
    version = "fixture-2.0"
    feature_names = ("return_1",)
    is_fitted = True

    def predict_proba(self, features: Any) -> np.ndarray:
        rows = np.asarray(features).shape[0]
        return np.tile(np.array([0.25, 0.75]), (rows, 1))


class _ShadowRecorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def record(self, *, step: Any, candle: Candle, decision_ts: float) -> None:
        self.calls.append({
            "order_id": step.new_order.order_id if step.new_order else None,
            "candle_to_ts": candle.to_ts,
            "decision_ts": decision_ts,
        })


def _candle(index: int, *, provenance: str = "streaming") -> Candle:
    start = 1_796_040_000 + index * 60
    open_price = 1.0900 + (index % 4) * 0.0001
    close = open_price + (0.00015 if index % 2 == 0 else -0.00010)
    return Candle(
        active_id=1,
        symbol="EURUSD",
        size=CandleSize.MIN_1,
        from_ts=start,
        to_ts=start + 60,
        at_ts=start * 1_000_000_000,
        open=open_price,
        high=max(open_price, close) + 0.00005,
        low=min(open_price, close) - 0.00005,
        close=close,
        volume=100 + index,
        bid=close - 0.00001,
        ask=close + 0.00001,
        is_complete=True,
        provenance=provenance,
        identity_provenance="explicit_broker_metadata",
        raw=({"verified_historical_backfill": True} if provenance == "historical" else {}),
    )


def _bundle(tmp_path: Path) -> ModelBundle:
    calibrator = ProbabilityCalibrator(method="sigmoid")
    calibrator.fit(np.array([0.2, 0.8]), np.array([0, 1]))
    return ModelBundle(
        model=_StaticModel(),  # type: ignore[arg-type]
        scaler=None,
        calibrator=calibrator,
        metadata={
            "created_at_utc": datetime.now(UTC).isoformat(),
            "model_provenance": "demo_synthetic",
            "metadata": {
                "contract_hash": PHASE30_CONTRACT_HASH,
                "target_contract": {"confidence_threshold": 0.60},
            },
        },
        manifest_sha256=CALIBRATED_BUNDLE_DIGEST,
        bundle_path=str(tmp_path / "verified_fixture_bundle"),
    )


def _make_runtime(
    tmp_path: Path,
    *,
    client: Any = None,
    session_id: str = "session_offline_fidelity_fixture",
) -> tuple[ContinuousBotRuntime, BotController, _ShadowRecorder]:
    bundle = _bundle(tmp_path)
    pipeline = ModelInferencePipeline(bundle)
    recorder = _ShadowRecorder()
    bot_config = BotConfig(
        mode=BotMode.OFFLINE_REPLAY,
        symbol="EURUSD",
        candle_size_seconds=60,
        sessions_dir=tmp_path,
        risk_config=replace(
            RiskConfig(),
            loss_cooldown_seconds=0.0,
            max_daily_loss=100_000.0,
            max_trades_per_session=100,
        ),
    )
    controller = BotController(
        bot_config,
        model_bundle=bundle,
        inference_pipeline=pipeline,
        allow_actionable_signals=True,
        session_id=session_id,
        paper_engine_observer=lambda engine: wrap_paper_engine(
            engine, recorder, candle_size_seconds=60
        ),
    )
    feature_buffer = controller.engine.feature_buffer
    # Populate the real causal buffer first; status is derived from the window.
    warmup_candles = [_candle(index) for index in range(-25, 0)]
    assert feature_buffer.warm_up(warmup_candles) == len(warmup_candles)
    assert feature_buffer.status is BufferStatus.READY

    runtime = ContinuousBotRuntime(
        config=RuntimeConfig(
            mode=BotMode.OFFLINE_REPLAY,
            symbol="EURUSD",
            candle_size_seconds=60,
            desktop_observation_shadow=False,
        ),
        client=client,
        model_bundle=bundle,
        sessions_dir=tmp_path,
        controller=controller,
    )
    runtime._session_id = session_id
    runtime._started_at = __import__("time").time()
    runtime._final_access_status = {
        "authentication_status": "UNKNOWN",
        "read_only_market_permission": "NOT_GRANTED",
        "practice_wallet_authority": "CONFLICTING",
        "local_paper_execution": "LOCAL_PAPER_ONLY",
        "genuine_broker_execution": "DISABLED",
    }
    controller.start()
    return runtime, controller, recorder


@pytest.mark.asyncio
async def test_runtime_paper_lifecycle_persists_calibrated_settlement_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real runtime path writes one fully evidenced simulated order lifecycle."""
    monkeypatch.delenv("IQRESEARCH_DESKTOP_SHADOW", raising=False)
    runtime, controller, recorder = _make_runtime(tmp_path)
    candles = [_candle(index) for index in range(3)]

    await runtime._run_replay_loop(candles)
    await runtime._cleanup()

    assert len(recorder.calls) == 3
    journal_path = Path(runtime.final_journal_path)
    records = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 3

    opened = records[0]
    assert opened["paper_order_id"] is not None
    assert opened["model_manifest_sha256"] == CALIBRATED_BUNDLE_DIGEST
    assert opened["effective_call_threshold"] == 0.60
    assert opened["effective_put_threshold"] == 0.40
    assert opened["threshold_source"] == PHASE30_SOURCE
    assert opened["calibration_version"] == "2.0"
    assert opened["raw_probability"] == 0.75
    assert 0.60 < opened["calibrated_probability"] < 0.75
    assert opened["entry_price_source"] == "research_simulated_completed_candle_close"
    assert opened["broker_quote_claimed"] is False
    assert opened["execution_evidence"]["decision_ts"] == float(candles[0].to_ts)

    # The journal is reconciled in place when the target candle arrives, so the
    # opening record also carries the completed lifecycle evidence.
    settled = opened
    assert settled["exit_price"] is not None
    assert settled["settlement_pnl"] is not None
    assert settled["settlement_status"] == "SETTLED"
    assert settled["settlement_price_source"] == ("research_simulated_completed_candle_close")
    assert settled["settlement_candle_to_ts"] == candles[1].to_ts
    assert settled["settlement_observation_ts"] == float(candles[1].to_ts)

    summary = json.loads(Path(runtime.final_report_path).read_text(encoding="utf-8"))
    trade = summary["trades"][0]
    assert trade["contract_timing_kind"] == "candle_boundary"
    assert trade["target_candle_to_ts"] == candles[0].to_ts + 60
    assert trade["entry_ts"] == float(candles[0].to_ts)
    assert trade["expiry_ts"] == float(candles[0].to_ts + 60)
    assert trade["settlement_price"] == settled["exit_price"]
    assert summary["model_identity"]["manifest_sha256"] == CALIBRATED_BUNDLE_DIGEST
    assert summary["snapshot"]["local_paper_execution"] == "LOCAL_PAPER_ONLY"
    assert summary["snapshot"]["genuine_broker_execution"] == "DISABLED"
    assert summary["snapshot"]["practice_wallet_authority"] == "CONFLICTING"
    # The final candle opens the next simulated contract; its target has not
    # arrived, so it must remain explicitly pending rather than being settled
    # from a later or fabricated candle.
    open_orders = controller.engine.wrapped_engine.open_orders
    assert len(open_orders) == 1
    pending = open_orders[0]
    assert pending.metadata["target_candle_to_ts"] == candles[2].to_ts + 60
    assert pending.metadata["settlement_status"] == "PENDING"


@pytest.mark.asyncio
async def test_shadow_wrapper_preserves_allow_decisions_and_gap_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passive capture never overrides decision gating or verified gap recovery."""
    monkeypatch.delenv("IQRESEARCH_DESKTOP_SHADOW", raising=False)
    gate_dir = tmp_path / "gate"
    gap_dir = tmp_path / "gap"
    gate_dir.mkdir()
    gap_dir.mkdir()

    # 1. The passive wrapper must forward the decision gate unchanged.
    _, gate_controller, gate_recorder = _make_runtime(gate_dir)
    gate_anchor = _candle(0)
    gate_candle = _candle(1)
    gate_controller.process_candle(
        gate_anchor, now_ts=float(gate_anchor.to_ts), persist_snapshot=False
    )

    seen_allow_decisions: list[bool] = []
    raw_engine = gate_controller.engine.wrapped_engine
    original = raw_engine.process_candle

    def _spy(candle: Candle, *, now_ts: float | None = None, allow_decisions: bool = True) -> Any:
        seen_allow_decisions.append(allow_decisions)
        return original(candle, now_ts=now_ts, allow_decisions=allow_decisions)

    raw_engine.process_candle = _spy  # type: ignore[method-assign]
    gate_controller.block_paper_decisions("offline test gate")
    blocked = gate_controller.process_candle(
        gate_candle, now_ts=float(gate_candle.to_ts), persist_snapshot=False
    )
    assert blocked is None
    assert seen_allow_decisions[-1] is False
    assert gate_recorder.calls[-1]["order_id"] is None
    gate_controller.unblock_paper_decisions()
    assert gate_controller.paper_decision_permission == "ALLOWED"

    # 2. A verified historical backfill restores continuity without allowing a
    # late decision; permission returns only after a fresh accepted candle.
    anchor = _candle(0)
    missing = _candle(1, provenance="historical")
    candidate = _candle(2)

    class _Client:
        offline = False
        state = SimpleNamespace(value="CONNECTED")
        last_message_at = None

        async def get_candles(self, *_args: Any, **_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(errors=(), source="iqoption", candles=[missing])

    runtime, controller, _ = _make_runtime(gap_dir, client=_Client())
    controller.process_candle(anchor, now_ts=float(anchor.to_ts), persist_snapshot=False)

    validation = StreamValidationResult(
        verdict=StreamValidationVerdict.GAP_DISCONTINUITY,
        is_valid=False,
        message="offline gap fixture",
        candle_from_ts=candidate.from_ts,
        candle_to_ts=candidate.to_ts,
    )
    await runtime._recover_completed_candle_gap(
        candidate, validation, observed_at_ts=float(candidate.to_ts)
    )
    assert runtime._candle_recovery.backfill_result.startswith("verified_historical_backfill")
    assert controller.paper_decision_permission == "BLOCKED"
    await runtime._after_accepted_completed_candle()
    assert controller.paper_decision_permission == "ALLOWED"
