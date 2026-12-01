"""Frozen-threshold binding and degenerate-artifact abstention regressions."""

from __future__ import annotations

from pathlib import Path

from iqoption_research.inference.pipeline import ModelInferencePipeline
from iqoption_research.ml.tracking.artifacts import load_model_bundle
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.research.datasets.integrity import PointInTimeRecord
from iqoption_research.research.features.pipeline import FeatureRow

DEFECTIVE_LOGISTIC_BUNDLE = Path("data/phase30/study-001/models/logistic_regression")
DEFECTIVE_MANIFEST_SHA256 = "077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450"


def test_frozen_thresholds_bound_to_verified_manifest_and_degenerate_artifact_abstains() -> None:
    bundle = load_model_bundle(DEFECTIVE_LOGISTIC_BUNDLE, verify=True)
    assert bundle.manifest_sha256 == DEFECTIVE_MANIFEST_SHA256

    pipeline = ModelInferencePipeline(bundle)
    assert pipeline.call_threshold == 0.60
    assert pipeline.put_threshold == 0.40
    assert pipeline.threshold_source == "phase30_study_registry"

    pit = PointInTimeRecord(
        candle_from_ts=1796039400,
        candle_to_ts=1796039460,
        available_at_ts=1796039460,
        decision_ts=1796039460,
        execution_earliest_ts=1796039460,
    )
    row = FeatureRow(
        index=0,
        symbol="EURUSD",
        candle_from_ts=1796039400,
        candle_to_ts=1796039460,
        available_at_ts=1796039460,
        pit=pit,
        is_warmup=False,
        features=dict.fromkeys(bundle.feature_names, 0.0),
    )

    result = pipeline.infer(row)

    assert result.direction == SignalDirection.HOLD
    assert result.abstention_reason is not None
    assert "DEGENERATE_CALIBRATION" in result.abstention_reason
    assert result.effective_call_threshold == 0.60
    assert result.effective_put_threshold == 0.40
    assert result.threshold_source == "phase30_study_registry"
    assert result.calibration_version == "1.0"
