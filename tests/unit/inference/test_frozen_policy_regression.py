"""Frozen-threshold binding and degenerate-artifact abstention regressions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from iqoption_research.inference import frozen_policy
from iqoption_research.inference.pipeline import ModelInferencePipeline
from iqoption_research.ml.calibration.calibrator import ProbabilityCalibrator
from iqoption_research.ml.models.baselines import LogisticRegressionModel
from iqoption_research.ml.tracking.artifacts import (
    ModelBundle,
    load_model_bundle,
    save_model_bundle,
)
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.research.datasets.integrity import PointInTimeRecord
from iqoption_research.research.features.pipeline import FeatureRow

DEFECTIVE_LOGISTIC_BUNDLE = Path("data/phase30/study-001/models/logistic_regression")
DEFECTIVE_MANIFEST_SHA256 = "077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450"


def _build_synthetic_defective_bundle(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ModelBundle, str]:
    clf = LogisticRegressionModel().fit(
        np.array([[0.0, 0.0], [1.0, 1.0], [0.2, 0.1], [0.8, 0.9]]),
        np.array([0, 1, 0, 1]),
        feature_names=["f1", "f2"],
    )
    cal = ProbabilityCalibrator("sigmoid")
    cal._slope = 1e-6
    cal._intercept = 0.24942771486393434
    cal._is_fitted = True
    cal._fit_version = "1.0"
    cal._classes = np.array([0, 1])
    save_model_bundle(
        root,
        clf,
        calibrator=cal,
        metadata={
            "calibration_version": "1.0",
            "model_provenance": "authentic_market_data",
            "metadata": {
                "contract_hash": frozen_policy.PHASE30_CONTRACT_HASH,
                "target_contract": {"confidence_threshold": 0.60},
            },
        },
    )
    loaded = load_model_bundle(root, verify=True)
    policies: dict[str, Any] = dict(frozen_policy.FROZEN_THRESHOLD_POLICIES)
    policies[loaded.manifest_sha256] = frozen_policy.FrozenThresholdPolicy(
        manifest_sha256=loaded.manifest_sha256,
        call_threshold=0.60,
        put_threshold=0.40,
        contract_hash=frozen_policy.PHASE30_CONTRACT_HASH,
        source=frozen_policy.PHASE30_SOURCE,
    )
    monkeypatch.setattr(frozen_policy, "FROZEN_THRESHOLD_POLICIES", policies)
    return loaded, loaded.manifest_sha256


def test_frozen_thresholds_bound_to_verified_manifest_and_degenerate_artifact_abstains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if DEFECTIVE_LOGISTIC_BUNDLE.is_dir():
        bundle = load_model_bundle(DEFECTIVE_LOGISTIC_BUNDLE, verify=True)
        expected_sha = DEFECTIVE_MANIFEST_SHA256
    else:
        bundle, expected_sha = _build_synthetic_defective_bundle(
            tmp_path / "defective_lr", monkeypatch
        )
    assert bundle.manifest_sha256 == expected_sha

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
