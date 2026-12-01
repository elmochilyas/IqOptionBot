"""Deterministic regressions for constrained Platt fitting and frozen policies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from iqoption_research.ml.calibration.calibrator import ProbabilityCalibrator
from iqoption_research.ml.models.baselines import LogisticRegressionModel
from iqoption_research.ml.tracking.artifacts import (
    load_model_bundle,
    save_model_bundle,
)

DEFECTIVE_LOGISTIC_BUNDLE = Path("data/phase30/study-001/models/logistic_regression")
DEFECTIVE_MANIFEST_SHA256 = "077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450"


def test_negative_platt_slope_is_constrained_with_refitted_intercept() -> None:
    """A clamped slope must not retain an intercept from the unconstrained fit."""
    raw = np.array([0.45, 0.48, 0.50, 0.52, 0.55] * 20, dtype=np.float64)
    labels = np.array([1, 1, 0, 0, 0] * 20, dtype=np.int64)

    calibrator = ProbabilityCalibrator("sigmoid").fit(raw, labels)

    assert calibrator.slope_ >= 0.0
    assert calibrator.slope_ != 1e-6 or abs(calibrator.intercept_) < 2.0
    calibrated = calibrator.calibrate_positive(raw)
    assert np.all(np.isfinite(calibrated))
    assert calibrated.max() - calibrated.min() < 1e-6


def test_legacy_defective_artifact_is_detected_as_degenerate(tmp_path: Path) -> None:
    if DEFECTIVE_LOGISTIC_BUNDLE.is_dir():
        bundle = load_model_bundle(DEFECTIVE_LOGISTIC_BUNDLE, verify=True)
    else:
        clf = LogisticRegressionModel().fit(
            np.array([[0.0, 0.0], [1.0, 1.0], [0.2, 0.1], [0.8, 0.9]]),
            np.array([0, 1, 0, 1]),
            feature_names=["f1", "f2"],
        )
        cal = ProbabilityCalibrator("sigmoid")
        cal._slope = 1e-6
        cal._intercept = 0.24942771486393434
        cal._is_fitted = True
        cal._classes = np.array([0, 1])
        save_model_bundle(tmp_path / "defective_lr", clf, calibrator=cal)
        bundle = load_model_bundle(tmp_path / "defective_lr", verify=True)
    calibrator = bundle.calibrator
    assert calibrator is not None
    assert calibrator.slope_ == 1e-6
    assert calibrator.intercept_ == pytest.approx(0.24942771486393434)
    assert calibrator.degeneracy_reason == "DEGENERATE_CALIBRATION"
