"""Known-answer regression for ECE argument order in walk-forward reporting.

The pooled/per-fold ECE calls once passed (probabilities, labels) into a
function whose signature is (y_true, y_prob), producing a constant ~0.49686
regardless of model. These tests pin the correct order.
"""

from __future__ import annotations

import numpy as np

from iqoption_research.ml.calibration.metrics import (
    evaluate_calibration,
    expected_calibration_error,
)


def test_perfectly_calibrated_probabilities_have_zero_ece() -> None:
    y = np.array([0, 1, 0, 1, 1, 0])
    p = y.astype(float)
    assert evaluate_calibration(y, p, n_bins=10).ece == 0.0
    assert expected_calibration_error(y, p, n_bins=10) == 0.0


def test_ece_uses_labels_as_labels_and_probabilities_as_confidence() -> None:
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4])
    correct = evaluate_calibration(y, p, n_bins=10).ece
    swapped = evaluate_calibration(p, y, n_bins=10).ece
    assert correct == expected_calibration_error(y, p, n_bins=10)
    assert not np.isclose(correct, swapped)
    # A miscalibrated but non-degenerate probability vector must not report ~0.5.
    assert correct < 0.49


def test_constant_probabilities_report_the_label_base_rate_gap() -> None:
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 1])
    p = np.full(len(y), 0.5)
    # confidence 0.5 vs accuracy 0.6 -> ECE 0.1
    assert np.isclose(evaluate_calibration(y, p, n_bins=10).ece, 0.1)
