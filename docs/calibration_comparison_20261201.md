# Calibration Comparison — Executed Results

Date: 2026-12-01. Offline. `NO_DEMONSTRATED_EDGE`; genuine execution DISABLED.
Suite: `suite_20261201_045035_2d2ab3c1` (15/15 completed, 0 failed)
Summary: `data/experiments/suite_20261201_045035_2d2ab3c1/summary.json`
Plan: `plan_calibration_comparison_20261201`

## 1. ECE fix verification

The previous constant ECE (0.49686) was an argument-order defect. After the fix, ECE
varies by model and calibration method (0.004 to 0.214), confirming the statistic is
now computed from the correct inputs.

## 2. Results (pooled, 3-fold walk-forward, threshold 0.60)

| Model | Cal. | ROC AUC | Brier | ECE | Coverage | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| random_forest | none | 0.5044 | 0.2516 | 0.0262 | 0.0487 | 0.4993 |
| random_forest | isotonic | 0.5062 | 0.2503 | 0.0070 | 0.0051 | 0.5545 |
| random_forest | sigmoid | 0.5047 | 0.2500 | 0.0040 | 0.0004 | 0.3529 |
| extra_trees | none | 0.5046 | 0.2507 | 0.0149 | 0.0038 | 0.4843 |
| extra_trees | isotonic | 0.5048 | 0.2503 | 0.0089 | 0.0046 | 0.5211 |
| extra_trees | sigmoid | 0.5052 | 0.2500 | 0.0044 | 0.0006 | 0.3846 |
| hist_gradient_boosting | none | 0.5056 | 0.2605 | 0.0671 | 0.2369 | 0.5050 |
| hist_gradient_boosting | isotonic | 0.5058 | 0.2502 | 0.0063 | 0.0032 | 0.5338 |
| hist_gradient_boosting | sigmoid | 0.5018 | 0.2500 | 0.0054 | 0.0000 | n/a |
| logistic_regression | none | 0.5082 | 0.2854 | 0.1046 | 0.2871 | 0.5083 |
| logistic_regression | isotonic | 0.5054 | 0.2502 | 0.0082 | 0.0061 | 0.5020 |
| logistic_regression | sigmoid | 0.5032 | 0.2500 | 0.0049 | 0.0001 | 0.3333 |
| compact_neural_network | none | 0.5058 | 0.3250 | 0.2139 | 0.6662 | 0.5071 |
| compact_neural_network | isotonic | 0.5022 | 0.2503 | 0.0061 | 0.0006 | 0.4400 |
| compact_neural_network | sigmoid | 0.4986 | 0.2501 | 0.0063 | 0.0000 | n/a |

## 3. Interpretation

- **No discrimination exists at this horizon.** Every raw AUC is 0.504–0.508 and every
  calibrated AUC is 0.499–0.506. Calibration does not create or destroy signal here;
  there is none to preserve.
- Raw probabilities are badly calibrated (ECE up to 0.214) but that is a symptom of
  uninformative scores, not the cause of the absence of edge.
- Isotonic/sigmoid calibration collapses the selective coverage to below 1% (often
  0.0–0.1%), so the reported selective accuracy is based on a handful of rows.
- Baselines from the first campaign remain at ~0.50 accuracy with full coverage.

## 4. Recommendation (Task 7)

Raw probabilities show no meaningful discrimination, so further calibration or
threshold work is not justified. The next controlled step is **feature ablation** on
the development partitions using the existing pipelines (V2 All, Price Action Only,
Volatility & Trend, Regime & Temporal, V1 Baseline) with a single fixed model family
and no calibration, to test whether any feature subset carries signal. If the one-bar
target still shows none, register a separate five-minute experiment using the existing
Phase 43 multi-horizon infrastructure (not the H1–H60 matrix).

## 5. Not done in this task

Per-fold timestamp boundaries, the full threshold grid, paired baseline statistics,
PAPER simulation, and desktop surfacing remain open; no P&L is claimed.