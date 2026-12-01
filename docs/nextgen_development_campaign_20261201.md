# Next-Generation Development Campaign — Executed Results

Date: 2026-12-01. Offline only. No broker connection, no orders, no promotion.
`NO_DEMONSTRATED_EDGE` and genuine execution `DISABLED` remain in force.

## 1. Campaign identity

- Plan: `plan_nextgen_v3_development_20261201` (9 pre-declared trials, sha `7a8fcf71…`)
- Suite: `suite_20261201_044139_18b11c5d`
- Summary: `data/experiments/suite_20261201_044139_18b11c5d/summary.json`
- Completed 9 / 9, failed 0
- Global disposition: `NO_DEMONSTRATED_EDGE`
- Best trial by pooled accuracy: `dev_baseline_rule_based_reversal` (a baseline, not a model)
- Contract declared on every trial: `EURUSD_M1_NEXT_BAR_V1`, timeframe 60 s, holding 60 s
- Data: merged snapshot `rds_eurusd_m1_20261130_215218_50effebfbab5`, development partitions only; reserved test partition untouched

## 2. Results (pooled out-of-sample, 3-fold expanding walk-forward)

| Trial | Accuracy | ROC AUC | Brier | ECE | Coverage | Exp. @0.85 | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| random_forest (V2 All, isotonic, 0.60) | 0.5545 | 0.5062 | 0.2503 | 0.4969 | 0.0051 | +0.0258 | HIGH_ABSTENTION_INSUFFICIENT_COVERAGE |
| extra_trees | 0.5211 | 0.5048 | 0.2503 | 0.4969 | 0.0046 | −0.0361 | HIGH_ABSTENTION_INSUFFICIENT_COVERAGE |
| hist_gradient_boosting | 0.5338 | 0.5058 | 0.2502 | 0.4969 | 0.0032 | −0.0124 | HIGH_ABSTENTION_INSUFFICIENT_COVERAGE |
| logistic_regression | 0.5020 | 0.5054 | 0.2502 | 0.4969 | 0.0061 | −0.0713 | HIGH_ABSTENTION_INSUFFICIENT_COVERAGE |
| compact_neural_network | 0.4400 | 0.5022 | 0.2503 | 0.4969 | 0.0006 | −0.1860 | INSUFFICIENT_SAMPLE_SIZE_NO_EDGE |
| majority_class (baseline) | 0.4996 | 0.5004 | 0.2500 | 0.4969 | 1.0000 | −0.0758 | NEGATIVE_HYPOTHETICAL_EXPECTANCY |
| rule_based_momentum | 0.4951 | 0.4951 | 0.2530 | 0.4969 | 1.0000 | −0.0841 | NEGATIVE_HYPOTHETICAL_EXPECTANCY |
| rule_based_reversal | 0.5049 | 0.5049 | 0.2520 | 0.4969 | 1.0000 | −0.0659 | NEGATIVE_HYPOTHETICAL_EXPECTANCY |
| seeded_random | 0.5022 | 0.5010 | 0.3323 | 0.4969 | 1.0000 | −0.0709 | NEGATIVE_HYPOTHETICAL_EXPECTANCY |

## 3. Interpretation

- No candidate discriminates: every ROC AUC is within 0.006 of 0.50, and no model beats the baselines.
- Calibration is degenerate: ECE 0.49686 on every trial, i.e. the isotonic map is effectively constant on the small calibration segment. Reported probabilities must not be used for decisions.
- Selectivity is extreme: at the pre-declared 0.60 threshold the models trade 0.03–0.6% of eligible bars, so their accuracy rests on a handful of rows. This is not evidence of edge.
- Baselines with full coverage have negative hypothetical expectancy at payout 0.85 (break-even 54.05%).
- The single positive expectancy (random forest, +0.026/trade) comes from 0.5% coverage and is not evidence.

## 4. Artifacts

- Suite summary (versioned, immutable): `data/experiments/suite_20261201_044139_18b11c5d/summary.json`
- Per-trial ledger rows: `data/ml_experiments.db` (`phase42_experiments`)
- No candidate bundles were frozen: Phase 42 evaluates and records; freezing is a separate Stage B action and was not performed, so nothing was promoted.

## 5. Not executed

- PAPER simulation: the Phase 42 runner persists metrics but not per-trade direction/entry/exit series, and the existing simulator (`research/evaluation_metrics.simulate`) requires those series. Running it would require re-emitting predictions, which was not done here. No P&L, drawdown or trade count is claimed.
- Confirmatory evaluation: reserved test partition untouched.

## 6. Recommended next experiment (evidence-based)

Do not tune thresholds on these results. The next controlled step is a calibration-and-coverage study on the development partitions: uncalibrated and sigmoid probabilities with a pre-declared coverage curve, to establish whether any signal exists before any further model search.