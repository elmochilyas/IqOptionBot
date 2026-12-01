# Feature Ablation — Executed Results

Date: 2026-12-01. Offline. `NO_DEMONSTRATED_EDGE`; genuine execution DISABLED.
Suite: `suite_20261201_051247_1bffcf11` (4/4 completed, 0 failed)
Summary: `data/experiments/suite_20261201_051247_1bffcf11/summary.json`
Snapshot: `rds_eurusd_m1_dev_filtered_20261201` (78,386 rows, extended-live sources excluded)

## 1. Classification of earlier trials

The 24 trials in `suite_20261201_044139_18b11c5d` (9) and
`suite_20261201_045035_2d2ab3c1` (15) are **non-compliant** with the
provenance-filtering policy: `ExperimentRunner.run_suite` loads the entire snapshot,
so those runs included the extended-live sessions. Their results are preserved
unchanged as diagnostic evidence only. The reserved test partition was not used by
any run (the runner slices train + val).

The first ablation attempt (`suite_20261201_050338_1bffcf11`) is also
non-compliant: its snapshot-selection rule reused the 11,930-candle job snapshot, and
Phase 42 has no V1 preset, so A5 duplicated A2.

## 2. Results (logistic regression, no calibration, threshold 0.50, H=1)

| Pipeline | Features | ROC AUC | Brier | ECE | Coverage | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| A1 V2 All (`full_v2_combined`) | 34 | 0.5081 | 0.2854 | 0.1048 | 1.0000 | 0.5076 |
| A2 Price Action Only (`price_action_only`) | 12 | 0.5024 | 0.2539 | 0.0293 | 1.0000 | 0.5022 |
| A3 Volatility & Trend (`price_action_volatility_trend`) | 24 | 0.5038 | 0.2555 | 0.0395 | 1.0000 | 0.5037 |
| A4 Regime & Temporal (`price_action_volatility_trend_temporal`) | 28 | 0.5074 | 0.2667 | 0.0722 | 1.0000 | 0.5064 |

A5 (V1 Baseline) could not be run: the Phase 42 runner selects features only from
`CausalFeaturePipelineV2` presets, and the V1 pipeline is not among them. It is
reported as unavailable rather than mapped onto a different schema.

Note: the preset names are cumulative, so A3/A4 expose 24/28 features, not the 12/7
shown in the desktop labels.

## 3. Interpretation

- No feature subset discriminates: AUC 0.502–0.508 across all four, accuracy
  0.502–0.508 at full coverage.
- Adding features does not help; the 34-feature set is the best of a bad set
  (0.5081) and the 12-feature set the weakest (0.5024). Differences of this size are
  noise, not a ranking.
- With the ECE argument order fixed, ECE now reflects real miscalibration
  (0.029–0.105) rather than a constant.

## 4. Recommendation

Feature ablation does not reveal signal at the one-bar horizon. The conditional H5
experiment is therefore justified: register a five-minute contract
(`EURUSD_M1_H5_NEXT_BAR_V1`-style, decision at F close, target F+300 close,
horizon-specific purge/embargo) using the existing Phase 43 infrastructure, with
logistic regression on V2 All and one pre-declared subset, plus the standard
baselines. Do not run the H1–H60 matrix.

## 5. Not done

Per-fold timestamp boundaries and row counts, persisted prediction series,
feature-level diagnostics, paired baseline statistics, H5 execution and PAPER
simulation remain open. No P&L is claimed.