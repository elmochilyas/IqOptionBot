# H5 Developmental Investigation — Executed Results

Date: 2026-12-01. Offline. `NO_DEMONSTRATED_EDGE`; genuine execution DISABLED.
Suite: `suite_20261201_061045_39f01887` (6/6 completed, 0 failed)
Summary: `data/experiments/suite_20261201_061045_39f01887/summary.json`
Snapshot: `rds_eurusd_m1_dev_filtered_20261201` (78,386 rows, 100% catalog-sourced)

## 1. Dataset discrepancy (resolved)

- Merged snapshot: 78,394 rows = 78,294 legacy + 100 extended-live.
- Of the 100 extended-live boundaries, 92 are also covered by legacy catalog
  intervals (identical observations collapsed at snapshot build); 8 are
  extended-only timestamps (1795211460 and 1795211520…1795211880).
- Filtered snapshot: 78,394 − 8 = **78,386**, with 0 extended-live rows and
  provenance 100% `LEGACY_AUTHENTIC_COLLECTION`. No catalog change, no filter defect.

## 2. Contract

`EURUSD_M1_FIVE_BAR_V1` (registered as `plan_h5_development_20261201`): M1 input,
decision at completed candle F, entry at F close, target F+300 close, five
contiguous future candles, ties excluded, horizon-5 purge/embargo, causal features.

## 3. Results (logistic regression, no calibration, threshold 0.50 diagnostic only)

| Trial | Features | ROC AUC | Brier | ECE | Coverage | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| H5-A V2 All | 34 | 0.5040 | 0.2838 | 0.1037 | 1.0000 | 0.5069 |
| H5-B Regime & Temporal | 28 | 0.4991 | 0.2719 | 0.0824 | 1.0000 | 0.5009 |
| baseline majority | 34 | 0.4901 | 0.2521 | 0.0334 | 1.0000 | 0.4974 |
| baseline momentum | 34 | 0.4991 | 0.2526 | 0.0510 | 1.0000 | 0.4990 |
| baseline reversal | 34 | 0.5009 | 0.2524 | 0.0490 | 1.0000 | 0.5010 |
| baseline seeded random | 34 | 0.5012 | 0.3320 | 0.2485 | 1.0000 | 0.5004 |

## 4. Interpretation

- No discrimination at five bars either: every AUC is 0.490–0.504 and accuracy
  ~0.50 at full coverage. H5-A does not beat the baselines.
- Overlapping five-minute targets inflate effective sample size; the point
  estimates are far inside noise, so no edge is claimed.
- H5-C (causal multi-timeframe M5/M15 context) was **not run**: the Phase 42 runner
  has no multi-timeframe preset, and building one would be a new feature engine.
  Reported as a limitation, not substituted.

## 5. Recommendation

Both horizons and all tested feature subsets are uninformative. The next step is not
more models or thresholds but data: the protocol's requirement of 20,000–30,000
additional post-collection candles. Until then, keep `NO_DEMONSTRATED_EDGE` and
genuine execution DISABLED.

## 6. Not done

Persisted prediction series, per-fold boundary tables, feature-level diagnostics and
PAPER simulation remain open; PAPER is deferred because no candidate shows
discrimination with sufficient coverage. No P&L is claimed.