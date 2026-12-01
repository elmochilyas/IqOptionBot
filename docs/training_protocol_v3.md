# Training Protocol v3 — EURUSD M1 Next-Bar Direction

Protocol id: `PROTOCOL_EURUSD_M1_NEXT_BAR_V3`
Status: prepared, not executed. `NO_DEMONSTRATED_EDGE` remains in force and genuine
execution remains DISABLED.

This protocol reuses the existing training, calibration, artifact and PAPER
infrastructure. It does not introduce a new engine or research framework.

## 1. Pre-registration

Before training, persist a manifest containing:

- protocol id and contract signature (`EURUSD_M1_NEXT_BAR_V1`);
- dataset path, SHA-256, row count, coverage and provenance;
- contiguous-segment boundaries, closures and unscheduled gaps;
- split boundaries with purge/embargo;
- ordered feature schema and scaler policy;
- model families and fixed hyperparameters;
- calibration method, selective-prediction grid, payout assumptions;
- existing risk limits (unchanged);
- the single final-test decision rule and all gates below.

Any change after the first training run creates protocol v3.x and must be recorded
before looking at the final test.

## 2. Data eligibility

- Use only verified, non-OTC EURUSD 60 s candles from a frozen research snapshot whose
  checksum matches its manifest.
- Exclude the 8 `EXTENDED_LIVE_COLLECTION` candles with conflicting account
  indicators from primary analysis; report a sensitivity run if desired.
- Never reuse the Phase 30 partitions or the 3,559 inspected evaluation rows as a
  holdout.
- Require at least 20,000 post-collection usable rows before confirmatory training;
  30,000 is preferred.
- Reject rows whose 21-bar context or next-bar target crosses a gap or closure.
- Freeze the final test snapshot before any model sees it.

## 3. Labels and boundaries

Use `build_next_bar_dataset` and the canonical contract: features end at F close,
entry at F close, target at F+60 close, ties refunded and excluded, gaps rejected,
zero research latency. Every bundle must declare this contract and pass
`assert_contract_compatible`.

## 4. Chronological partitions

- Proportions: 60% train, 15% calibration, 10% selection, 15% test.
- Order strictly by time; never shuffle across time.
- Purge one full label horizon at every boundary; apply a one-bar embargo after it.
- Assert `max(expiry[earlier]) < min(feature_start[later])` and no shared rows.
- Fit scalers, calibrators, feature selection and thresholds inside train/calibration
  only. The selection partition chooses among pre-declared candidates. The test
  partition is evaluated once.

## 5. Walk-forward evaluation

- Expanding window, step one trading day, minimum 10,000 training rows.
- Each fold: fit on prior data, calibrate on the last 15% of that window, evaluate on
  the next trading day; purge the boundary.
- Report per-fold accuracy, AUC, Brier score, calibration error, coverage and net EV.
- A result that exists in only one fold is not evidence. Require consistent sign and
  a confidence interval that excludes the break-even rate.

## 6. Leakage detection

Automated checks, all deterministic:

1. Perturb candles after F; features at or before F must be unchanged.
2. No feature name may derive from the target or from a future candle.
3. Split isolation and purge assertions from `chronological_split_plan`.
4. Scaler statistics fitted only on the training partition.
5. Duplicate rows/signatures must not appear in two partitions.
6. Contract metadata must match the dataset signature.
7. A model must not be evaluated on rows it saw during fitting or calibration.

## 7. Models and baselines

Supported by the existing infrastructure: Logistic Regression, Random Forest,
HistGradientBoosting and calibrated ensembles. Use fixed, pre-declared
hyperparameters; tune only inside the training/calibration partitions.

Mandatory baselines:

- always UP and always DOWN;
- training-majority direction;
- last-bar persistence;
- a single-feature logistic model (for example `return_1` only).

A model that does not beat the majority baseline on calibration and selection has no
case for the test partition.

## 8. Calibration and discrimination

- Report reliability curve, Brier score, expected calibration error, and calibration
  slope/intercept before any selective prediction.
- Report AUC with a bootstrap confidence interval, accuracy, log loss, and accuracy
  against the payout break-even rate.
- A degenerate probability range or a single predicted class is a failure, not a
  result.
- Do not lower the `0.60 / 0.40` decision thresholds to increase trade count. Any
  threshold study is pre-declared on calibration/selection only and reported as a
  coverage curve.

## 9. Selective prediction

Pre-declare a confidence grid (for example 0.50 to 0.70 in 0.01 steps). For each
threshold report coverage, accuracy, net EV and maximum drawdown. Abstention is a
first-class outcome; the default remains SKIP in the undecided band. A high-coverage
low-accuracy policy is rejected even if its total profit is positive in one sample.

## 10. Payout sensitivity

Net EV per trade at stake 1: `p * payout - (1 - p)`. Break-even accuracy is
`1 / (1 + payout)`:

| Payout | Break-even accuracy |
| ---: | ---: |
| 0.80 | 55.56% |
| 0.85 | 54.05% |
| 0.90 | 52.63% |
| 0.95 | 51.28% |

Evaluate at 0.80, 0.85 and 0.90; never assume the most favourable payout. Report the
payout used by the PAPER environment and the sensitivity range.

## 11. Risk-constrained PAPER evaluation

Keep the existing limits unchanged: max stake 200, daily gross loss 500, 10% drawdown,
3 consecutive losses, 60 s cooldown, 50 trades per session. Run PAPER only, one engine
per UTC day, with provenance `historical` in replay. No real orders, account
switching, HAUT/BAS, deposits or withdrawals.

## 12. Feature ablation

Ablation groups: returns, trend, volatility, candle structure, session, volume. Run
leave-one-group-out and add-one-group-in on train/calibration. Retain an addition only
if it improves calibration or discrimination out of sample, remains stable across
folds, and does not create leakage or extreme collinearity.

## 13. Decision gates

A candidate may be described as having demonstrated an edge only if all hold:

- at least 20,000 usable post-collection rows and at least 30 trades per fold;
- accuracy confidence interval excludes the payout break-even rate;
- calibration error is acceptable and not systematically overconfident;
- improvement replicates across walk-forward folds and both directions;
- net EV remains positive at payout 0.80 and under existing risk limits;
- no leakage check failed and the final test was touched once.

Otherwise the outcome is `NO_DEMONSTRATED_EDGE`, and no threshold, risk limit or
contract may be weakened to change it. Genuine execution stays DISABLED.

## 14. Artifact requirements

Every new bundle must persist: contract version and signature, ordered feature names,
scaler fitted on train only, calibrator, model family and hyperparameters, random
seed, dataset SHA-256 and fingerprint, split boundaries, protocol id, and evaluation
receipts. Promotion is blocked if any item is missing or the contract check fails.
