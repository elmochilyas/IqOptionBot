# Controlled multi-model evaluation protocol (pre-registered)

Status: **executed once on 2026-11-30** over the fixed post-fitting window
recorded in section 9. The rules below were not changed after outcomes were
seen. No model was retrained, no threshold was tuned, and no winner is
selected. Section 9 is an execution record, not a revision of the rules.

## 1. Verified inventory

Eleven runtime-compatible bundle paths resolve to **four unique artifact
identities**, independently recomputed in this pass with
`load_model_bundle(..., verify=True)`:

| Identity | Manifest SHA-256 (prefix) | Paths | Model | Calibration | Frozen policy |
| --- | --- | ---: | --- | --- | --- |
| A | `8dc27f329148…` | 7 | Random forest | Sigmoid, legacy version `1.0` | None registered → explicit runtime thresholds |
| B | `90a53ae068da…` | 2 | Random forest | Sigmoid, slope `0.7054980129306883` | Phase30 `0.60 / 0.40` |
| C | `077bf5b0d72d…` | 1 | Logistic regression | **Degenerate** sigmoid, slope `1e-06` | Phase30 `0.60 / 0.40` |
| D | `166b3db28311…` | 1 | Majority-class prior (baseline) | None | Phase30 `0.60 / 0.40` |

Identity A paths: `phase13/candidate_models/candidate_h1_rf`;
`phase28/implementation-observation/model`;
`phase28/implementation-observation-v2/model`;
`phase28/operator-001/model`; `phase29/implementation-001/model`;
`phase29/operator-20261118-090107/model`; `phase29/review-001/model`.

Identity B paths: `phase30/prospective-001/model`;
`phase30/study-001/models/random_forest`.

Identity C: `phase30/study-001/models/logistic_regression`.
Identity D: `phase30/study-001/models/majority_direction_prior`.

Classification: A is seven duplicate copies of one artifact (not seven
independent models); B is two duplicate copies; C is a **defective calibration
artifact** included only as a diagnostic/abstention control, never as a
candidate for ranking; D is the baseline comparator.

## 2. Fixed inputs

- **Market data:** one identical chronological EURUSD M1 stream, point-in-time
  aligned, with the same warm-up window for every model.
- **Features:** each artifact's own persisted scaler and feature order. No
  re-fitting, reordering, or imputation may differ between models.
- **Thresholds:** artifact-specific frozen policy where registered, bound by
  manifest SHA-256 and checked against the embedded contract hash; runtime
  defaults only for identity A. No threshold may be tuned on the evaluation
  window.
- **Payout:** `0.85` assumption for every model, recorded per trade.
- **Settlement:** exact target candle boundary; `UNRESOLVED_NO_TARGET_CANDLE` if
  the boundary is missing; relative-duration contracts need an observed expiry
  quote and otherwise remain unresolved. No later candle is substituted.
- **Risk:** identical `RiskConfig` (`max_stake_per_trade=200`,
  `max_daily_loss=500` on `gross_realized`, `max_daily_drawdown_pct=10`,
  `max_consecutive_losses=3`, loss cooldown `60 s`) and identical stake.
- **Execution:** PAPER only; `genuine_broker_execution=DISABLED`.

## 3. Strict out-of-sample split

- Chronological only. Train / calibration / evaluation windows never overlap.
- Purge at least `horizon_bars` observations at every boundary and embargo at
  least one full label horizon after the calibration window.
- The evaluation window is touched **once**, after the protocol is fixed.
- Any artifact whose provenance cannot prove it never saw the evaluation window
  is reported as `PROVENANCE_UNVERIFIED` and excluded from ranking.
- No model selection, feature choice, threshold, or abstention rule may be
  revised using evaluation-window outcomes.

## 4. Baselines (computed from the training window, never future labels)

1. **Always-UP** — every bar CALL.
2. **Always-DOWN** — every bar PUT.
3. **Training-period majority class** — the majority label measured only on the
   training window, then applied unchanged to evaluation. An evaluation-window
   majority label is an oracle and must not be used as a prospective baseline.

## 5. Metrics (identical rows for every model and baseline)

- **Directional coverage:** decisions / eligible bars, plus abstention reasons.
- **AUC** on decisive outcomes (ties excluded, reported separately).
- **Brier score** and **log loss** on calibrated probabilities.
- **Calibration quality:** ECE and MCE with fixed bins, plus a reliability
  table; degenerate calibrators are reported, not silently ranked.
- **Directional accuracy:** overall, decisive-only, and per class.
- **Simulated P&L** under the fixed payout/settlement/risk rules, with win/loss
  counts and gross realized loss.
- **Maximum drawdown** in currency and percent.
- **Direction mix** (CALL/PUT/SKIP) to expose one-sided behavior.
- All metrics reported with sample counts and the number of unresolved
  settlements.

## 6. Confidence intervals with time-series dependence

Point estimates alone are not evidence. Use a **stationary or moving-block
bootstrap** (about 1,000 resamples) on the chronological evaluation rows:

- block length at least the prediction horizon and long enough to retain serial
  dependence (start at 10–20 bars for M1);
- resample blocks, not individual bars;
- report 95% intervals for AUC, Brier, accuracy, mean simulated P&L, and
  drawdown;
- where a metric is a ratio, resample the numerator and denominator jointly;
- do not report an interval that assumes independent observations.

A model is only interpretable if its interval for AUC and for simulated P&L
excludes the trivial baseline behavior, on data it never saw, with a sample
large enough for the interval to be informative.

## 7. Anti-cherry-picking rules

- One evaluation dataset, one fixed protocol, one reporting table.
- No post-hoc window selection, metric switching, or subgroup mining presented
  as the primary result.
- Duplicate artifact identities are collapsed to one row and labelled as
  duplicates.
- Identity C is reported as `DEGENERATE_CALIBRATION → HOLD/SKIP` regardless of
  any coincidental accuracy.
- A one-hour session (including `session_1796039257`) is **never** sufficient to
  select a winner.

## 8. Exit criteria for a future execution proposal

Even a favourable evaluation does not authorize Demo execution. Separate
approval is required after: verified product identity and market kind, a Demo
payout quote, a settlement rule verified against broker events, measured
latency, and reproducible out-of-sample edge with time-series-aware confidence
intervals. Until then the verdict remains `NO_DEMONSTRATED_EDGE` and genuine
execution remains `DISABLED`.

## 9. Execution record (2026-11-30)

Runner: `scripts/run_controlled_model_evaluation.py` (read-only).
Artifacts: `reports/model_eval_20261130/` (`metrics.json`,
`comparison_report.md`, `dataset_provenance.json`, `identity_policy.json`,
`charts/`).

- Dataset: verified merged EURUSD M1 research dataset
  `rds_eurusd_m1_20261121_105558_215496a1a71f` (66,464 broker-authentic
  candles, 2026-09-15 to 2026-11-20, no synthetic rows).
- Declared window start: 2026-11-14T14:42Z, one bar after identity A's artifact
  save time and after identity B/C/D's Phase 30 test label expiry
  (2026-11-13T13:40Z). **3,559 eligible feature rows**, all between
  2026-11-15T22:22Z and 2026-11-18T09:40Z (~2.5 trading days); 62,635 rows fall
  before the window. The verified dataset's later coverage is fragmentary (5
  contiguous bars on 2026-11-19, 8 on 2026-11-20), so the dataset end date is
  not usable coverage.
- Evidence class: `INTERNAL_OOS_AFTER_FITTING_NOT_PROSPECTIVE_CONFIRMATION`.
  First and only use of this window for evaluation.
- Identities: 11 bundle paths, 4 manifest identities, each evaluated once.
  A uses explicit runtime thresholds 0.55/0.45 (no policy registered); B/C/D use
  the registered Phase 30 0.60/0.40 policy. C is `DEGENERATE_CALIBRATION` and
  excluded from actionable evaluation. No artifact was repaired.

Results at the primary 85% local payout:

| Candidate | CALL/PUT/SKIP | Accuracy (decisive) | AUC [95% block CI] | Brier | Net P&L | Max DD |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| A legacy RF | 7 / 274 / 3,278 | 0.5012 | 0.5068 [0.489, 0.527] | 0.2511 | −310 | 705 |
| B Phase 30 RF | 0 / 0 / 3,559 | 0.5032 | 0.5052 [0.486, 0.525] | 0.2500 | 0 | 0 |
| C logistic | 0 / 0 / 3,559 | 0.4965 | 0.4956 [0.477, 0.516] | 0.2543 | ineligible | — |
| D majority prior | 0 / 0 / 3,559 | 0.5035 | undefined | 0.2500 | 0 | 0 |
| Always-UP | 3,559 / 0 / 0 | 0.4965 | undefined | 0.5035 | −185 | 530 |
| Always-DOWN | 0 / 3,559 / 0 | 0.5035 | undefined | 0.4965 | −350 | 815 |
| Training majority (PUT) | 0 / 3,559 / 0 | 0.5035 | undefined | 0.4965 | −350 | 815 |

Key findings:

1. **Identity B is structurally non-actionable.** Its calibrated P(UP) stays in
   [0.4836, 0.5003], never reaching the registered 0.60/0.40 thresholds; it made
   zero decisions. The Phase 30 selected model cannot trade under its own frozen
   policy on this window.
2. **Identity A has no demonstrated edge.** AUC interval includes 0.5, decisive
   accuracy is 50.12%, net P&L is −310 at 85%, and its Brier score is worse than
   the constant prior.
3. **No candidate clears the payout break-even.** Break-even win rate is
   `1/(1+payout)`: 58.82% at 70%, 54.05% at 85%, 51.28% at 95%. No candidate
   reaches 51.3%; B/D never trade, and always-UP only turns +5 at 95% on 38
   trades, which is not evidence.
4. **The deployed horizon differs from the training contract.** Prediction
   metrics use the training contract (open F+120 to close F+180); PAPER
   simulation uses the operating one-bar close-to-close contract. Both are
   reported; no claim combines them.

No winner is selected. Verdict remains `NO_DEMONSTRATED_EDGE`; genuine execution
remains `DISABLED`. Recommended next actions are listed in
`reports/model_eval_20261130/comparison_report.md`: collect more genuine data,
align training and deployed horizons, re-examine the inert frozen thresholds,
then consider feature work or retraining under a new pre-registered protocol.
