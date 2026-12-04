# Milestone 7 — Fresh-Data Frozen Validation Specification

**Scope:** Retained non-directional dispersion objectives (`VOLATILITY — 300s`, `MAGNITUDE_ABS — 300s`)  
**Posture:** `NO_DEMONSTRATED_EDGE` | Genuine execution `DISABLED` | Execution authority `NONE`  
**Reservation Rule:** Protected `R3` (`2026-12-15T00:00:00Z`–`2026-12-31T23:59:00Z`) and `NOV30_UNCOVERED` (`2026-11-30T16:48:00Z`–`2026-12-01T00:00:00Z`) remain strictly excluded.

---

## 1. Prerequisite Before Freezing

1. Run the corrected Milestone 7 comparisons for `VOLATILITY 300s` and `MAGNITUDE_ABS 300s` on `hrds_eurusd_s5_20261202_141735_53629b0a` (or expanded `R1+R2` development dataset with `>= 10` distinct UTC trading days).
2. Confirm that at least one fixed learned model (`ridge`, `random_forest_regressor`, or `hist_gradient_boosting_regressor`) achieves `READY_FOR_FROZEN_VALIDATION` (beats the strongest target-compatible causal benchmark on non-overlapping OOS RMSE with Holm-adjusted `p <= 0.05` and strictly positive paired block-bootstrap 95% CI lower bound).

## 2. Model & Benchmark Freeze Conditions

- **Training-data cutoff (`freeze_cutoff_ts`)**: Exact UTC end timestamp of the development dataset used to fit the frozen model (e.g., `max(to_ts)` of the `R1+R2` development bundle). No observation with `decision_ts <= freeze_cutoff_ts` may be used for forward evaluation.
- **Feature & target fingerprints**:
  - `dataset_id` and `manifest_sha256` of the training bundle.
  - Exact ordered feature list (`arm_c_names`, 69 features when `include_op_s5=True`) and SHA-256 hash of `feature_names` + `objective` + `horizon_seconds`.
  - Target definition hash (`VOLATILITY 300s`: `std(59 future S5 log-returns, ddof=0)`; `MAGNITUDE_ABS 300s`: `|log(P_{t+300} / P_t)|`).
- **Fixed model & benchmark parameters**:
  - `StandardScaler` fit strictly on `<= freeze_cutoff_ts` training data and frozen.
  - Learned model weights frozen (`ridge(alpha=10.0)`, `random_forest_regressor(n_estimators=100, max_depth=6, seed=42)`, `hist_gradient_boosting_regressor(max_depth=3, max_iter=100, seed=42)`).
  - Frozen causal benchmark parameters: `trailing_vol_300s`, `ewma_vol_300s(lambda=0.94)`, `har_vol_300s` (frozen OLS weights fit `<= freeze_cutoff_ts`), `trailing_abs_ret_300s`, `rolling_mean_abs_ret_300s`, `ewma_abs_ret_300s(alpha=0.15)`, `vol_implied_abs_ret_300s`, and frozen `historical_mean`.

## 3. Fresh Forward Evaluation Protocol

- **Strict forward window**: Evaluate only on newly collected `R2` (post-cutoff, pre-`R3`) observations whose **complete** `[feature_start, target_end]` window (`[f_ts - 900, f_ts + 300]`) lies strictly after `freeze_cutoff_ts` and strictly before `R3_START` (`2026-12-15T00:00:00Z`).
- **No retraining**: Models and scalers are evaluated incrementally without refitting or tuning on forward data.
- **Timestamp deduplication**: Deduplicate on `(dataset_id, decision_ts)` prior to scoring and enforce deterministic timestamp-interval non-overlapping selection (`ts - last_ts >= 300s`).
- **Full prediction evidence persistence**: Persist every forward prediction via `save_regression_predictions_parquet` (`decision_ts`, `target_start_ts`, `target_end_ts`, `y_true`, `y_pred`, `baseline_historical_mean`, `baseline_strongest_causal`, SHA-256 manifest).

## 4. Minimum Evidence & Statistical Stopping Criteria

- **Minimum forward sample**: At least **10 distinct UTC trading days** and **>= 1,000 non-overlapping 300s observations** (`>= 5,000` M1-stepped decisions) strictly after `freeze_cutoff_ts`.
- **Stopping / pass criteria** (evaluated on non-overlapping forward observations):
  - **PASS (Validated Dispersion Model — Non-Executable)**: Frozen learned model beats the strongest frozen causal benchmark on non-overlapping RMSE with `non_overlapping_r2 > 0.02`, paired block-bootstrap 95% CI lower bound `> 0`, and Holm-adjusted `p <= 0.05`.
  - **STOP (`NO_INCREMENTAL_IMPROVEMENT`)**: Frozen learned model fails to beat the strongest frozen causal benchmark or Holm-adjusted `p > 0.05`. Do not retrain or tune on the failed forward period.
- **Authority**: Existing development observations (`hrds_eurusd_s5_20261202_141735_53629b0a`) do **not** constitute independent confirmation. Passing frozen dispersion validation grants **zero** order-execution authority.
