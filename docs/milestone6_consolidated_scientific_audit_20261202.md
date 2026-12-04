# Milestone 6 Consolidated Scientific Evidence Audit

**Audit Date:** 2026-12-02 UTC  
**Repository:** `C:\Users\elmoc\Desktop\IqOptionBot`  
**Branch:** `feat/operational-data-workspace`  
**HEAD:** `a0979ff` (clean working tree)  
**Dataset:** `hrds_eurusd_s5_20261202_141735_53629b0a` (`EURUSD` target, `EURUSD_OP` auxiliary)  
**Posture:** `NO_DEMONSTRATED_EDGE` | Genuine execution `DISABLED` | Execution authority `NONE`

---

## Executive Scientific Verdict

Across all eight completed Milestone 6 experiments on `hrds_eurusd_s5_20261202_141735_53629b0a` (`173,856` unique S5 candles across EURUSD and EURUSD_OP; `6,029` eligible H1 M1 decisions across `7` distinct eligible UTC dates; `R3 = 0`):

1. **Zero directional or binary-option edge was detected.** All five directional/event-conditioned classification experiments (`DIRECTIONAL 30s`, `300s`, `900s`; `EVENT_CONDITIONED VOL_EXPANSION`, `VOL_COMPRESSION`) produced out-of-sample ROC AUC near `0.50` (`0.4758–0.5193`), negative hypothetical expected value at `0.85` payout (`-0.0208` to `-0.1631` per signal), and non-significant Holm-adjusted p-values (`0.1661–1.0000`).
2. **Non-directional dispersion/volatility contains genuine, cross-fold-consistent structure, but its reported advantage is inflated by weak persistence baselines.**
   - `VOLATILITY 300s` (`HistGradientBoostingRegressor`: `R² = 0.6097`, `RMSE = 7.0673e-06`, `MAE = 4.6559e-06`; non-overlapping `R² = 0.5936`) beats both `historical_mean` (`-37.79%` RMSE) and `causal_persistence` (`-33.04%` RMSE, `-37.46%` MAE) consistently across all 3 folds (`R² = 0.5187, 0.6350, 0.6550`). However, `causal_persistence` only uses 60s realized volatility (`s5_realized_vol_60s`) rather than the 300s realized volatility (`s5_realized_vol_300s`) already available to the learned models.
   - `MAGNITUDE_ABS 300s` (`HistGradientBoostingRegressor`: `R² = 0.1249`, `RMSE = 1.3133e-04`, `MAE = 9.0023e-05`; non-overlapping `R² = 0.1106`) beats `historical_mean` modestly (`-6.64%` RMSE, `-5.97%` MAE) across all 3 folds (`R² = 0.0971, 0.1005, 0.1417`), but its apparent superiority over `causal_persistence` (`R² = -0.6393`) is an artifact of a unit/horizon mismatch in `causal_persistence` (using 60s 5-second-return std to predict 300s absolute log-return).
3. **The `INSUFFICIENT_DATA` verdict masks two materially different scientific outcomes** and three concrete methodology defects were uncovered in [predictive_research_matrix.py](file:///c:/Users/elmoc/Desktop/IqOptionBot/src/iqoption_research/ml/predictive_research_matrix.py):
   - **Calibration collapse** (`ProbabilityCalibrator` outputting a single constant probability across an entire fold in `DIRECTIONAL 900s` Fold 2 and `DIRECTIONAL 30s` Fold 0, plus zero purge between `X_fit` and `X_cal`).
   - **`NOV30_UNCOVERED` leakage in `DIRECTIONAL 30s`** (`_build_30s_s5_samples` evaluated through `2026-11-30 23:59:30Z`, whereas M1-based experiments stopped at `16:42:00Z`).
   - **Flawed row-stride non-overlapping check** (`::stride` on filtered `EVENT_CONDITIONED` subsets discards 60–69% of valid non-overlapping observations, and in `DIRECTIONAL 300s` shifts AUC from `0.4985` timestamp-non-overlapping to `0.5201` stride-5).

---

## Task 1 — Consolidated Experiment Summaries & Model Performance

### Overview of All Eight Experiments

| # | Comparison ID | Objective | Horizon | Condition | Eligible Obs | Eval Obs | Outcome Tier | Stopping Action |
|---|---|---|---:|---|---:|---:|---|---|
| 1 | `m6_volatility_300s_20261202_141929_f7a2d7f2` | `VOLATILITY` | 300s | `null` | 6,364 | 4,425 | `EXPLORATORY_SIGNAL` | `EXPLORATORY_NON_DIRECTIONAL_ONLY` |
| 2 | `m6_magnitude_abs_300s_20261202_142849_bf238555` | `MAGNITUDE_ABS` | 300s | `null` | 6,364 | 4,425 | `EXPLORATORY_SIGNAL` | `EXPLORATORY_NON_DIRECTIONAL_ONLY` |
| 3 | `m6_magnitude_signed_300s_20261202_143017_81dec864` | `MAGNITUDE_SIGNED` | 300s | `null` | 6,364 | 4,425 | `INSUFFICIENT_DATA` | `EXPLORATORY_NON_DIRECTIONAL_ONLY` |
| 4 | `m6_event_conditioned_300s_20261202_143152_54771ec2` | `EVENT_CONDITIONED` | 300s | `VOL_EXPANSION` | 6,253 | 696 | `INSUFFICIENT_DATA` | `COLLECT_MORE_DAYS_BEFORE_PROMOTION` |
| 5 | `m6_event_conditioned_300s_20261202_143320_d18d94e6` | `EVENT_CONDITIONED` | 300s | `VOL_COMPRESSION` | 6,253 | 1,144 | `INSUFFICIENT_DATA` | `COLLECT_MORE_DAYS_BEFORE_PROMOTION` |
| 6 | `m6_directional_300s_20261202_143505_314e4bd8` | `DIRECTIONAL` | 300s | `null` | 6,253 | 4,348 | `INSUFFICIENT_DATA` | `COLLECT_MORE_DAYS_BEFORE_PROMOTION` |
| 7 | `m6_directional_900s_20261202_143608_a53e3f0e` | `DIRECTIONAL` | 900s | `null` | 6,263 | 4,325 | `INSUFFICIENT_DATA` | `COLLECT_MORE_DAYS_BEFORE_PROMOTION` |
| 8 | `m6_directional_30s_20261202_143635_cdb93f35` | `DIRECTIONAL` | 30s | `null` | 13,180 | 9,208 | `INSUFFICIENT_DATA` | `COLLECT_MORE_DAYS_BEFORE_PROMOTION` |

All eight reports record `dataset_id = "hrds_eurusd_s5_20261202_141735_53629b0a"`, `target_symbol = "EURUSD"`, `include_op_s5 = true`, `n_folds = 3`, `seed = 42`, and `sufficiency = {eligible_m1_decisions: 6029, distinct_trading_days: 7, s5_candle_count: 86928, statistical_evaluation_ready: false}`.

---

### Regression Objectives (1–3)

*Note: Regression experiments did not persist per-observation Parquet files or per-fold metrics in `matrix_report.json`. Aggregate metrics below are from `matrix_report.json`; missing metrics (e.g., `sign_accuracy: null` for `VOLATILITY` and `MAGNITUDE_ABS`) are explicitly marked `N/A (null)`.*

#### 1. `VOLATILITY 300s` (`m6_volatility_300s_20261202_141929_f7a2d7f2`, OOS `n = 4,425`)

| Model | RMSE | MAE | R² | Sign Acc | ΔRMSE vs `causal_persistence` | ΔRMSE vs `historical_mean` |
|---|---:|---:|---:|---|---:|---:|
| `historical_mean` | `1.1361e-05` | `8.4709e-06` | `-0.0085` | `N/A (null)` | `+7.64%` | `0.00%` |
| `causal_persistence` | `1.0554e-05` | `7.4450e-06` | `0.1297` | `N/A (null)` | `0.00%` | `-7.10%` |
| `ridge` | `7.6427e-06` | `5.1711e-06` | `0.5436` | `N/A (null)` | `-27.59%` | `-32.73%` |
| `random_forest_regressor` | `7.5634e-06` | `4.9036e-06` | `0.5530` | `N/A (null)` | `-28.34%` | `-33.43%` |
| **`hist_gradient_boosting_regressor`** *(best)* | **`7.0673e-06`** | **`4.6559e-06`** | **`0.6097`** | `N/A (null)` | **`-33.04%`** | **`-37.79%`** |

#### 2. `MAGNITUDE_ABS 300s` (`m6_magnitude_abs_300s_20261202_142849_bf238555`, OOS `n = 4,425`)

| Model | RMSE | MAE | R² | Sign Acc | ΔRMSE vs `causal_persistence` | ΔRMSE vs `historical_mean` |
|---|---:|---:|---:|---|---:|---:|
| `historical_mean` | `1.4067e-04` | `9.5743e-05` | `-0.0040` | `N/A (null)` | `-21.74%` | `0.00%` |
| `causal_persistence` | `1.7975e-04` | `1.1879e-04` | `-0.6393` | `N/A (null)` | `0.00%` | `+27.78%` |
| `ridge` | `1.3649e-04` | `9.5545e-05` | `0.0548` | `N/A (null)` | `-24.07%` | `-2.97%` |
| `random_forest_regressor` | `1.3214e-04` | `9.0185e-05` | `0.1141` | `N/A (null)` | `-26.49%` | `-6.07%` |
| **`hist_gradient_boosting_regressor`** *(best)* | **`1.3133e-04`** | **`9.0023e-05`** | **`0.1249`** | `N/A (null)` | **`-26.94%`** | **`-6.64%`** |

#### 3. `MAGNITUDE_SIGNED 300s` (`m6_magnitude_signed_300s_20261202_143017_81dec864`, OOS `n = 4,425`)

| Model | RMSE | MAE | R² | Sign Acc | ΔRMSE vs `causal_persistence` | ΔRMSE vs `historical_mean` |
|---|---:|---:|---:|---:|---:|---:|
| `historical_mean` | `1.9609e-04` | `1.3680e-04` | `-0.0054` | `0.5119` | `+0.05%` | `0.00%` |
| **`causal_persistence` (`0.0`)** *(best)* | **`1.9599e-04`** | **`1.3676e-04`** | **`-0.0045`** | `0.4969` | `0.00%` | `-0.05%` |
| `ridge` | `2.0512e-04` | `1.4387e-04` | `-0.1002` | `0.5069` | `+4.66%` | `+4.61%` |
| `random_forest_regressor` | `2.0429e-04` | `1.4082e-04` | `-0.0913` | `0.4979` | `+4.24%` | `+4.19%` |
| `hist_gradient_boosting_regressor` | `2.0856e-04` | `1.4433e-04` | `-0.1374` | `0.5085` | `+6.41%` | `+6.36%` |

---

### Directional & Event-Conditioned Classification Objectives (4–8)

*Note: Aggregate metrics are from `matrix_report.json`. Overall accuracy, wins/losses, abstained counts, and per-fold breakdowns were extracted directly from the persisted `.parquet` files in each experiment's `predictions/` folder. Ties (`|diff| <= 1e-12`) were excluded prior to sample construction (`0` ties in persisted OOS rows).*

#### 4. `EVENT_CONDITIONED — VOL_EXPANSION 300s` (`m6_event_conditioned_300s_20261202_143152_54771ec2`, OOS `n = 696`: F0 `241`, F1 `243`, F2 `212`)

| Model | ROC AUC | Non-Ov AUC (stride 5) | Overall Acc | Log Loss | Brier | ECE | Acc / Abst | Cov | W / L | Decisive WR | Matched Base Acc | EV @0.85 | Holm p |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `majority_class` | `0.4645` | `0.4671` | `0.4928` | `0.6968` | `0.2518` | `0.0244` | `0 / 696` | `0.00%` | `0 / 0` | `0.00%` | `0.5474` | `0.0000` | `N/A` |
| `logistic_regression` | `0.4758` | `0.4663` | `0.4756` | `0.7036` | `0.2551` | `0.0676` | `252 / 444` | `36.21%` | `114 / 138` | `45.24%` | `0.5754` | `-0.1631` | `0.4355` |
| `random_forest` | `0.4768` | `0.4841` | `0.4842` | `0.6972` | `0.2520` | `0.0455` | `57 / 639` | `8.19%` | `30 / 27` | `52.63%` | `0.4737` | `-0.0263` | `0.4355` |
| `hist_gradient_boosting` | `0.4996` | `0.5025` | `0.5144` | `0.6958` | `0.2513` | `0.0103` | `97 / 599` | `13.94%` | `50 / 47` | `51.55%` | `0.4742` | `-0.0464` | `0.5488` |

Per-fold (Parquet): `hist_gradient_boosting` F0(`acc=90, auc=0.5361, wr=0.5111`), F1(`acc=7, auc=0.4959, wr=0.5714`), F2(`acc=0, auc=0.5826`). `logistic_regression` F0(`acc=124, auc=0.4645, wr=0.4194`), F1(`acc=74, auc=0.5454, wr=0.5000`), F2(`acc=54, auc=0.5125, wr=0.4630`).

#### 5. `EVENT_CONDITIONED — VOL_COMPRESSION 300s` (`m6_event_conditioned_300s_20261202_143320_d18d94e6`, OOS `n = 1,144`: F0 `409`, F1 `385`, F2 `350`)

| Model | ROC AUC | Non-Ov AUC (stride 5) | Overall Acc | Log Loss | Brier | ECE | Acc / Abst | Cov | W / L | Decisive WR | Matched Base Acc | EV @0.85 | Holm p |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `majority_class` | `0.4885` | `0.4861` | `0.4895` | `0.6947` | `0.2508` | `0.0279` | `0 / 1144` | `0.00%` | `0 / 0` | `0.00%` | `0.5070` | `0.0000` | `N/A` |
| `logistic_regression` | `0.5111` | `0.4762` | `0.5105` | `0.6956` | `0.2512` | `0.0305` | `376 / 768` | `32.87%` | `194 / 182` | `51.60%` | `0.5080` | `-0.0455` | `0.3014` |
| `random_forest` | `0.4960` | `0.4770` | `0.5000` | `0.6949` | `0.2509` | `0.0319` | `72 / 1072` | `6.29%` | `35 / 37` | `48.61%` | `0.5278` | `-0.1007` | `0.3014` |
| `hist_gradient_boosting` | `0.4945` | `0.4854` | `0.5044` | `0.6947` | `0.2508` | `0.0173` | `148 / 996` | `12.94%` | `78 / 70` | `52.70%` | `0.4662` | `-0.0250` | `0.3014` |

Per-fold (Parquet): `logistic_regression` F0(`acc=173, auc=0.5427, wr=0.5318`), F1(`acc=116, auc=0.5120, wr=0.4828`), F2(`acc=87, auc=0.5111, wr=0.5287`). `hist_gradient_boosting` F0(`acc=147, auc=0.5364, wr=0.5238`), F1(`acc=1, auc=0.4670, wr=1.0000`), F2(`acc=0, auc=0.5426`).

#### 6. `DIRECTIONAL 300s` (`m6_directional_300s_20261202_143505_314e4bd8`, OOS `n = 4,348`: F0 `1449`, F1 `1449`, F2 `1450`)

| Model | ROC AUC | Non-Ov AUC (stride 5) | Overall Acc | Log Loss | Brier | ECE | Acc / Abst | Cov | W / L | Decisive WR | Matched Base Acc | EV @0.85 | Holm p |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `majority_class` | `0.4896` | `0.4985` | `0.4984` | `0.6944` | `0.2506` | `0.0182` | `0 / 4348` | `0.00%` | `0 / 0` | `0.00%` | `0.5140` | `0.0000` | `N/A` |
| `logistic_regression` | `0.5087` | `0.5201` | `0.5011` | `0.6966` | `0.2517` | `0.0392` | `1424 / 2924` | `32.75%` | `723 / 701` | `50.77%` | `0.5197` | `-0.0607` | `0.1661` |
| `random_forest` | `0.5005` | `0.5162` | `0.5087` | `0.6943` | `0.2506` | `0.0188` | `245 / 4103` | `5.63%` | `117 / 128` | `47.76%` | `0.5224` | `-0.1165` | `0.1661` |
| `hist_gradient_boosting` | `0.4955` | `0.5094` | `0.5032` | `0.6953` | `0.2510` | `0.0172` | `473 / 3875` | `10.88%` | `241 / 232` | `50.95%` | `0.4884` | `-0.0574` | `0.1661` |

Per-fold (Parquet): `logistic_regression` F0(`acc=678, auc=0.4925, wr=0.4912`), F1(`acc=394, auc=0.5305, wr=0.5102`), F2(`acc=352, auc=0.5379, wr=0.5369`). `hist_gradient_boosting` F0(`acc=464, auc=0.4989, wr=0.5065`), F1(`acc=9, auc=0.5051, wr=0.6667`), F2(`acc=0, auc=0.5320`).

#### 7. `DIRECTIONAL 900s` (`m6_directional_900s_20261202_143608_a53e3f0e`, OOS `n = 4,325`: F0 `1441`, F1 `1441`, F2 `1443`)

| Model | ROC AUC | Non-Ov AUC (stride 15) | Overall Acc | Log Loss | Brier | ECE | Acc / Abst | Cov | W / L | Decisive WR | Matched Base Acc | EV @0.85 | Holm p |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `majority_class` | `0.4950` | `0.4654` | `0.5427` | `0.6914` | `0.2491` | `0.0132` | `1443 / 2882` | `33.36%` | `744 / 699` | `51.56%` | `0.5156` | `-0.0462` | `N/A` |
| `logistic_regression` | `0.4852` | `0.4681` | `0.5304` | `0.6948` | `0.2508` | `0.0205` | `2761 / 1564` | `63.84%` | `1437 / 1324` | `52.05%` | `0.5295` | `-0.0371` | `0.4890` |
| `random_forest` | `0.4936` | `0.4705` | `0.5304` | `0.6921` | `0.2495` | `0.0119` | `1793 / 2532` | `41.46%` | `949 / 844` | `52.93%` | `0.5304` | `-0.0208` | `0.4890` |
| `hist_gradient_boosting` | `0.4879` | `0.5036` | `0.5133` | `0.7135` | `0.2590` | `0.0510` | `2598 / 1727` | `60.07%` | `1309 / 1289` | `50.38%` | `0.5497` | `-0.0679` | `0.4890` |

Per-fold (Parquet): In **Fold 2 (`n = 1,443`)**, **all four models** output the identical constant probability `0.442709` (`acc = 1,443`, `auc = 0.5000`, `wr = 0.5156`) due to sigmoid calibration collapse. Outside Fold 2, F0/F1 AUCs are `<= 0.5042`.

#### 8. `DIRECTIONAL 30s` (`m6_directional_30s_20261202_143635_cdb93f35`, OOS `n = 9,208`: F0 `3069`, F1 `3069`, F2 `3070`)

| Model | ROC AUC | Non-Ov AUC (stride 1) | Overall Acc | Log Loss | Brier | ECE | Acc / Abst | Cov | W / L | Decisive WR | Matched Base Acc | EV @0.85 | Holm p |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `majority_class` | `0.5025` | `0.5025` | `0.5025` | `0.6932` | `0.2500` | `0.0051` | `0 / 9208` | `0.00%` | `0 / 0` | `0.00%` | `0.4987` | `0.0000` | `N/A` |
| `logistic_regression` | `0.5138` | `0.5138` | `0.5102` | `0.6935` | `0.2502` | `0.0133` | `852 / 8356` | `9.25%` | `448 / 404` | `52.58%` | `0.4988` | `-0.0272` | `1.0000` |
| `random_forest` | `0.5193` | `0.5193` | `0.5121` | `0.6932` | `0.2500` | `0.0147` | `1270 / 7938` | `13.79%` | `666 / 604` | `52.44%` | `0.5236` | `-0.0298` | `1.0000` |
| `hist_gradient_boosting` | `0.5097` | `0.5097` | `0.5079` | `0.6941` | `0.2504` | `0.0121` | `700 / 8508` | `7.60%` | `353 / 347` | `50.43%` | `0.5057` | `-0.0671` | `1.0000` |

Per-fold (Parquet): In **Fold 0 (`n = 3,069`)**, **all four models** output the identical constant probability `0.484198` (`acc = 0`, `auc = 0.5000`). In Fold 1, `random_forest` reached `auc = 0.5402` (`wr = 0.5699`, `acc = 458`) and `logistic_regression` reached `auc = 0.5360` (`wr = 0.5638`, `acc = 243`), but in Fold 2 both reverted to `auc = 0.5075 / 0.5010` (`wr = 0.4988 / 0.5107`).

---

## Task 2 — Diagnosis of the Six `INSUFFICIENT_DATA` Verdicts

In `_classify_outcome_and_stopping` ([predictive_research_matrix.py](file:///c:/Users/elmoc/Desktop/IqOptionBot/src/iqoption_research/ml/predictive_research_matrix.py#L616-L706)), because `statistical_evaluation_ready = false` (`7 < 10` distinct trading days), **any** classification experiment with `max(roc_auc) < 0.53` or `holm_p_vs_baseline > 0.05` and **any** regression experiment with `best_r2 <= 0.02` or `best_rmse >= base_rmse` is labeled `INSUFFICIENT_DATA`. This masks fundamentally different failure modes:

| Experiment | Failed Gates | Root Diagnosis |
|---|---|---|
| `MAGNITUDE_SIGNED 300s` | `best_r2 <= 0.02` (`-0.0913` best learned; `-0.0045` `causal_persistence`); `best_rmse >= base_rmse` (`2.0429e-04 >= 1.9609e-04`); `stat_ready=false` | **B (Poor predictive performance regardless of sample size).** Signed 300s returns are pure noise (`R² < 0`, sign accuracy `~50–51%`); more days will not fix this. |
| `EVENT_CONDITIONED VOL_EXPANSION 300s` | `roc_auc < 0.53` (max `0.4996`); `holm_p > 0.05` (`0.4355`); `EV < 0`; `accepted_signals` low (`57–252`); `fold_stability <= 0.333`; `stat_ready=false` | **B + C + D.** Random discrimination (`AUC <= 0.500`), negative EV, and excessive abstention (`8.2%–36.2%` coverage on `696` rows). |
| `EVENT_CONDITIONED VOL_COMPRESSION 300s` | `roc_auc < 0.53` (max `0.5111`); `holm_p > 0.05` (`0.3014`); `EV < 0`; `accepted_signals` low (`72–376`); `fold_stability <= 0.333`; `stat_ready=false` | **B + C + D.** Random discrimination (`non_ov_auc <= 0.4854`), negative EV, and high abstention. |
| `DIRECTIONAL 300s` | `roc_auc < 0.53` (max `0.5087`); `holm_p > 0.05` (`0.1661`); `EV < 0`; `fold_stability <= 0.333`; `stat_ready=false` | **B + D.** Near-50% AUC across `4,348` observations; `matched_baseline_accuracy` beats or ties models. |
| `DIRECTIONAL 900s` | `roc_auc < 0.53` (max `0.4936`); `holm_p > 0.05` (`0.4890`); `EV < 0`; `stat_ready=false` | **B + D + E.** Random discrimination (`AUC < 0.50`) compounded by **Fold 2 calibration collapse** (`1,443` forced constant DOWN predictions). |
| `DIRECTIONAL 30s` | `roc_auc < 0.53` (max `0.5193`); `holm_p > 0.05` (`1.0000`); `EV < 0`; `stat_ready=false` | **B + D + E.** Fold 1 showed brief noise/pocket (`AUC 0.5402`), Fold 0 suffered **calibration collapse** (`0` accepted), Fold 2 reverted to `0.5075`, and `NOV30_UNCOVERED` was included. |

**Conclusion:** None of the six `INSUFFICIENT_DATA` experiments are Category A (promising performance merely blocked by having 7 days instead of 10). All six fail on core out-of-sample discrimination/regression quality.

---

## Task 3 — Audit of the Two `EXPLORATORY_SIGNAL` Experiments & Baselines

### Verification of `VOLATILITY 300s` and `MAGNITUDE_ABS 300s`

Both `VOLATILITY 300s` and `MAGNITUDE_ABS 300s` pass the `EXPLORATORY_SIGNAL` gate (`best_r2 > 0.02` and `best_rmse < historical_mean_rmse` while `stat_ready = false`). Offline reproduction (`seed=42`, identical splits) confirms:

- **`VOLATILITY 300s`**:
  - `matrix_report.json` values (`HistGradientBoostingRegressor`: `R² = 0.6097`, `RMSE = 7.0673e-06`, `MAE = 4.6559e-06`; `-33.04%` RMSE and `-37.46%` MAE vs `causal_persistence`) are **verified**.
  - **Cross-fold consistency**: `HistGradientBoostingRegressor` beats both baselines in every fold: Fold 0 (`R² = 0.5187`), Fold 1 (`R² = 0.6350`), Fold 2 (`R² = 0.6550`), vs `causal_persistence` (`-0.0005`, `0.1426`, `0.2027`).
  - **Non-overlapping (`stride = 5`, `n = 885`)**: `HistGradientBoostingRegressor` `R² = 0.5936`, `RMSE = 7.2778e-06` (`95%` block-bootstrap CI `[5.916e-06, 8.807e-06]`; `ΔRMSE` vs `causal_persistence` `[+2.424e-06, +3.537e-06]`).

- **`MAGNITUDE_ABS 300s`**:
  - **Cross-fold consistency**: `HistGradientBoostingRegressor` beats `historical_mean` in every fold: Fold 0 (`R² = 0.0971`, `RMSE = 1.0880e-04`), Fold 1 (`R² = 0.1005`, `RMSE = 1.3049e-04`), Fold 2 (`R² = 0.1417`, `RMSE = 1.5125e-04`), vs `historical_mean` (`-0.0130`, `-0.0134`, `-0.0094`).
  - **Non-overlapping (`stride = 5`, `n = 885`)**: `HistGradientBoostingRegressor` `R² = 0.1106`, `RMSE = 1.1969e-04`, `MAE = 8.8251e-05` (vs `historical_mean` `R² = -0.0020`, `RMSE = 1.2705e-04`).

### Critical Baseline Audit ([predictive_research_matrix.py](file:///c:/Users/elmoc/Desktop/IqOptionBot/src/iqoption_research/ml/predictive_research_matrix.py#L211-L243))

1. **`VOLATILITY 300s` baseline mismatch**: Target is `np.std(fut_rets, ddof=0)` over **300s** (60 S5 bars). `causal_persistence` uses `s5_realized_vol_60s` (std over **60s**, 12 S5 bars). While the units match (per-5s-bar log-return std), a 60s window has 5x higher estimation variance than a 300s window—even though `s5_realized_vol_300s` is **already computed** in `S5_FEATURE_NAMES` ([intraminute_features.py](file:///c:/Users/elmoc/Desktop/IqOptionBot/src/iqoption_research/ml/intraminute_features.py#L29)) and given to `ridge`, `random_forest_regressor`, and `hist_gradient_boosting_regressor`. Trailing 300s realized volatility, EWMA, and HAR-style (60s + 300s + M1/session) volatility benchmarks are **justified and necessary** before claiming strong ML superiority over statistical persistence.
2. **`MAGNITUDE_ABS 300s` baseline defect**: Target is `|log(P_{t+300} / P_t)|` (`~1e-4` scale), whereas `causal_persistence` is `s5_realized_vol_60s` (`~1e-5` scale), causing `causal_persistence` to score `R² = -0.6393` (vastly worse than `historical_mean` `R² = -0.0040`). An appropriate causal baseline is trailing `|log(P_t / P_{t-300})|` or `sqrt(60) * s5_realized_vol_300s * sqrt(2/pi)` (or an AR/EWMA on lagged `|r_{300s}|`).
3. **`MAGNITUDE_SIGNED 300s` baseline**: `causal_persistence = 0.0` (random-walk zero-drift) is appropriate and beats all learned models (`R² = -0.0045` vs `-0.0913` to `-0.1374`).

---

## Task 4 — Critical Methodology Audit

Verified directly against [predictive_research_matrix.py](file:///c:/Users/elmoc/Desktop/IqOptionBot/src/iqoption_research/ml/predictive_research_matrix.py), [intraminute_features.py](file:///c:/Users/elmoc/Desktop/IqOptionBot/src/iqoption_research/ml/intraminute_features.py), and [high_res_dataset.py](file:///c:/Users/elmoc/Desktop/IqOptionBot/src/iqoption_research/research/high_res_dataset.py):

| # | Check | Status | Verified Finding |
|---|---|---|---|
| 1 | Feature availability & decision timestamps | **PASS (M1)** / **PASS (30s)** | M1+S5 features end at `m1.to_ts`; 30s features use 60 S5 bars `[f_ts - 300, f_ts)`. |
| 2 | Future target construction (30s, 300s, 900s) | **PASS** | 30s uses `s5(f_ts+25).close` vs `s5(f_ts-5).close`; 300s/900s use `m1(f_ts+H-60).close` or 60 future S5 bars `[f_ts, f_ts+300)`. |
| 3 | Horizon-dependent purge & embargo | **PASS (train/val)** | `purge = horizon_bars + 5` (10 bars = 11m gap for 300s; 20 bars for 900s; 6 bars = 3.5m for 30s). |
| 4 | Chronological train/cal/eval isolation | **DEFECT (High)** | Zero purge between `X_fit` (`[:cal_split]`) and `X_cal` (`[cal_split:]`), leaking overlapping horizon targets into calibration; `ProbabilityCalibrator` collapsed to a constant in `900s` Fold 2 and `30s` Fold 0. |
| 5 | Train-only scaling & event estimation | **PASS** | `StandardScaler` fit on `X_fit` (or `X_tr_raw` for regression); `STRONG_DIRECTIONAL` quantile uses `X_tr` only (and `VOL_EXPANSION`/`VOL_COMPRESSION` use fixed `1.5`/`0.7` thresholds). |
| 6 | Identical baseline & model eval timestamps | **PASS** | Both evaluated on identical `val_start:val_end` (and `ev_mask`) slices. |
| 7 | Overlapping prediction horizons | **DEFECT (Medium)** | Classification uses row-stride `::stride` instead of timestamp intervals (`ts - last >= H`). On `VOL_EXPANSION` (`ts_non_ov_n=445`, `AUC=0.5055`), `::5` keeps only `140` rows (`AUC=0.5025`); on `DIRECTIONAL 300s`, `::5` (`n=870`, `AUC=0.5201`) diverges from timestamp non-overlapping (`n=887`, `AUC=0.4985`). Regression omits non-overlapping metrics from `matrix_report.json`. |
| 8 | S5 & M1 instrument identity & provenance | **PASS** | `manifest.json` separates `EURUSD` (`86,928` S5, `6,452` M1) and `EURUSD_OP` (`86,928` S5), `s5_conflict_count = 0`. |
| 9 | Explicit tie handling | **PASS** | Classification drops `abs(diff) <= 1e-12` before indexing. |
| 10 | Absence of future info in event conditions | **PASS** | `VOL_EXPANSION` (`>= 1.5`) and `VOL_COMPRESSION` (`<= 0.7`) use causal `s5_range_expansion_ratio`. |
| 11 | Reservation protection across full windows | **PASS (M1)** / **DEFECT (30s)** | M1-based runs exclude `NOV30_UNCOVERED` and `R3`; **`DIRECTIONAL 30s` (`_build_30s_s5_samples`) does not filter `NOV30_UNCOVERED`**, evaluating `2,653` 30s rows across all of `2026-11-30 00:00:00Z–23:59:30Z` (vs `990` rows stopping at `16:42:00Z` in M1-based runs). `R3 = 0` in all runs. |
| 12 | Exclusion of `NOV30_UNCOVERED` & `R3` | **PARTIAL** | `R3` excluded (`0` candles); `NOV30_UNCOVERED` (`5,184` S5 candles) leaked into `DIRECTIONAL 30s`. |
| 13 | Sufficiency calculation on actual eval days/obs | **DEFECT (Low-Med)** | `matrix_report.json` copies `bundle.manifest.sufficiency` (`6,029` M1 decisions, `7` days) verbatim instead of actual evaluation counts/dates (`696` rows / `6` days for `VOL_EXPANSION`; `5` eval dates for `30s`). |
| 14 | Multiple-comparison scope | **DEFECT (Low-Med)** | Holm adjustment (`holm_p_vs_baseline`) is applied across the 3 candidate models *within* each single experiment, not across the 8-experiment matrix (24+ hypothesis tests). |

---

## Task 5 — Prediction Evidence Completeness

| Artifact / Field | Classification Experiments (4–8) | Regression Experiments (1–3) |
|---|---|---|
| Individual predictions | **Persisted** (`calibrated_prob_up` in `.parquet`) | **Missing** (no `.parquet` saved) |
| Actual labels / targets | **Persisted** (`y_true` in `.parquet`) | **Missing** |
| Decision timestamps | **Persisted** (`decision_ts` in `.parquet`) | **Missing** |
| Target timestamps | **Not persisted** (only implied by `horizon_bars`) | **Missing** |
| Fold identities | **Persisted** (`fold` in `.parquet`) | **Missing** |
| Baseline predictions | **Partial** (`baseline_direction` string in `.parquet`, no `majority_class` prob column) | **Missing** |
| Exact fold boundaries | **Persisted** (`matrix_report.json` & `.manifest.json`) | **Persisted** (`matrix_report.json` only) |
| Dataset fingerprints | **Persisted** (`snapshot_id` & `snapshot_sha256` in `.manifest.json`) | **Partial** (`dataset_id` only in `matrix_report.json`) |

**Recommendation:** Add `save_regression_predictions_parquet` in `_evaluate_regression_objective` (persisting `decision_ts`, `target_ts`, `y_true`, `y_pred`, `baseline_persistence`, `baseline_mean`, `fold`) and add `target_ts` to classification `.parquet` artifacts.

---

## Task 6 — Research Prioritization & Next Milestone

### Hypothesis Ranking

| Rank | Hypothesis | Classification | Rationale |
|---:|---|---|---|
| 1 | `VOLATILITY 300s` | **`RETAIN_WITH_STRONGER_BASELINES`** | Strong, cross-fold-consistent OOS R² (`0.5936` non-overlapping), but must be benchmarked against `s5_realized_vol_300s`, EWMA, and HAR-style baselines before claiming ML value-add. |
| 2 | `MAGNITUDE_ABS 300s` | **`RETAIN_WITH_STRONGER_BASELINES`** | Modest, cross-fold-consistent OOS R² (`0.1106` non-overlapping vs `historical_mean`), but `causal_persistence` is broken (`R² = -0.6393`) and must be replaced with matched-horizon/unit baselines. |
| 3 | `DIRECTIONAL 30s` | **`BLOCKED_METHODOLOGY_DEFECT`** | Includes `NOV30_UNCOVERED` S5 candles and suffers Fold 0 calibration collapse; brief Fold 1 AUC (`0.5402`) did not hold in Fold 2 (`0.5075`). |
| 4 | `DIRECTIONAL 900s` | **`BLOCKED_METHODOLOGY_DEFECT`** | Fold 2 calibration collapse (`1,443` constant DOWN bets), plus random F0/F1 AUC (`<= 0.5042`). |
| 5 | `DIRECTIONAL 300s` | **`STOP_NO_SUPPORT`** | Cleanest directional run (`4,348` OOS obs), yet timestamp non-overlapping AUC is `0.4985` and all EVs are negative (`-0.0574` to `-0.1165`). |
| 6 | `EVENT_CONDITIONED VOL_COMPRESSION 300s` | **`STOP_NO_SUPPORT`** | Timestamp non-overlapping AUC `0.4878`, negative EV (`-0.0250` to `-0.1007`), Holm `p = 0.3014`. |
| 7 | `EVENT_CONDITIONED VOL_EXPANSION 300s` | **`STOP_NO_SUPPORT`** | Timestamp non-overlapping AUC `0.5055`, negative EV (`-0.0263` to `-0.1631`), Holm `p = 0.4355`. |
| 8 | `MAGNITUDE_SIGNED 300s` | **`STOP_NO_SUPPORT`** | All learned models perform worse than zero-drift (`R² = -0.0913` to `-0.1374` vs `-0.0045`). |

### Next Milestone Recommendation

**Focus on `C` (Stronger causal statistical baselines) + `A` (Frozen forward validation of volatility and absolute magnitude on fresh data), NOT additional AI complexity.**

- Directional binary-option predictability on EURUSD spot/options S5+M1 OHLCV shows zero credible edge across 30s, 300s, and 900s, including when conditioned on volatility expansion/compression.
- Before attempting any combined volatility-conditioned directional architecture (`B`), establish whether `VOLATILITY 300s` and `MAGNITUDE_ABS 300s` beat **matched-horizon statistical baselines** (`s5_realized_vol_300s`, EWMA, HAR). If they do, validate them on **fresh out-of-sample days** (`>= 10` total independent trading days, keeping `R3` untouched).
- *If* a future combined volatility/directional experiment is ever run, stacking leakage must be prevented by generating volatility forecasts strictly **out-of-fold** (via purged chronological cross-fitting inside each training fold, with `>= horizon_bars + 5` purge before the downstream directional fit/calibration split) or from a **frozen prior-period volatility model**—never from in-sample or full-dataset volatility predictions.

---

## Task 7 — Prioritized Next Actions & Data Requirements

1. **Fix methodology & evidence persistence defects** (targeted patch, no criterion weakening):
   - Exclude `NOV30_UNCOVERED` explicitly in `_build_30s_s5_samples`.
   - Add `purge` gap between `X_fit` and `X_cal` and guard `ProbabilityCalibrator` against degenerate constant-output collapse.
   - Replace `::stride` with timestamp-interval non-overlapping selection (`ts - last_ts >= horizon_seconds`).
   - Persist per-observation `.parquet` predictions for regression objectives.
2. **Benchmark `VOLATILITY 300s` & `MAGNITUDE_ABS 300s` against stronger causal baselines** (`s5_realized_vol_300s`, EWMA, HAR, lagged `|r_{300s}|`).
3. **Minimum additional data**: Collect at least **3–5 additional distinct UTC trading days** of verified S5 + M1 data (`7 -> 10–12+` distinct days) to satisfy `statistical_evaluation_ready` (`>= 5,000` M1 decisions and `>= 10` days) while keeping `R3` untouched.
4. **Recommended next operator experiment**: After fixing the baselines and collecting `>= 3` additional days, run **`VOLATILITY 300s` with stronger causal baselines (`s5_realized_vol_300s`, EWMA, HAR)** on the expanded dataset.
