# Consolidated Research Evidence — 2026-12-01

Offline research consolidation. `NO_DEMONSTRATED_EDGE`; genuine execution DISABLED.
All historical artifacts are preserved unchanged; non-compliant runs are classified
diagnostic-only.

## 1. Campaign inventory

| Suite | Trials | Snapshot | Outcome |
|---|---:|---|---|
| `suite_20261201_044139_18b11c5d` | 9 | merged (78,394) | diagnostic-only (provenance non-compliant) |
| `suite_20261201_045035_2d2ab3c1` | 15 | merged (78,394) | diagnostic-only (provenance non-compliant); ECE argument order fixed mid-stream |
| `suite_20261201_050338_1bffcf11` | 5 | 11,930 job snapshot | diagnostic-only (wrong snapshot; A5 duplicated A2) |
| `suite_20261201_051247_1bffcf11` | 4 | filtered (78,386) | compliant feature ablation |
| `suite_20261201_061045_39f01887` | 6 | filtered (78,386) | compliant H5 investigation |

## 2. Confirmed defects and corrections

1. **ECE argument order** — `evaluate_calibration(p_up, y_val)` and the pooled call
   passed (probabilities, labels) into `(y_true, y_prob)`. Corrected in
   `ml/walk_forward.py`; three known-answer tests in
   `tests/unit/ml/test_ece_argument_order.py` pass. ECE now varies 0.004–0.214.
2. **Provenance policy violation** — `ExperimentRunner.run_suite` loads the entire
   snapshot (`target_snap.load_candles()`) and builds its own partitions, so the
   first 24 trials included extended-live sessions. The runner does not consume the
   eligible-partition manifest. The compliant runs use
   `rds_eurusd_m1_dev_filtered_20261201`.
3. **92-candle discrepancy** — of 100 extended-live rows, 92 share timestamps with
   legacy catalog intervals (identical observations collapsed at build); 8 are
   extended-only (1795211460, 1795211520…1795211880). 78,394 − 8 = 78,386; the
   filtered snapshot is 100% `LEGACY_AUTHENTIC_COLLECTION` with 0 extended-live rows.
4. **Unsupported V1** — the Phase 42 runner selects features only from
   `CausalFeaturePipelineV2` presets; the V1 pipeline is not selectable. Reported as
   unavailable, never substituted.
5. **Cumulative presets** — `price_action_volatility_trend` exposes 24 features and
   `price_action_volatility_trend_temporal` 28, not the 12/7 in the desktop labels.
   These are cumulative schemas, not isolated group ablations.

## 3. Evidence gaps still open

- Exact per-fold timestamp boundaries and train/calibration/validation counts are not
  persisted in the historical aggregate summaries; only the new runs can supply them.
- The originally frozen 11,676-row reservation and the runner's own test partition are
  different objects; timestamp-level non-overlap has not been proven, only that the
  runner never fits on its test slice.
- Out-of-sample prediction series were not persisted by any run.
- Paired baseline statistics and time-series-aware intervals are not computed.
- Multi-timeframe (Phase 43) capability is under investigation.
- No statistical equivalence is claimed between configurations; the observed AUC
  spread (0.490–0.508) is described as noise, not equivalence.

## 4. Scientific state

Every compliant evaluation — H1 feature ablation and H5, calibrated and uncalibrated,
five model families and six baselines — shows AUC 0.490–0.508 and ~0.50 accuracy at
full coverage. No configuration demonstrates discrimination at either horizon.

## 6. Multi-timeframe capability (Phase 43/45 inventory)

- The Multi-Timeframe Engine (`market_data/timeframe_engine.py`) aggregates M1 into
  higher timeframes **by resampling**, with strict completeness (exactly tf/60
  contiguous constituents, no interpolation) and point-in-time `as_of_join`
  (`to_ts <= decision_ts`). It is causal; the UI "Verify" callback is weaker than its
  message (checks only the first HTF bar and never calls `as_of_join`).
- Native M5/M15 populations are used by **Phase 45** (`phase45/features.py`,
  `phase45/runner.py`), which already implements the exact three-arm comparison
  (`m1_only`, `m1_m5`, `m1_m5_m15`) at M1/H15 with native 300/900 data and
  persisted predictions (`data/phase45/predictions/p45_055…059`).
- **Already-measured result** (`reports/phase45/model_comparison_report.md`): adding
  native M5/M15 roughly doubled coverage (0.145 → 0.31) but *lowered* decisive
  accuracy (0.5205 → 0.4756); no Holm-adjusted comparison was significant. The
  multi-timeframe experiment is therefore already answered — no new run is justified.
- Phase 43's V3 presets have no M1+M5-only arm and use resampled (not native) HTF;
  its regime features are never fitted (defaults used), and `walk_forward_v3` fits
  regime thresholds on the first third of the whole series (not fold-safe). These are
  documented defects, not new leaks; Phase 45 results are unaffected by (B).

## 7. Stopping decision

Both horizons, all feature subsets, and native multi-timeframe context fail to show
developmental discrimination. Repetitive search stops. The only justified next step is
fresh, independently collected data (20,000–30,000 additional eligible candles) with a
pre-registered confirmatory reservation.