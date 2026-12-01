# Prediction Contract Alignment

Date: 2026-11-30. Status: diagnosis complete; canonical contract defined additively.
Existing artifacts, the frozen Phase 30 contract and historical evidence are unchanged.

## 1. Exact mismatch

The controlled evaluation compared models whose labels were generated with a deferred
entry against a PAPER path that enters immediately.

| Stage | Code | Feature cutoff | Entry | Target | Hold |
| --- | --- | --- | --- | --- | --- |
| Training labels | `research/aligned_data.py::build_dataset` | close of F | open of F+120 | close of F+180 | 60 s |
| Training features | `research/features/pipeline.py` | close of F | — | — | 21-bar context |
| Dataset preparation | `aligned_data.py` segments, duplicates, 21-bar context | close of F | F+120 | F+180 | 60 s |
| Model manifest | bundle `target_contract` | F | F+120 | F+180 | 120 s deferral, 60 s hold |
| Calibration | `chronological_splits` (60/15/10/15 + purge) | F | F+120 | F+180 | 60 s |
| Inference policy | frozen `0.60 / 0.40` thresholds | F | — | — | — |
| PAPER proposal | `execution/engine.py::process_candle` | current candle close | current candle close | next candle close | 60 s |
| Settlement | `execution/engine.py` exact target candle | — | F | F+60 | 60 s |
| Journal | `expiry_ts` persisted per order | — | F | F+60 | 60 s |

The labels describe the move from F+120 open to F+180 close. The deployed PAPER path
describes the move from F close to F+60 close. Entry is two minutes early and the
outcome window is shifted two minutes earlier. Calibration and the frozen thresholds
were fitted on the wrong population, so the evaluated probabilities cannot be compared
with the PAPER settlements; the mismatch alone invalidates using either result as
evidence about the other.

## 2. Audit findings by component

- **Training label generator** — `target_times(delay=120)` returns `(F+120, F+180)`.
  `outcome_label` maps up/down/equal to `1/0/-1`. Ties are excluded from fitting,
  calibration and directional metrics.
- **Feature builder** — `CausalFeaturePipeline` is strictly backward-looking, requires
  21 bars for the deployed schema, and rejects incomplete candles. Features are
  available at F close; the Phase 30 live gate additionally required observation and
  commit within F+15.
- **Dataset preparation** — `build_dataset` processes contiguous segments, rejects
  rows without a complete 3-bar outcome window, and carries a 21-bar context. It does
  not bridge gaps and reports exclusions.
- **Model manifest** — each bundle declares the Phase 30 contract. Bundle loading
  already fails closed when scaler and model feature names disagree. It does not yet
  fail on a contract mismatch; the new `assert_contract_compatible` provides that
  check for next-generation artifacts.
- **Calibration pipeline** — fitted on the calibration split's F+180 labels. Because
  the PAPER path settles F+60, the calibrator's slope/intercept do not apply to the
  deployed horizon.
- **Inference policy** — a decisive CALL/PUT requires `p >= 0.60` or `p <= 0.40`;
  otherwise SKIP. No latency or arrival model is applied to the research probability.
- **PAPER proposal and settlement** — the engine opens at the completed decision
  candle close and settles only when the exact next candle boundary arrives. The
  settlement horizon was already correct; the model probabilities fed into it were
  not trained for that horizon.
- **Outcome journal** — records the target boundary and expiry, so future evaluations
  can verify horizon consistency per order rather than assuming it.

## 3. Canonical next-generation contract

`src/iqoption_research/research/next_bar.py` defines
`EURUSD_M1_NEXT_BAR_V1` (`CONTRACT`). It is additive and does not alter Phase 30.

| Element | Definition |
| --- | --- |
| Instrument | EURUSD, 60-second candles, non-OTC, complete only |
| Feature candle F | completed bar covering `[F-60, F)` |
| Observation timestamp | `F.to_ts` (the close of F) |
| Feature cutoff | close of F; the 21-bar window ends with F |
| Decision timestamp | close of F, zero assumed processing latency |
| Simulated entry boundary | close of F, at the F close price |
| Target boundary | close of F+60, the exact next completed candle |
| Label | `close[F+60] > close[F] -> 1`; `< -> 0`; `== -> -1` (tie) |
| Tie handling | refunded and excluded from directional fitting, calibration and metrics |
| Gap handling | reject the row; each contiguous segment is processed independently |
| Missing next candle | reject the row; never bridge a closure or collection gap |
| Context | 21 contiguous candles, no imputation |
| Latency assumption | 0 s research convention; not a claim about broker execution |
| Features | the 11-name `FEATURES` schema, all available at F close |

The dataset builder validates candle uniqueness, chronology, gap-free context and the
exact target boundary before emitting a label. The split planner purges the boundary
label and applies a one-bar embargo, then asserts that no partition's labels overlap
the next partition's feature window.

## 4. What this contract does and does not mean

- It makes training labels, calibration, inference and PAPER settlement refer to the
  same F -> F+60 move. This is the minimum condition for valid evaluation.
- It is a local candle-boundary research convention. It does **not** reproduce
  official IQ Option Demo execution, broker fill prices, latency, spread, slippage or
  payout mechanics. Results under it must never be described as Demo-equivalent.
- Existing Phase 30 artifacts remain frozen and are not reinterpreted under V1. They
  can only be evaluated under their declared F+120 -> F+180 contract.
- Any new bundle must declare `target_contract.version = EURUSD_M1_NEXT_BAR_V1`,
  `timeframe = 60`, `holding_seconds = 60` and the exact feature list. Loading or
  promoting a bundle with another contract must fail closed.
- The 3,559 rows already inspected in the controlled evaluation remain burned. They
  are not a holdout under either contract.

## 5. Migration rules for the next training run

1. Build labels with `build_next_bar_dataset`, never by reinterpreting old labels.
2. Fit scalers and calibrators inside the training/calibration partitions only.
3. Persist the contract signature, feature list, data fingerprint and split
   boundaries in the bundle metadata.
4. Call `assert_contract_compatible` before training, before PAPER promotion and
   before any evaluation.
5. Keep the existing thresholds. A contract fix is not permission to lower them.
6. Do not compare new metrics with Phase 30 metrics as if they shared a target.
