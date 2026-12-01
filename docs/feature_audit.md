# Feature-Quality Audit (EURUSD M1)

Date: 2026-11-30. Evidence: `reports/prep_20261130/feature_audit.json` (66,443
non-warmup rows from the 66,464 verified candles).

## 1. Current schemas

- Base model schema (11): `return_1`, `log_return_1`, `intrabar_return`,
  `sma_ratio_5`, `sma_ratio_20`, `volatility_10`, `volatility_20`, `candle_range`,
  `body_to_range`, `upper_shadow_ratio`, `lower_shadow_ratio`.
- Optional volume extension (13): adds `log_volume`, `volume_ratio_10`.
- `CausalFeaturePipeline` also defines `sin_hour`/`cos_hour`, but the deployed
  artifacts do not include them.
- Quotes are unavailable: `bid == ask` on every row, so no spread feature is valid.

## 2. Per-feature audit

All features are computed from candles at or before F and are available at F close.
Scaling is a `StandardScaler` fitted on the training split only and persisted with
the bundle. Warmup rows are excluded; inside the pipeline, unavailable lookbacks
fall back to 0.0 (volume ratio falls back to 1.0).

| Feature | Formula | Information | Lookback | Zero share | Redundancy / stability |
| --- | --- | --- | ---: | ---: | --- |
| `return_1` | `close[F]/close[F-1]-1` | last-minute impulse | 2 | 5.2% | 0.99999 with log return; 0.993 with intrabar |
| `log_return_1` | `ln(close[F]/close[F-1])` | same impulse, log scale | 2 | 5.2% | duplicate of `return_1` |
| `intrabar_return` | `close[F]/open[F]-1` | current bar direction | 1 | 5.1% | 0.993 with 1-bar return |
| `sma_ratio_5` | `close/SMA5-1` | short trend deviation | 5 | 0.5% | correlated with 20-bar trend |
| `sma_ratio_20` | `close/SMA20-1` | medium trend deviation | 20 | 0.1% | slow regime exposure |
| `volatility_10` | std of 10 one-bar returns | short realized volatility | 11 | 0% | 0.875 with 20-bar volatility |
| `volatility_20` | std of 20 one-bar returns | medium realized volatility | 21 | 0% | 0.875 with 10-bar volatility |
| `candle_range` | `(high-low)/open` | bar activity | 1 | 0.4% | overlaps volatility and body |
| `body_to_range` | `|close-open|/(high-low)` | conviction | 1 | 5.1% | bounded [0,1]; ties at 0 |
| `upper_shadow_ratio` | `(high-max(o,c))/(high-low)` | rejection above | 1 | 20.1% | bounded; spike at 0 |
| `lower_shadow_ratio` | `(min(o,c)-low)/(high-low)` | rejection below | 1 | 19.9% | bounded; spike at 0 |
| `log_volume` | `ln(volume+1)` | broker-reported activity | 1 | 0.3% | units unverified |
| `volume_ratio_10` | `volume/mean(volume[-10:])` | relative activity | 10 | 0.3% | skewed (p99 2.64) |

Distribution notes: returns have near-zero means and standard deviation ≈9.5e-5;
volatility has a right tail (p99 ≈2.55e-4) and shifts with the trading regime.
Monthly means and standard deviations for September–November are in the JSON; they
show regime drift, so scalers must never be fitted across the test boundary.

## 3. Weaknesses

1. **Triple collinearity** — the three return features carry nearly identical
   information. Keeping all three inflates tree randomness and destabilizes linear
   coefficients without adding market information.
2. **Volatility duplication** — 10- and 20-bar realized volatility correlate at 0.875.
   One horizon plus a volatility ratio would be more informative.
3. **No trend context beyond 20 minutes** — the schema cannot represent 5-minute,
   15-minute or session-scale structure, which is where regime persistence would live.
4. **No session awareness in the model schema** — hour-of-day features exist in the
   pipeline but are absent from the deployed artifacts, despite EURUSD's strong
   London/New York activity pattern.
5. **Current-bar-only structure** — body and shadow ratios describe one noisy bar;
   there are no rolling aggregates of pressure or range position.
6. **Zero-fill semantics** — warmup exclusion is correct, but zero fallbacks inside
   the pipeline can look like genuine flat values if rows are used outside the
   dataset builder.
7. **Volume is not independently verified** — it is broker-reported with unknown
   units; it must not be treated as exchange volume or order flow.
8. **No executable quote data** — bid equals ask everywhere, so spread, slippage and
   quote-imbalance features are impossible with this dataset.
9. **Regime sensitivity** — fixed standardization over a drifting volatility
   distribution can make old coefficients stale; walk-forward refitting is required.

## 4. Causal feature candidates (research-justified, not yet added)

These are proposals for the next protocol, not changes to the frozen schema. Each is
computed only from completed candles at or before F.

| Candidate | Construction | Justification | Lookback |
| --- | --- | --- | ---: |
| Multi-timeframe trend | Resample M1 to 5m/15m without lookahead; use last completed bar's close vs SMA(5) and slope | Captures trend persistence invisible at 1 minute | 15–75 bars |
| Momentum | ROC(10) and RSI(14) on M1 closes | Bounded, complementary to raw returns | 10–15 |
| ATR-normalized range | ATR(14)/close | Volatility-scaled activity, comparable across regimes | 15 |
| Range position | `(close - rolling_low20)/(rolling_high20 - rolling_low20)` | Where price sits in its recent range | 20 |
| Volatility ratio | `volatility_5 / volatility_20` | Regime expansion/contraction | 21 |
| Volatility regime | Expanding-window quantile of trailing volatility | Regime label without future data | 60+ |
| Session context | `sin/cos` of UTC hour plus London/NY session flags | EURUSD activity is session-driven | 1 |
| Prior-day levels | Distance to previous completed day's high/low/close | Reference levels used by discretionary flow | 1 day |

Do not add all of them. The protocol requires an ablation: start from the 11-feature
baseline, add one group at a time (trend, momentum, volatility, structure, session),
and retain a group only if it improves out-of-sample calibration or discrimination
without degrading stability. Any feature that needs spread, order-book depth or
executable quotes is out of scope until such data is genuinely collected and verified.

## 5. Schema-consistency requirement

New datasets carry `feature_names` from the contract. Bundle loading already rejects a
scaler/model name mismatch; next-generation artifacts must additionally declare the
full ordered feature list and pass `assert_contract_compatible`. A model trained with a
different feature order or set must never be promoted.
