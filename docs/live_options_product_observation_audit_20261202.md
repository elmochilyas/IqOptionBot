# Live Options-Product (`EURUSD_OP`) Observation Scientific Audit

**Audit Date:** 2026-12-02 UTC  
**Repository:** `C:\Users\elmoc\Desktop\IqOptionBot` (`feat/operational-data-workspace`, HEAD `7776944`)  
**Evidence JSON:** [live_candle_obs_20261202_200700.json](file:///c:/Users/elmoc/Desktop/IqOptionBot/data/discovery_evidence/high_resolution/live_candle_obs_20261202_200700.json)  
**Recording Directory:** `data/live_observations/live_eurusd_op_60s_20261202_160700/`  
**Posture:** `NO_DEMONSTRATED_EDGE` | Genuine execution `DISABLED` | Execution authority `NONE`

---

## Executive Integrity Verdict

**PASS — Complete, lossless, uncorrupted 4-hour passive observation.**  
All `14,400` updates (`14,400` seconds from `2026-12-02T16:07:01.074992Z` to `2026-12-02T20:07:00.032759Z`) were persisted across `239` Parquet chunks (`part_0000.parquet`–`part_0238.parquet`), matching `checkpoint.json` and `live_candle_obs_20261202_200700.json` with `0` gaps, `0` duplicates, `0` reconnects, and `0` stream-identity mismatches.

---

## Task 1 — Recording Integrity & Cadence Analysis

| Metric | Reported (Evidence JSON) | Verified (Parquet + Checkpoint) |
|---|---:|---:|
| Instrument / Active ID / TF | `EURUSD_OP` / `1861` / `60s` | `EURUSD_OP` / `1861` / `60s` (`100%` match) |
| Status | `OBSERVATION_COMPLETE` | `OBSERVATION_COMPLETE` |
| Parquet Chunks | `239` | `239` (`part_0000`–`part_0238`, exact match) |
| Total / Persisted Updates | `14,400` / `14,400` | `14,400` rows, `sequence_index` `1..14,400` contiguous |
| Duplicate Payloads / `broker_at_ts_ns` | `0` suppressed | `0` exact duplicate payloads, `0` duplicate `broker_at_ts_ns` |
| Missing Minutes / Updates per Minute | `240` minutes (`60/min`) | `240` unique `broker_from_ts`, all `240` have **exactly `60`** updates (`!=60` count = `0`) |
| Reconnects / Dropped / Invalid Frames | `0` / `0` / `0` | `0` outages, `0` reconnects, `0` dropped/invalid |

### Cadence Mechanism: Broker Publication vs Client Throttling
Direct inspection of `observe_live_candle_updates` ([high_res_diagnostics.py](file:///c:/Users/elmoc/Desktop/IqOptionBot/src/iqoption_research/market_data/high_res_diagnostics.py#L956-L1065)) confirms **zero client-side throttling or sleep** in the receive loop; every incoming `candle-generated` message is parsed and queued immediately. Across the `14,399` inter-update intervals:
- `broker_at_ts_ns` advances by **exact `1.000s`** in `14,006/14,399` steps (`min = 0.989s`, `median = 1.000s`, `p95 = 1.000s`, `max = 1.011s`).
- `local_arrival_mono_ns` intervals have `min = 62.0ms`, `p5 = 907.0ms`, `median = 1000.0ms`, `p95 = 1093.0ms`, `max = 2204.0ms`.

Thus, the 1 Hz cadence reflects **broker publication cadence on the `candle-generated` (`size=60`) stream**, i.e., **1-second sampled candle snapshots**, NOT a complete sub-second tick stream.

### Investigation of the `238` Completed Updates Across `240` Minutes
All `240` minute buckets received their `:00` closing snapshot (`broker_at_ts_ns / 1e9 == broker_to_ts` in all `240` minutes). However, two minutes—`1796228580` (`16:23:00Z`) and `1796236320` (`18:32:00Z`)—were flagged `is_complete = False` on their `:00` row. In `observe_live_candle_updates` (line 1002), `is_complete` is evaluated via `t_ts * 1_000_000_000 <= ws.server_time_ns`; when the `:00` frame arrives slightly before the client's `server_time_ns` clock ticks past `t_ts`, `is_complete` evaluates to `False` despite the bar being at the exact minute boundary.

---

## Task 2 — Quote Intelligence (`EURUSD_OP`, `16:07–20:07 UTC`)

- **Authentic Broker Fields vs Fallbacks**: `14,400/14,400` (`100%`) rows contain authentic broker `bid` (`has_original_bid = True`) and `ask` (`has_original_ask = True`), with `14,400/14,400` (`100%`) classified `has_genuine_bid_ask = True` (zero parser fallbacks).
- **Spread Distribution**:
  - Positive spreads: `14,400/14,400` (`100%`) | Zero spreads: `0` | Crossed spreads (`ask < bid`): `0`.
  - Quantiles: `min = 0.000010` (`0.1` pip), `p10 = 0.000010`, `p25 = 0.000020`, `p50 = 0.000020`, `p75 = 0.000030`, `p90 = 0.000030`, `p99 = 0.000030`, `max = 0.000050`.
- **Close vs Midpoint**: `close == 0.5 * (bid + ask)` in **`14,400/14,400` (`100.0000%`)** of rows (`max |close - mid| = 2.22e-16`, IEEE-754 float precision). On `EURUSD_OP`, broker `close` is strictly the bid/ask midpoint.
- **Price-Change & Quote Staleness**:
  - `price_changed = True` in `8,368/14,400` (`58.11%`) updates (note: `price_changed` resets at each `broker_from_ts` minute boundary). Across all `14,399` transitions, `5,790` had identical `(bid, ask)` and `5,879` had identical `close`.
  - Quote staleness run lengths (consecutive 1s updates with unchanged `(bid, ask)`): `median = 1.0s`, `p90 = 3.0s`, `max = 18s`.
- **Intraminute Directional & Volatility Characteristics** (`240` minutes):
  - Minute direction (`close_last` vs `open_first`): `109` up, `119` down, `12` flat.
  - Minute high–low range: `mean = 0.000117`, `median = 0.000103`, `p95 = 0.000230`.
  - 1-second realized volatility per minute (`sqrt(sum(r_1s^2))`): `mean = 8.1629e-05`, `median = 7.6493e-05`, `p95 = 1.3291e-04`.
  - 1-second non-zero return sign-reversal rate: **`0.6110`** (`n = 8,368`), indicating strong 1-second bid-ask/midpoint micro-oscillation (mean-reversion at 1s scale).

---

## Task 3 — Comparison with Existing `EURUSD` Spot Recording

Comparing `live_eurusd_op_60s_20261202_160700` (`EURUSD_OP`, `16:07–20:07 UTC`) with `live_eurusd_60s_20261202_084530` (`EURUSD`, `08:45–10:02 UTC`, `OBSERVATION_FAILED`):

| Metric | `EURUSD_OP` (`16:07–20:07 UTC`) | `EURUSD` Spot (`08:45–10:02 UTC`) |
|---|---|---|
| Status / Rows / Chunks | `OBSERVATION_COMPLETE` / `14,400` / `239` | `OBSERVATION_FAILED` / `4,526` / `840` |
| Minutes / Updates per Minute | `240` / `60` in all `240` mins | `77` / `min=15`, `!=60` in `4` mins (outage) |
| Original Bid & Ask / Genuine Bid-Ask | `14,400/14,400` / `14,400/14,400` (`100%`) | `4,526/4,526` / `3,888/4,526` (`85.90%`) |
| Zero Spreads / Crossed Spreads | `0` / `0` | `638` (`14.10%`) / `0` |
| Spread Median / Max | `0.000020` / `0.000050` | `0.000010` / `0.000030` |
| `close == midpoint` | `14,400/14,400` (`100%`) | `4,526/4,526` (`100%`) |
| Price-Changed Flag / Staleness Median | `58.11%` / `1.0s` (`max 18s`) | `49.69%` / `2.0s` (`max 17s`) |
| Minute Range Mean / 1s RV Mean | `0.000117` / `8.1629e-05` | `0.000169` / `9.7817e-05` |
| 1s Sign-Reversal Rate | `0.6110` | `0.5316` |

**Explicit Limitation:** These two sessions cover **non-overlapping market hours** (`08:45–10:02 UTC` London morning vs `16:07–20:07 UTC` NY afternoon/close). Differences in spread, volatility, and reversal rate reflect both instrument differences and time-of-day regime differences; **no synchronized cross-instrument relationship can be inferred from these non-overlapping recordings.**

---

## Task 4 — Research Recommendations & Limitations

1. **Additional information beyond S5 candles**:
   - **1-second midpoint & quote-staleness dynamics** (5x finer than S5), **exact bid-ask spread width and spread-expansion bursts**, and **1-second sign-reversal / micro-oscillation intensity** (`0.611` reversal rate on `EURUSD_OP`).
   - Note that historical S5/M1 candles have `0` genuine bid/ask spreads, so spread-based features are **only** available from live recordings.
2. **Candidate causal features (and limitations)**:
   - *Spread & quote activity*: trailing 60s/300s mean/max spread, spread-change ratio, 1s quote-staleness fraction, 1s realized volatility (`sqrt(sum r_1s^2)`), and 1s reversal rate.
   - *Limitations*: Single-session (`4h`), 1 Hz broker-sampled (not full tick), and `is_complete` clock-skew artifact on `:00` boundaries (`2/240` minutes). Also, directional predictability remains unestablished (`NO_DEMONSTRATED_EDGE`).
3. **Value of simultaneous read-only recording**:
   - **Yes, justified for passive research only**: Simultaneous read-only recording of `EURUSD` (ID `1`) and `EURUSD_OP` (ID `1861`) over overlapping London/NY hours would directly test whether `EURUSD`–`EURUSD_OP` spread divergence or 1s lead-lag contains genuine dispersion or directional structure—whereas non-overlapping sessions cannot answer that question.
4. **Prioritized Next Steps**:
   - Keep `NO_DEMONSTRATED_EDGE`, genuine execution `DISABLED`, execution authority `NONE`.
   - Do **not** build new live-quote ML pipelines yet; prioritize the Milestone 8 prospective fresh-data collection for the two frozen dispersion references (`VOLATILITY 300s` and `MAGNITUDE_ABS 300s`) and, if live quote research continues, run a single **simultaneous** read-only `EURUSD` + `EURUSD_OP` passive observation session.
