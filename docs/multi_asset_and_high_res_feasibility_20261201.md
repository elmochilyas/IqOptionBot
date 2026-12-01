# Multi-Asset & Higher-Resolution Data Feasibility Audit — 2026-12-01

Offline code & protocol audit of `src/iqoption_research/market_data/`, `src/iqoption_research/connectors/iqoption/`, and `src/iqoption_research/execution/`. No broker connection was opened and no live data was collected.

---

## 1. Workstream A — Multi-Asset Collection Feasibility

Proposed regular-market research assets: **EURUSD**, **GBPUSD**, **USDJPY**, **EURGBP**.

### 1.1 Asset-by-Asset Capability Matrix

| Asset | Regular/OTC | Registry (`market_data/instruments.py`) | Wire Allowlist (`protocol.py`) | Conflicting IDs Found Offline | Market Calendar (`sessions.py`) | Current Collection Status |
|---|---|---|---|---|---|---|
| **EURUSD** | Regular (`is_otc=False`) | Registered (`active_id=1`, `pip=0.0001`, `digits=5`) | Allowed (`SPOT_ALLOWED_ACTIVE_IDS = (1,)`) | None (`1` everywhere) | `EURUSD_FOREX_SCHEDULE` (Sun 17:00 – Fri 17:00 `America/New_York`, verified) | **READY** |
| **GBPUSD** | Regular (`is_otc=False`) | **Unregistered** | **Blocked** (not in `(1,)`) | `execution/instruments.py`: `2` vs `live_practice_transport.py`: `5` | Falls back to unverified schedule unless registered | **BLOCKED (unverified `active_id`)** |
| **USDJPY** | Regular (`is_otc=False`) | **Unregistered** | **Blocked** (not in `(1,)`) | `execution/instruments.py`: `3` vs `live_practice_transport.py`: `6` | Falls back to unverified schedule unless registered | **BLOCKED (unverified `active_id`)** |
| **EURGBP** | Regular (`is_otc=False`) | **Unregistered** | **Blocked** (not in `(1,)`) | `live_practice_transport.py`: `2` (conflicts with `execution/instruments.py` `GBPUSD=2`) | Falls back to unverified schedule unless registered | **BLOCKED (unverified `active_id`)** |

### 1.2 Infrastructure & Protocol Findings
- **Protocol generality**: `build_get_candles_frame` and `OutboundGetCandlesBody` (`protocol.py`) already parameterize over any positive integer `active_id` and `size`, and `WSConfig.spot_allowed_active_ids` is passed into `validate_spot_market_data_frame`. No WebSocket schema redesign is required once exact `active_id`s are verified.
- **Supported timeframes**: `SPOT_ALLOWED_TIMEFRAMES = (60, 300, 900)` (M1, M5, M15).
- **Timestamp semantics**: `candles.py` enforces integer epoch seconds for `from_ts` and `to_ts` (`to_ts - from_ts == size`) and nanosecond `at_ts` (optional).
- **Data provenance & rate limits**: `HistoricalCollectionCoordinator` records per-page SHA-256 receipts (`PROVENANCE_AUTHENTIC`), enforces `1 <= count <= 1000` per `get-candles` frame, and applies bounded pagination + backoff.
- **Storage & catalog compatibility**: `DatasetCatalog`, `parquet_storage.py`, and `ResearchDatasetManager` already key partitions and snapshots by `(symbol, timeframe)`.
- **Quote orientation**: `EURUSD`, `GBPUSD`, and `EURGBP` are `USD`-quote or cross pairs (`pip_size=0.0001`), whereas `USDJPY` is `USD`-base (`pip_size=0.01`, `digits=3`); cross-asset feature math must normalize `USDJPY` returns by negation (`-r_USDJPY`) when forming USD-factor or directional-agreement features.

### 1.3 Required Operator Verification Before Enabling GBPUSD / USDJPY / EURGBP
Because `execution/instruments.py` and `live_practice_transport.py` disagree on `active_id`s (`2`/`3` vs `5`/`6`/`2`), do **not** guess IDs offline:
1. Run an operator-authorized read-only discovery check against `get-initialization-data` / `actives` to record the exact broker `active_id`, ticker, `is_otc` status, and precision for regular `GBPUSD`, `USDJPY`, and `EURGBP`.
2. Register the verified `Instrument` entries in `src/iqoption_research/market_data/instruments.py` (with `is_otc=False` and verified `pip_size`/`digits`), add their verified Forex schedules to `src/iqoption_research/market_data/sessions.py`, and add their verified `active_id`s to `SPOT_ALLOWED_ACTIVE_IDS` in `protocol.py`.

---

## 2. Workstream F — Higher-Resolution Data Feasibility

| Capability | Offline Codebase Finding | Status |
|---|---|---|
| **Sub-minute candles (`1s`, `5s`, `10s`, `15s`, `30s`)** | `CandleSize` (`models/market.py`) defines `SEC_1..SEC_30`, and `candles.py` accepts them. However, `SPOT_ALLOWED_TIMEFRAMES = (60, 300, 900)` in `protocol.py` rejects sub-minute frames fail-closed. Historical lookback depth for `5s`/`15s`/`30s` on `get-candles` is unverified offline. | **Unverified / Allowlist-blocked** |
| **Multiple intraminute `candle-generated` updates** | `protocol.py` allowlists `subscribeMessage` for `candle-generated` (`size in (60, 300, 900)`). Streaming messages set `is_complete = to_ts * 1e9 <= server_time_ns` (`candles.py:374`) or `False` without server clock (`candles.py:376`). Update cadence/throttling is unverified offline. | **Unverified live cadence** |
| **Update & arrival timestamps** | `Candle.at_ts` stores server `at` in nanoseconds (`candles.py:346`). Local arrival timestamp is not stored in `Candle` itself (only in timing/shadow journals). | **Server `at_ts` supported** |
| **Genuine `bid` and `ask` fields** | `candles.py:359-364` parses optional `bid`/`ask`, **falling back to `bid = close`, `ask = close` when omitted**. Synthetic fallback (`bid == ask == close`) must never be treated as real spread information. | **Fallback-guarded** |
| **Broker `volume` semantics** | `candles.py:355` parses optional integer `volume`, which on IQ Option FX/OTC reflects broker quote-update (tick) count rather than centralized interbank traded volume. | **Tick-count proxy only** |

### 2.1 Operator-Controlled Read-Only Verification Procedure
1. **Offline spread check**: Inspect existing `EURUSD` M1 Parquet snapshots to measure how often `ask > bid` vs `bid == ask == close`.
2. **Bounded live/historical probe**: With operator authorization, run a single read-only 1-hour `get-candles` check (`15s` and `30s`) and a short (60s) `candle-generated` M1 observation to log whether genuine `bid`/`ask` and intraminute `at_ts` updates arrive before relaxing `SPOT_ALLOWED_TIMEFRAMES`.
