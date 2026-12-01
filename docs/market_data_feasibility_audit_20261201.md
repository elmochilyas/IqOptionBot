# Richer Market Data Feasibility Audit — 2026-12-01

Offline code & protocol audit of `src/iqoption_research/connectors/iqoption/` and `src/iqoption_research/market_data/`. No broker connection was opened.

## 1. Protocol & Connector Baseline

`src/iqoption_research/connectors/iqoption/protocol.py` enforces an allowlist of read-only WebSocket operations:
- Outgoing: `authenticate`, `heartbeat`, `get-candles`, `subscribeMessage`, `unsubscribeMessage`, `get-profile`, `get-balances`.
- Incoming: `candles` (`MSG_CANDLES`), `candle-generated` (`MSG_CANDLE_GENERATED`), `profile`, `balances`.

## 2. Source-by-Source Feasibility Matrix

| Source | Existing Implementation | Historical Availability | Live Availability | Timestamp Quality | Provenance & Limitations | Storage Requirements | Research Usefulness |
|---|---|---|---|---|---|---|---|
| **Tick-level price updates** | None. `protocol.py` only subscribes to `candle-generated` (bar-level), not tick streams. | Unavailable via `get-candles`. | Unverified; would require new WebSocket message schema & protocol allowlist audit. | Server `at_ts` (ns) on `candle-generated` only. | No tick sequence or quote-book provenance in current connector. | High (~10–50x M1 Parquet). | High for microstructure, but unestablished in current connector. |
| **Bid and ask prices** | `Candle` (`models/market.py`) has `bid` & `ask` fields; `candles.py:359-364` falls back to `close` when omitted by payload. | Often omitted in historical `get-candles` payloads (falls back to `bid = ask = close`). | Present on some `candle-generated` payloads, not guaranteed across all messages. | Candle boundary `from_ts`/`to_ts` (1s resolution). | When `bid == ask == close`, spread is synthetic/zero, not genuine BBO. | Zero extra (already in `Candle` schema). | Useful only if verified non-fallback (`ask > bid`). |
| **Spread observations** | Derived only (`ask - bid`); no dedicated spread stream. | Unavailable when `bid`/`ask` fall back to `close`. | Conditional on live `candle-generated` carrying genuine `bid`/`ask`. | Same as `candle-generated`. | Zero-spread fallback must never be treated as zero transaction cost. | Negligible (derived column). | Useful for liquidity/regime filtering once verified live. |
| **Intraminute price behavior** | `CandleSize` supports `SEC_1`, `SEC_5`, `SEC_10`, `SEC_15`, `SEC_30` (`models/market.py:16-20`). | `get-candles` accepts `size` in seconds; historical retention depth for sub-minute bars is unverified offline. | `subscribeMessage` (`candle-generated`) supports sub-minute sizes if broker emits them. | `from_ts`/`to_ts` (epoch seconds) + `at_ts` (ns). | Sub-minute bars may have sparse/missing intervals during low activity. | 2x–60x M1 Parquet (~1–30 MB/month per pair). | Medium-high for intra-bar path & H1 entry timing. |
| **Genuine vs synthetic volume** | `candles.py:355` parses optional integer `volume` (broker tick-count proxy). | Present on `get-candles` as tick count, not true interbank FX volume. | Present on `candle-generated` as tick count. | Candle boundary. | OTC FX has no centralized volume; reflects broker quote updates only. | Already stored in `Candle`. | Low-medium (activity proxy only). |
| **Synchronized correlated pairs** | `InstrumentRegistry` & `HistoricalCollectionCoordinator` support `symbol` parameterization, though current datasets focus on `EURUSD` (`active_id=1`). | Available via `get-candles` per active ID if symbol is registered in `instruments.py`. | Available via parallel `candle-generated` subscriptions (requires multi-active orchestration). | Requires strict `from_ts` alignment across pairs (`as_of_join`). | Asynchronous bar arrival or missing bars on one pair require strict outer-gap handling. | Linear in number of pairs (~1–2 MB/month/pair for M1). | High for cross-pair lead-lag / USD factor context. |
| **Higher-resolution historical data** | Same as sub-minute `CandleSize` (`SEC_5`, `SEC_15`, `SEC_30`) via `get-candles`. | Broker lookback depth for `5s`/`15s`/`30s` is unknown without an operator probe. | Same as live `candle-generated`. | Epoch seconds. | Potential broker pagination/rate-limit constraints for deep backfills. | 2x–12x M1 Parquet. | Medium (useful for H1/H5 volatility & path features). |
| **Scheduled economic event metadata** | None in connector or codebase. | Not provided by IQ Option WebSocket protocol. | Not provided by IQ Option WebSocket protocol. | N/A | Requires external audited calendar source with exact UTC release timestamps. | Tiny (<1 MB/year JSON/Parquet). | High for regime conditioning (high-impact news exclusion/conditioning). |

## 3. Proposed Operator-Controlled Verification Procedure

Because the development agent must not connect to the broker, any expansion should follow this safe operator-controlled sequence:
1. **Verify `bid`/`ask` authenticity** on existing `data/extended_collection/` Parquet/JSONL records offline (check fraction of rows where `ask > bid` vs `bid == ask == close`).
2. **Probe sub-minute (`15s` / `30s`) `get-candles` depth** via a bounded read-only operator CLI run for a single completed 1-hour window.
3. **Register a second major pair** (e.g. `GBPUSD` or `USDJPY`) only after verifying its regular-market schedule and active ID in `instruments.py`.
