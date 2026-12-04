# High-Resolution Protocol & Target Alignment Audit — 2026-12-01 (Milestone 5A)

Offline audit of `models/market.py`, `connectors/iqoption/protocol.py`, `ws_client.py`, `client.py`, `market_data/candles.py`, `timing/blitz_audit.py`, and `data/discovery_evidence/probe_comparison_*.json`. No broker connection was opened.

---

## 1. High-Resolution Protocol Capabilities

| Component | Local Definition | Broker Support Status |
|---|---|---|
| **`CandleSize` (`models/market.py`)** | `SEC_1=1`, `SEC_5=5`, `SEC_10=10`, `SEC_15=15`, `SEC_30=30`, `MIN_1=60`..`MONTH_1` | Local enum only; enum membership does **not** prove broker historical retention or live emission. |
| **`get-candles` (`protocol.py`)** | `active_id > 0`, `size > 0`, `1 <= count <= 1000`, `to > 0` | Production `SPOT_ALLOWED_TIMEFRAMES = (60, 300, 900)`. Sub-minute (`1s, 5s, 10s, 15s, 30s`) requires scoped diagnostic probing (`count <= 20`). |
| **`candle-generated` (`protocol.py`, `client.py`)** | `subscribeMessage` / `unsubscribeMessage` with `routingFilters: {active_id, size}` | `stream_candles` + `ws.subscribe_candles` already handle arriving updates, `server_time_ns` completeness (`to_ts * 1e9 <= server_time_ns`), and queue drop telemetry. Update cadence within an incomplete M1 candle requires live operator observation. |
| **Candle Parser (`candles.py`)** | Parses `from`, `to` (`to - from == size`), `at` (ns), `volume` (tick-count proxy), `bid`, `ask` | **Fallback behavior**: `candles.py:361-364` sets `bid = close`, `ask = close` when omitted by payload. Fallback quotes must never be treated as genuine spread. |
| **Storage (`parquet_storage.py`)** | Stores `from_ts`, `to_ts`, `at_ts`, `OHLCV`, `bid`, `ask`, `is_complete` | Production `ResearchDatasetManager` enforces `candle_size_seconds == 60`. Diagnostic evidence is kept separate in `data/discovery_evidence/high_resolution/`. |

---

## 2. Prediction Target Alignment (`EURUSD` ID 1 vs `EURUSD_OP` ID 1861)

Empirical evidence from `probe_comparison_20261201_205747.json` and `probe_comparison_20261201_210001.json` + `timing/blitz_audit.py`:
- **Price-stream identity**: `EURUSD` (`active_id=1`) and `EURUSD_OP` (`active_id=1861`) share identical 60s boundaries (`from_ts`, `to_ts`) but had **0/20 exact OHLC matches** (`max_ohlc_abs_diff = 5e-6` to `1e-5`) and different tick-volume counts. Response envelopes omit `active_id` (`envelope_active_id: null`).
- **Options entry reference price**: **Unverified** whether options strike at order time uses Spot `1`, Options `1861`, bid, ask, mid, or delayed server index (`blitz_audit.py:71-80`).
- **Expiration reference price & boundaries**: **Unverified** whether settlement uses `1861` or `1` or exact expiration tick; Spot candle direction does **not** guarantee options settlement parity.
- **Tie / at-the-money settlement**: **Unverified** whether `expiration == strike` returns refund, loss, or partial (`blitz_audit.py:94-102`).
- **Resolution requirement**: Target-alignment and settlement rules remain unresolved until verified via non-order read-only observation of synchronized `1` and `1861` quotes and documented broker contract rules.
