# PAPER-to-Demo fidelity matrix

Scope: **local PAPER simulation only**. No genuine broker session, order, quote,
payout, or settlement evidence exists in this workspace. Nothing in this matrix
authorizes execution. `NO_DEMONSTRATED_EDGE` and `genuine_broker_execution =
DISABLED` remain in force.

Status definitions:

- **Verified** — demonstrated by read-only local code/artifact/evidence in this
  repository. "Verified" here never means verified against IQ Option.
- **Locally assumed** — implemented as an explicit simulation choice with no
  supporting broker evidence.
- **Unverified** — required for Demo equivalence, but no evidence exists either
  way.
- **Incompatible** — the local design cannot represent the broker behavior
  without a different data source; it is not equivalent even in principle.

| # | Attribute | Status | Evidence in this workspace | Consequence for Demo claims |
| --- | --- | --- | --- | --- |
| 1 | Product identity (EURUSD binary) | Unverified | `execution/instruments.py` maps `EURUSD` → `REGULAR`, `active_id=1`, `ProductType.BINARY`; the session journal never records broker `active_id`, `type_id`, or instrument kind | The traded product identity is a local mapping, not a broker-confirmed contract |
| 2 | Regular EURUSD versus OTC | Verified (local separation only) | `instruments.py` keeps `EURUSD`, `EURUSD_OTC`, `EURUSD_OP` strictly separate and normalises aliases; `resolve_execution_instrument` rejects cross-family use | Local code cannot silently mix regular and OTC; the broker-side market of the observed feed is still unverified |
| 3 | Expiration convention | Locally assumed | `execution/engine.py` settles one-bar contracts at exactly `signal_candle.to_ts + 60`; `tests/unit/bot/test_paper_settlement_horizon_regression.py` proves it | IQ Option may use a different expiry anchoring, minimum duration, or server-side expiry |
| 4 | Entry quote source | Incompatible | PAPER entry price is the **completed decision candle close** (`research_simulated_completed_candle_close`), labelled `broker_quote_claimed=false`; there is no bid/ask or tick at order time | No spread, slippage, or quote-timing model exists; entry prices cannot reproduce Demo fills |
| 5 | Payout | Locally assumed | `PaperTradingConfig.payout_rate = 0.85`, carried into `payout_assumption` strings; no broker payout frame is captured | 85% is an assumption, not a Demo payout; P&L magnitudes are not Demo-equivalent |
| 6 | Tie handling | Locally assumed | `exit_price == entry_price` → `TIE`, P&L `0.0` ("Refunded") in `execution/engine.py` | Broker at-the-money rules (refund, loss, or extension) are unknown |
| 7 | Order latency | Unverified | PAPER orders open synchronously inside `process_candle` with no network round trip; no latency field is recorded | Real Demo latency and requote/rejection behavior are not modelled |
| 8 | Settlement convention | Locally assumed | Settlement uses the exact target candle close, `SETTLED` only when `candle.to_ts == target_candle_to_ts`; missing target → `UNRESOLVED_NO_TARGET_CANDLE`; relative-duration requires `observed_quote_at_expiry` → otherwise `UNRESOLVED_NO_EXPIRY_QUOTE` | No broker settlement event, strike, or expiry quote exists; local settlement is a research rule |
| 9 | Instrument/quote provenance of the observed feed | Unverified | Session snapshot records `data_source=live_observation`, `authentication_status=CONNECTED_READ_ONLY`, `read_only_market_permission=GRANTED`; candle provenance is `streaming` | Read-only permission does not prove the campaign, market, or quote type |
| 10 | Practice wallet authority | Verified as **CONFLICTING** | Session snapshot `practice_wallet_authority=CONFLICTING`; local PAPER cannot claim a verified active practice account (source-aware safety message) | Wallet authority must remain `CONFLICTING`; it must never be promoted to a pass |
| 11 | Genuine broker execution | Verified (local control) | `genuine_broker_execution=DISABLED`, `local_paper_execution=LOCAL_PAPER_ONLY`; `PaperAirGapViolationError` guards non-PAPER modes | No broker order can be created by this path |
| 12 | Historical result interpretation | Verified (evidence handling) | `reports/paper_settlement_timing_session_1796039257.json` reconstructs 3 disputed orders as **counterfactual** corrected P&L; historical files are unmodified | Counterfactual corrected results must never be reported as actual historical settlements |

## What can and cannot be claimed

**Can be claimed:** the local PAPER engine is internally consistent, air-gapped,
auditable, and explicit about its assumptions; exact-candle settlement and
unresolved-evidence handling are deterministic and regression-tested.

**Cannot be claimed:** that 85% payout, one-minute expiry, candle-close entry,
tie refunds, zero latency, or candle-close settlement reproduce official IQ
Option Demo behavior; that any PAPER result is a Demo result; or that the
observed read-only feed corresponds to the regular Demo EURUSD contract.

## Evidence that would upgrade these rows

Product identity and market kind from authenticated contract metadata; a Demo
payout quote at order time; a broker order acknowledgement with expiry and
strike; a broker settlement event; measured submit-to-ack latency; and a
documented at-the-money rule. Until then, rows 1, 4, 7, 8, and 9 remain
blockers for any Demo-equivalence claim.
