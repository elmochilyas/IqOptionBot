# PAPER fidelity corrections — `session_1796039257`

## Scope and authority

This document records local **PAPER simulation** corrections only. It does not describe, authorize, or claim genuine broker execution.

- Execution authority: `NONE`
- Local simulation: `LOCAL_PAPER_ONLY`
- Genuine broker execution: `DISABLED`
- Practice wallet authority: `CONFLICTING` where observed
- Research verdict: `NO_DEMONSTRATED_EDGE`

No broker session was opened, no genuine order was placed, no account was switched, no HAUT/BAS interaction was performed, no deposit or withdrawal occurred, no model was retrained, no threshold was tuned for signal frequency, no risk limit was weakened, and `IQDesktopPoC` was not touched. No commit, reset, stash, merge, or push was made. Historical files under `data/bot_sessions/` were not modified.

## Historical evidence baseline

Authoritative evidence is `data/bot_sessions/session_1796039257_summary.json` and its journal. The session recorded:

- runtime `3601.043 s`, terminated by `MAX_RUNTIME_REACHED`;
- 60 completed candles, 3,497 forming updates, 0 gaps, 0 invalid candles;
- 60 CALL / 0 PUT / 0 SKIP predictions;
- 31 correct, 25 incorrect, 3 ties, 1 pending;
- 14 PAPER trades: 8 wins, 6 losses;
- gross gains `$680`, gross losses `$600`, net `+$80`, final balance `$10080`;
- 46 risk rejections: 6 cooldown and 40 daily-loss halt.

The historical journal has `entry_price`, `exit_price`, and `settlement_pnl` as `null` on all 60 records; trade detail existed only in the summary. Those files remain byte-for-byte unchanged. New runs now persist the full lifecycle evidence directly in journal records and the final summary.

## Corrected settlement semantics

Decision wall-clock and simulated contract time are now separate:

- `decision_ts` is the real decision instant supplied to `process_candle()`.
- `simulated_entry_ts` is the completed candle boundary used for the research-simulation entry.
- Candle-horizon expiry is the exact target candle boundary, `simulated_entry_ts + horizon_bars * candle_size_seconds`.
- A one-bar candle contract settles only on the candle whose `to_ts` equals `target_candle_to_ts`.
- No later candle close may be substituted for a missing target candle.
- If no permitted target/quote evidence exists, the order stays `PENDING` / `UNRESOLVED_*` rather than being invented or borrowed.
- Explicit synthetic fixtures are permitted only in `is_replay=True` research runs; synthetic candles never authorize settlement in live PAPER observation paths or any path claiming broker-observed prices.
- Relative-duration contracts remain a separate path requiring an observed quote at the fractional expiry; they never reuse a candle close as a fallback.
- Entry and settlement prices are labeled `research_simulated_completed_candle_close`; `broker_quote_claimed` is `false`.
- `payout_assumption` explicitly states that `0.85` is a local research assumption, not a broker-verified quote or payout.

The three disputed historical settlements are retained as evidence of the old defect and were **not** rewritten:

| Order | Historical settlement candle | Correct target candle | Historical price | Target-candle price |
| --- | --- | --- | ---: | ---: |
| `ord_364db28faf5a` | 11:53 close | 11:52 | `1.09076` | `1.090885` |
| `ord_9c1fe65b72f9` | 11:57 close | 11:56 | `1.090815` | `1.0906` |
| `ord_f431771ced36` | 12:08 close | 12:07 | `1.090695` | `1.090935` |

The live path now passes explicit `now_ts=time.time()`; replay remains candle-time driven. Snapshot and summary serialization now carry `decision_ts`, `simulated_entry_ts`, `target_candle_to_ts`, `contract_timing_kind`, settlement candle/observation/price/outcome, timing deviation, unresolved detail, payout assumption, and quote-claim flag.

## Calibration and frozen-policy corrections

The legacy logistic artifact is identified with high confidence from probability reproduction and manifest match, because the historical loaded bundle path was not persisted. Its defective formula reproduces all 60 session probabilities:

```text
expit(1e-06 * raw_probability + 0.24942771486393434)
```

The unconstrained fit was slope `-0.5720425313864744`, intercept `0.24942771486393434`. The legacy implementation floored the slope without refitting the intercept. The corrected implementation constrains the optimizer and refits the intercept under that constraint; new fits are version `2.0`, while legacy artifacts deserialize as version `1.0`. The defective artifact remains frozen and identifiable; it was not repaired or replaced. Artifact-level slope degeneracy emits `DEGENERATE_CALIBRATION` and forces `HOLD`.

For the session's approximately `0.562036` calibrated probability, runtime defaults `0.55 / 0.45` produced CALL, while the verified Phase30 frozen policy `0.60 / 0.40` produces SKIP. Frozen thresholds are now bound to the verified manifest identity and checked against the embedded contract hash and confidence threshold. Conflicts fail closed with `FROZEN_THRESHOLD_CONFLICT`.

Persisted inference evidence now includes bundle path, manifest SHA-256, raw probability, calibrated probability, effective thresholds, threshold source, calibration version, and abstention reason.

## Risk and authority corrections

- Daily-loss policy remains `gross_realized`; it was not silently converted into a hard exposure cap.
- Halt timestamps are deterministic and preserved; the original halt reason is retained separately from compact operator classifications.
- Reserved stake is decremented on every simulated settlement path.
- Outstanding exposure includes reserved stake during proposal validation and is serialized with `reserved_open_stake`.
- The historical `risk_halt_ts: null` defect came from the settlement halt path omitting `_halt_ts`; new halt events stamp and persist it.
- The first historical daily-loss halt appeared at record 20 / 12:08 UTC with `$500`, then `$600`, while net P&L stayed positive. This is recorded as evidence of the old accounting behavior; historical files remain unchanged.
- Safety pre-flight wording is source-aware: a local PAPER fixture cannot claim a verified active practice account. `CONFLICTING` remains `CONFLICTING` and never becomes a pass.
- Cumulative reconnect telemetry now uses `reconnect_attempts_total`, not the resettable `reconnect_attempts`.
- Completed-candle recovery blocks decisions while allowing observation and settlement; verified backfill never creates retrospective predictions or orders.

A future hard-cap rule is **not implemented or enabled**. If separately approved, it would reject a proposal when `reserved_open_stake + proposed_stake` would exceed an explicit configured cap. The current policy remains realized-PnL based and must not be described as a hard exposure cap.

## Lifecycle evidence for new simulated orders

Every new PAPER order now carries a complete local lifecycle record: proposal, risk decision, safety verdict, decision timestamp, simulated entry, target candle, settlement candle/observation/price/outcome, P&L, balance, and unresolved detail when applicable. Controller reconciliation updates the original journal record when the exact target candle arrives rather than appending a speculative later settlement. Legacy journals are read with defaults and are never rewritten.

## Fidelity verdict

The corrected PAPER engine is internally consistent **as a labeled local simulation**. It is not validated against official IQ Option Demo behavior.

Official Demo contract terms are unavailable in this workspace. Payout `0.85`, one-bar expiry, quote/strike definition, tie handling, settlement timing, and execution latency remain local assumptions. There is no genuine broker order, quote, payout, strike, latency, tie, or settlement evidence. Therefore:

- PAPER results must not be presented as Demo results.
- No claim of official Demo equivalence is permitted.
- `NO_DEMONSTRATED_EDGE`, `execution_authority=NONE`, `practice_wallet_authority=CONFLICTING`, and routing `BLOCKED` remain in force.

See `docs/model_inventory_session_1796039257.md` for the verified artifact inventory and policy classification.

## Regression coverage

New offline regressions:

- `tests/unit/bot/test_paper_settlement_horizon_regression.py`
- `tests/unit/bot/test_risk_and_authority_regression.py`
- `tests/unit/models/test_calibration_constrained_fit_regression.py`
- `tests/unit/inference/test_frozen_policy_regression.py`
- `tests/integration/collection/test_paper_fidelity_runtime_integration.py`

The integration test drives `ContinuousBotRuntime`, genuine-shaped completed-candle fixtures, the Desktop Shadow `ObservedPaperEngine` wrapper, verified candle-gap recovery, calibrated inference, the PAPER engine, risk accounting, exact-candle settlement, and final journal/summary persistence. It also proves that `allow_decisions=False` still reaches the wrapped engine unchanged.

Focused result:

```text
python -m pytest tests/unit/bot/test_paper_settlement_horizon_regression.py tests/unit/bot/test_risk_and_authority_regression.py tests/unit/models/test_calibration_constrained_fit_regression.py tests/unit/inference/test_frozen_policy_regression.py tests/integration/collection/test_paper_fidelity_runtime_integration.py tests/integration/collection/test_continuous_paper_authority_separation.py -q --tb=short
23 passed in 0.50s
```

## Independent verification pass (second audit)

A separate read-only review of the working tree confirmed the corrections above
and closed the remaining gaps. No historical session file, model artifact,
threshold, or risk limit was modified.

### Verified existing corrections

- Historical settlement defect reproduced from the actual journal: three orders
  (`ord_364db28faf5a`, `ord_9c1fe65b72f9`, `ord_f431771ced36`) settled one candle
  past the intended target because the old expiry was `processing_wall_clock +
  60 s` and the engine used `candle.to_ts >= expiry_ts`.
- The corrected engine enters at `candle.to_ts`, expires at the exact target
  boundary, refuses later-candle substitution
  (`UNRESOLVED_NO_TARGET_CANDLE`), and keeps relative-duration contracts
  unresolved without an observed expiry quote (`UNRESOLVED_NO_EXPIRY_QUOTE`).
- The degenerate logistic artifact is identified by manifest
  `077bf5b0…5450`; slope `1e-06`, intercept `0.24942771486393434`; it reproduces
  all 60 recorded probabilities with zero error and is diagnosed
  `DEGENERATE_CALIBRATION`.
- Frozen Phase30 thresholds remain bound to the three registered manifest
  digests; an unregistered bundle resolves to `None` and keeps explicit runtime
  thresholds. Identity A (seven copies) and identity B (two copies) were
  independently re-verified by manifest digest.

### Additional corrections in this pass

- `JournalRecord.expiry_ts` is now persisted explicitly for new orders and
  settlements. Legacy journals load it as `None`; no historical file is
  rewritten.
- Snapshot/summary telemetry now exposes `gross_realized_loss`,
  `remaining_daily_loss_budget`, and `potential_total_gross_loss` alongside
  `reserved_open_stake` and `outstanding_open_exposure`.
- Cooldown rejections no longer print `0.0s remaining` for a genuine sub-100 ms
  remainder. The rejection threshold and cooldown duration are unchanged.
- The `expiry_ts` value is written on both create and settle paths, including
  the blocked (`allow_decisions=False`) settlement path.

### Reproducible audit artifacts

- `scripts/reproduce_paper_settlement_timing.py` →
  `reports/paper_settlement_timing_session_1796039257.{json,md}`. All 14
  settlements reconstruct exactly; 3 are disputed; corrected P&L is explicitly
  counterfactual.
- `scripts/audit_calibration_session_1796039257.py` →
  `reports/calibration_audit_session_1796039257.{json,md}`. Manifest match,
  probability reproduction error `0.0`, raw AUC `0.4503225806451613`, always-UP
  decisive accuracy `0.5536` on 56 resolved outcomes.
- `docs/paper_demo_fidelity_matrix.md` and
  `docs/model_evaluation_protocol.md`.

### Focused result in this pass

```text
python -m pytest -q tests/unit/bot/test_paper_settlement_horizon_regression.py tests/unit/bot/test_risk_and_authority_regression.py tests/unit/models/test_calibration_constrained_fit_regression.py tests/unit/inference/test_frozen_policy_regression.py tests/integration/collection/test_paper_fidelity_runtime_integration.py --tb=short
13 passed in 0.41s
```
