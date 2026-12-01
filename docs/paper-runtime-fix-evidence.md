# Four-hour PAPER runtime fix — implementation evidence

Scope: local simulated / PAPER runtime only. No broker session was opened, no genuine order was placed, no account was switched, no deposit/withdrawal or HAUT/BAS interaction was performed, and no commit/reset/stash/merge/push was made. `IQDesktopPoC` was not touched.

## 1. Root cause of the original `03:21` halt

The original `session_1796008428` did **not** stop because of a stale market feed. The stale-feed event occurred later, at `2026-11-30T06:59:32.884507+00:00`.

The `03:21` kill-switch latch was reconstructed from source and timing as a local safety-verification staleness artifact:

1. `PaperTradingEngine.__init__` constructed `_last_verification_ts = datetime.now(UTC).timestamp()` for the built-in **local simulation** PAPER fixture.
2. The first non-HOLD/DIRECTIONAL proposal arrived roughly `432 s` later.
3. `BotController.process_candle()` in `OBSERVE_ONLY` mode passed wall-clock `time.time()` into the engine.
4. The pre-flight validator checked verification freshness before any wallet-conflict check.
5. `432 s > 30.0 s`, so the first directional proposal was rejected as `blocked_stale_verification` and tripped the operational-risk kill switch.

First halted record: `session_1796008428_journal.jsonl` record 7 at `2026-11-30T03:21:00.083043+00:00`; first directional proposal was `DOWN` / `PUT`. The exact original free-text halt reason was not persisted in the old journal or snapshot, so this is a source-backed reconstruction, not a retroactive claim of missing telemetry.

`practice_wallet_authority: CONFLICTING` remains telemetry only and is **not** proven to have caused the original latch.

## 2. Evidence-source separation

`AccountEvidenceSource` was added to `src/iqoption_research/execution/safety.py`:

- `LOCAL_SIMULATION` — explicitly constructed in-process PAPER fixture. Only this source may have its verification timestamp refreshed by the local PAPER path.
- `AUTHORITATIVE_BROKER` — evidence from the read-only broker transport. It is never refreshed, replaced, guessed, or fabricated locally.

Implementation details:

- `PaperTradingConfig.refresh_local_simulation_verification` defaults to `True`, but the refresh gate in `PaperTradingEngine.process_candle()` requires all three conditions: the flag is on, the current account state is the local fixture, and the evidence source is `LOCAL_SIMULATION`.
- `PaperTradingEngine.set_account_state()` no longer invents freshness. With no explicit server verification timestamp, the previous timestamp is left untouched and the validator fails closed on age.
- `PracticeAccountSafetyValidator.evaluate_pre_flight()` treats a missing verification timestamp as infinite age, so authoritative evidence without a server verification timestamp fails closed.
- `is_replay` / virtual candle time no longer fabricates authoritative freshness; all modes pass the engine's own verification timestamp into pre-flight.
- The `30.0 s` requirement, genuine wallet checks, `NO_DEMONSTRATED_EDGE`, abstention policy, model, 224 predictions/outcomes, and genuine execution `DISABLED` are unchanged.
- Preserved exact configuration: `candidate_h1_rf`, thresholds `[0.45, 0.55]`, `max_stake_per_trade: 200.0`, `max_daily_loss: 500.0`, `max_daily_drawdown_pct: 10.0`, and `max_consecutive_losses: 3.0`. No threshold or risk limit was changed.

## 3. Detailed, backward-compatible audit telemetry

Added fields flow through `EngineStepResult` → `BotController.record_inference()` → `JournalRecord` → `BotStatusSnapshot` → dashboard:

- `original_rejection_reason` — the original safety/risk text, not the compact operator classification.
- `verification_source` / `account_evidence_source`.
- `verification_age_seconds` / `safety_verification_age_seconds`.
- `risk_halt_reason` and `risk_halt_ts`.
- `safety_verdict`, `safety_block_reason`, `safety_permitted`.

`JournalRecord.from_dict()` and `BotStatusSnapshot.from_dict()` default these fields when absent, so historical journals are read without rewriting them.

`OperationalRiskManager` now carries `halt_reason` and `halt_ts`, serializes/restores both, stamps `trip_circuit_breaker()` with an explicit timestamp when supplied, and clears both only through authorized `reset_circuit_breaker()`. Watchdog recovery never calls a risk reset.

## 4. Feed recovery and cumulative reconnect telemetry

- `ReconnectTelemetry` in `ws_client.py` records requests, no-ops, attempts, successes, failures, exhaustions, completed-candle frames, forming-candle frames, and last result/reason. The same instance is shared with `AsyncIQOption` and exposed through sanitized diagnostics.
- `request_reconnect()` returns `True` only when a reconnect cycle actually starts; `False` is a truthfully recorded no-op. The facade counts only its own no-ops, so one request is never double counted.
- Only broker frames whose `to <= server_time_ns` increment `completed_candle_frames` and call `reset_reconnect_attempts()`. Continuing forming updates increment `forming_candle_frames` only and never replenish the recovery budget.
- Reconnect cycles remain bounded by the existing transport policy; exhaustion transitions the client to `FAILED` and the runtime to `RECONNECT_EXHAUSTED`.
- A watchdog stale/disconnect latch blocks PAPER decisions but no longer blocks observation itself. A genuine completed candle may refresh feed health, but no new PAPER signal/order/prediction is produced while the latch is active. The operator token is still required to clear the latch.
- A no-op reconnect request does not consume the single recovery opportunity for that latch; it is recorded and the latch remains blocked.
- No operator emergency stop is cleared by transport recovery, completed-candle recovery, watchdog reset, or session exhaustion.
- `ContinuousBotRuntime` deadlines and Stop remain effective: the existing max-runtime deadline and operator Stop are not extended or bypassed by reconnect recovery. Exhaustion terminates with the full `RECONNECT_EXHAUSTED` reason rather than a misleading stale-feed label.

## 5. Dashboard usability

`src/iqoption_research/desktop/execution_center_panel.py` now has:

- Fixed safety banner and fixed Start / Stop / Emergency Stop control strip outside the scrolled detail area.
- Scrolled detail area for all telemetry, including runtime state/duration, completed/forming counts, last message/completed candle, feed health, cumulative reconnect telemetry, risk breaker/original halt reason, PAPER orders/settlements, virtual balance/P&L, Desktop Shadow status/focus/rejection reasons, full termination reason, and final report/journal paths.
- Explicit note that **Reset Stop (Offline)** affects only the Offline PAPER demo and cannot clear a continuous runtime emergency stop.

## 6. Deterministic PAPER lifecycle regression

`tests/unit/bot/test_paper_lifecycle_and_safety_telemetry.py` covers, offline:

- completed candle → model directional decision → local simulated verification refresh → risk validation → PAPER order creation → expiration → outcome settlement → virtual balance update;
- persistent prediction and order journals;
- successful, unsuccessful, and tied outcomes;
- authoritative evidence fail-closed when no server verification timestamp is supplied;
- legacy journal compatibility;
- watchdog recovery does not clear an operator kill switch.

No real broker state is used in these tests.

## 7. Regression results

Focused suites executed on this workspace (Python 3.12.10, pytest 9.2.0):

```text
python -m pytest -q tests/unit/bot/test_continuous_paper_runtime_regressions.py tests/unit/bot/test_paper_lifecycle_and_safety_telemetry.py tests/integration/collection/test_live_observation_runtime.py
37 passed in 10.38s

python -m pytest -q tests/unit/bot tests/integration/collection/test_live_observation_runtime.py tests/unit/evaluation/test_engine.py
40 passed in 7.78s

python -m pytest -q tests/unit/connectors tests/integration/collection/test_sync.py tests/integration/collection/test_observation.py
519 passed in 29.81s

python -m pytest -q tests/unit/security tests/integration/collection/test_continuous_paper_authority_separation.py tests/e2e/test_execution_lifecycle_and_paper_bridge_e2e.py tests/e2e/test_modular_execution_e2e.py
136 passed in 33.29s

python -m pytest -q tests/unit/market_data/test_storage.py tests/unit/market_data/test_recovery.py tests/unit/market_data/test_recovery_phase44_crash_recovery.py tests/unit/market_data/test_recovery_phase44_retained_job_recovery.py tests/unit/market_data/test_regressions_phase44_snapshot_integrity_regressions.py tests/unit/observation/test_prediction_journal.py tests/unit/observation/test_sidecar_isolation.py
140 passed in 7.23s

python -m pytest -q tests/desktop/workstation tests/desktop/observation_center
170 passed, 1 skipped in 65.30s (0:01:05)

python -m py_compile src/iqoption_research/execution/engine.py src/iqoption_research/execution/safety.py src/iqoption_research/execution/risk.py src/iqoption_research/bot/controller.py src/iqoption_research/bot/journal.py src/iqoption_research/bot/monitor.py src/iqoption_research/bot/runtime.py src/iqoption_research/connectors/iqoption/client.py src/iqoption_research/connectors/iqoption/ws_client.py src/iqoption_research/desktop/execution_center_panel.py src/iqoption_research/desktop/continuous_paper.py tests/unit/bot/test_paper_lifecycle_and_safety_telemetry.py tests/unit/bot/test_continuous_paper_runtime_regressions.py tests/desktop/workstation/test_execution_center_panel.py tests/integration/collection/test_live_observation_runtime.py
(no output; succeeded)
```

Final full suite after the last controller/test fix:

```text
python -m pytest -q -m "not performance"
3202 passed, 6 deselected, 6 warnings in 435.41s (0:07:15)
```

The six warnings are pre-existing scikit-learn convergence/deprecation warnings and a `getpass` terminal echo warning; there were no failures or errors.

## 8. Corrected screenshots

Captured from the real Tk dashboard with discovery loaded and a deterministic **local UI fixture** (not broker evidence); no broker session was started:

- `docs/screenshots/execution_center_1280x720.png` — Tk client `1280x720`; captured window image `1296x759` including the Windows frame.
- `docs/screenshots/execution_center_1366x768.png` — Tk client `1366x768`; captured window image `1382x807` including the Windows frame.
- `docs/screenshots/execution_center_operator_1536x864.png` — fullscreen Tk client and screen `1536x864`; captured image `1536x864`.
- `docs/screenshots/execution_center_operator_1536x864_scrolled.png` — same operator-size view scrolled to the bottom; captured image `1536x864`.
- `docs/screenshots/continuous_paper_execution_center.png` and `docs/screenshots/continuous_paper_section.png` — refreshed from the corrected operator-size view.

Real display values reported by Tk: `screen 1536x864`, `winfo_fpixels('1i') = 96.094581`, `tk scaling = 1.334646962233169`. The captures show the fixed Start / Stop / Emergency Stop strip, genuine-execution-disabled banner, scrolled audit rows, full termination reason, final report/journal paths, and PARTIAL/BACKGROUND Desktop Shadow evidence. They are UI-layout evidence only.

## 9. Operator PAPER recovery steps

For a continuous runtime that latched because of stale feed or reconnect exhaustion:

1. Do **not** touch HAUT/BAS, deposits, withdrawals, account switching, or any genuine order control.
2. Read the dashboard's **Termination reason**, **Risk Breaker / Halt**, **Safety / Original Reason**, and **Reconnect Telemetry** rows. These are the authority for why the session stopped.
3. Use **Stop** if the runtime is still active. **Emergency Stop (Continuous)** is only for an operator kill and must remain latched until the operator deliberately decides otherwise.
4. Confirm the broker feed is genuinely delivering regular EURUSD M1 completed candles. Forming-only frames are insufficient and cannot clear the latch.
5. Restart Continuous PAPER with the same approved saved account/model selection and a fresh operator observation token. No credential is persisted by this path.
6. Verify `genuine broker execution = DISABLED`, `local paper execution = LOCAL_PAPER_ONLY`, and that any `CONFLICTING` wallet authority remains displayed as `CONFLICTING`. Never refresh, replace, or fabricate authoritative broker wallet evidence or its verification timestamp to force a check to pass; only the explicit local-simulation PAPER fixture may refresh its own verification time.
7. If reconnect telemetry reports `exhausted`, treat it as a transport/feed failure. Do not reset an emergency stop to force recovery.

Offline-only note: **Reset Stop (Offline)** belongs to `OfflineExecutionDemoController.reset_emergency_stop()`. It has no safe path into `ContinuousPaperSession` or `ContinuousBotRuntime` and must never be presented as a continuous-runtime reset.

## 10. Next-run instructions

- Launch only the existing workstation: `.venv\Scripts\python.exe -m iqoption_research.desktop.app`.
- Open **Execution Center → Continuous PAPER Bot**, refresh discovery if needed, select the approved saved account and `candidate_h1_rf`, and set an explicit duration.
- Start with a fresh, one-time, masked observation token. Do not paste the token into journals, logs, chats, or final reports.
- Keep genuine broker execution disabled. Do not activate HAUT/BAS interaction, l7ench integration, deposits, withdrawals, or a second CLI bot against the same account.
- Leave Desktop Shadow in its honest state. `BACKGROUND` with `PARTIAL` readiness is expected and must not be forced to `MATCH`.
- Preserve session artifacts under `data/bot_sessions/` and scientific sidecar evidence under `data/desktop_observation/`. Do not edit historical journals.
- After the run, read the final report/journal paths from the dashboard, then verify termination reason, reconnect telemetry, halt reason/timestamp, and feedback from the stable Execution Center rows.

## 11. Interpretation of `CONFLICTING`

`practice_wallet_authority: CONFLICTING` means the read-only account evidence contains conflicting wallet indicators. It is preserved as a warning and remains a separate safety gate. It does **not** mean the account was switched, does not authorize real execution, and is not proven to be the original `03:21` halt cause. The dashboard continues to show `CONFLICTING` and `genuine broker execution = DISABLED`.

## 12. Completed-candle gap latch in `session_1796032310`

### 12.1 Exact rejection mechanism

Authoritative session evidence: `data/bot_sessions/session_1796032310_summary.json`, `session_1796032310_journal.jsonl`, and terminal `latest_snapshot.json`. The session recorded 11 completed candles, 1,358 forming updates, 10 gaps, 10 rejected candles, 11 predictions, one PAPER order, one settlement, and P&L `-100`. The last accepted completed candle was `2026-11-30T10:02:00+00:00`; stale detection followed at `10:04:31.839851+00:00`, while the last broker message arrived at `10:14:58.009807+00:00`.

The exact rejection cause was isolated to the validator/continuity path:

- `validate_streaming_candle()` rejects `candle.from_ts > previous_candle.to_ts` with verdict `GAP_DISCONTINUITY`, reason `Gap discontinuity: previous to_ts=<anchor> expected from_ts=<anchor> got from_ts=<candidate>`.
- `MarketObservationAdapter._previous_candle` advances only on an accepted completed candle. A rejected candle does not move the anchor.
- One missing M1 bar therefore latches every later completed candle: each is rejected against the same old anchor. Forming frames are classified `INCOMPLETE` and never refresh health or advance the anchor.
- WebSocket reception, broker timestamp classification, OHLC/normalization, and provenance checks were verified not to be the latch source. The transport reconnect reported `last result: success`, but no new completed candle was accepted after it.

The per-candle free-text verdicts for the ten historical rejections were not persisted in `session_1796032310`; they cannot be proven individually from that evidence alone. The deterministic reproduction at `C:\Users\elmoc\AppData\Local\Temp\opencode\reproduce_candle_gap_latch.py` established the mechanism without changing validation: accepted `to_ts` values `[100, 160, 220]`, three forming frames, three later completed frames rejected as `gap_discontinuity` against `previous to_ts=220`, and an explicit verified resync restoring acceptance of the next completed bar.

### 12.2 Exact PAPER risk rejection

The single risk rejection in `session_1796032310_journal.jsonl` is record `5`:

- prediction timestamp `2026-11-30T09:56:59.922004+00:00`
- `trade_status: "blocked_risk"`
- exact reason: `"Cooldown active: 60.0s remaining."`

No threshold, abstention policy, model, risk limit, or historical journal was changed to obtain this classification.

### 12.3 Recovery design

The correction is separate from transport reconnection:

- `CandleRecoveryState` in `src/iqoption_research/observation/candle_recovery.py` owns an independent `120 s` deadline and a `3`-attempt budget. Forming frames never call `begin_gap()`, so they cannot replenish it. A repeated identical active gap does not consume another attempt.
- `ContinuousBotRuntime._fetch_verified_gap_candles()` uses only the authorized read-only `client.get_candles()` path. It validates symbol, M1 timeframe, completed state, `iqoption` provenance, identity provenance, timestamp span, OHLC, chronological order, duplicates, and interval completeness. Gaps larger than 999 bars are rejected without a request.
- `MarketObservationAdapter.restore_continuity()` installs verified completed candles as the anchor with `record_fresh_arrival=False`; backfill warms the causal feature buffer but never creates a fresh heartbeat, prediction, PAPER order, or retrospective journal row.
- When verified history is unavailable, the authorized `allow_fresh_warmup_after_gap` fallback resets and rewarmups only the feature buffer from the genuine rejected stream candle. PAPER permission remains blocked until the buffer is ready and a later genuine completed candle is accepted.
- Transport reconnect, subscription restoration, completed-candle recovery, feature-buffer readiness, and PAPER-decision permission are separate states. A successful reconnect alone never clears the recovery gate.
- `BotController.block_paper_decisions()` suppresses inference/PAPER proposals while allowing observation, causal buffer advancement, and settlement of pre-existing PAPER orders. It never touches the operator kill switch.
- `_after_accepted_completed_candle()` clears an authorized stale-feed latch and resumes PAPER only after a genuine completed candle, buffer readiness, no watchdog latch, and no operator terminal reason.
- Exhaustion terminates safely with `CANDLE_RECOVERY_EXHAUSTED`; it never clears an emergency stop. The original operator reason remains authoritative.

### 12.4 Structured diagnostics

Every rejected completed candle produces a credential-redacted diagnostic containing detection time, symbol, timeframe, candle `from_ts`/`to_ts`, expected `from_ts`, verdict, exact reason, missing interval, recovery stage, backfill result, and attempt count. These flow into `BotStatusSnapshot`, `latest_snapshot.json`, terminal snapshot overrides, and the dashboard diagnostics row. Historical journals are read with defaults and are never rewritten.

### 12.5 Graceful operator-stop classification

`ContinuousBotRuntime.run()` now distinguishes an expected socket closure after `OPERATOR_STOP`, `EMERGENCY_STOP`, `MAX_RUNTIME_REACHED`, or `CANCELLED` from a genuine unexpected failure. The expected closure:

- leaves the terminal state `STOPPED` with the operator/deadline reason;
- clears only the matching `WebSocket connection closed` error from the current `last_error` while preserving it in `error_history`;
- does not mark the session `ERROR` and does not synthesize a new failure reason.

Unexpected socket closure, feed errors, and authentication failures still fail closed as `ERROR`. This corrects the terminal mismatch in the supplied snapshot (`state: error` plus `termination_reason: OPERATOR_STOP`) without weakening genuine error handling.

### 12.6 Deterministic offline regressions

`tests/unit/bot/test_completed_candle_gap_recovery.py` adds ten offline cases covering:

- valid contiguous completed candles, one missing M1 bar, forming-only frames, and the exact `gap_discontinuity` latch;
- verified backfill continuity restoration with no retrospective prediction/order and persisted diagnostics;
- missing backfill → authorized fresh warmup, transport reconnect remaining insufficient, buffer-readiness-gated resume, and subsequent valid decisions;
- duplicate/out-of-order backfill sanitization with exact counters;
- invalid backfill exhaustion with unchanged attempt budget on repeats;
- independent deadline/same-gap budget behavior;
- emergency-stop preservation during exhaustion;
- expected operator-stop socket closure classified `STOPPED`;
- unexpected socket closure still classified `ERROR`;
- Desktop Shadow wrapper forwarding both decision permissions through the full verified-backfill recovery lifecycle.

Existing lifecycle regressions continue to cover PAPER order creation, settlement, virtual P&L, authoritative evidence fail-closed, and operator kill-switch preservation. No broker socket, genuine order, account switch, deposit/withdrawal, HAUT/BAS, l7ench integration, or model retraining was used.

### 12.7 Gap-fix regression results

```text
python -m py_compile src/iqoption_research/bot/runtime.py src/iqoption_research/bot/controller.py src/iqoption_research/bot/monitor.py src/iqoption_research/observation/candle_recovery.py src/iqoption_research/observation/adapter.py src/iqoption_research/execution/engine.py src/iqoption_research/desktop/execution_center_panel.py tests/unit/bot/test_completed_candle_gap_recovery.py
(no output; succeeded)

python -m pytest -q tests/unit/bot/test_completed_candle_gap_recovery.py tests/unit/bot/test_continuous_paper_runtime_regressions.py tests/unit/bot/test_paper_lifecycle_and_safety_telemetry.py tests/unit/features/test_parity.py tests/desktop/workstation/test_execution_center_panel.py
46 passed in 13.55s

python -m pytest -q tests/unit/bot tests/unit/observation tests/unit/connectors tests/unit/market_data tests/unit/models tests/unit/features/test_parity.py tests/integration/prospective_observation tests/desktop/workstation
1793 passed, 3 warnings in 150.22s (0:02:30)

python -m pytest -q -m "not performance"
3214 passed, 6 deselected, 6 warnings in 423.22s (0:07:03)

python -m ruff check src/iqoption_research/bot/runtime.py src/iqoption_research/bot/controller.py src/iqoption_research/bot/monitor.py src/iqoption_research/observation/adapter.py src/iqoption_research/observation/candle_recovery.py src/iqoption_research/execution/engine.py tests/unit/bot/test_completed_candle_gap_recovery.py
All checks passed!
```

The warnings are pre-existing scikit-learn convergence/deprecation warnings. Guardrails remain unchanged: `candidate_h1_rf`, thresholds `[0.45, 0.55]`, risk limits `200.0 / 500.0 / 10.0 / 3.0`, abstention policy, `NO_DEMONSTRATED_EDGE`, `IQDesktopPoC`, and genuine execution `DISABLED`.

## 13. Desktop Shadow wrapper decision-permission regression

### 13.1 Failed session evidence

Supervised session `session_1796036696` used `logistic_regression` with `authentic_trained` provenance, genuine EURUSD M1 observation, Desktop Shadow enabled, and local PAPER execution. Its final report and journal are preserved unchanged:

- 7 predictions and journal records, all `eligible_opened`, with no risk or safety rejections;
- 7 PAPER orders: 5 `simulated_settled` at `+85.0` each and 2 `simulated_open`;
- simulated P&L `425.0`, virtual balance `10425.0`, directional accuracy `71.43%`;
- terminal error: `ObservedPaperEngine.process_candle() got an unexpected keyword argument 'allow_decisions'`;
- verified gap recovery had already restored continuity (`verified_historical_backfill:1 bars`), but PAPER permission remained `BLOCKED`.

The failure happened only after the gap-recovery correction added the engine gate. No prediction, order, or settlement from that session was rewritten.

### 13.2 Exact interface mismatch

`PaperTradingEngine.process_candle(candle, *, now_ts=None, allow_decisions=True)` was compared with `ObservedPaperEngine.process_candle(candle, *, now_ts=None)`. The Desktop Shadow wrapper accepted only `now_ts`, so `BotController`'s blocked recovery path raised `TypeError` before the engine could warm the buffer or settle pre-existing PAPER orders.

`ObservedPaperEngine.process_candle()` now accepts the complete current PaperTradingEngine signature and forwards `allow_decisions` verbatim. It still calls the engine exactly once, returns the original `EngineStepResult` object, and retains passive sidecar recording. A `False` value is never replaced with `True` or ignored.

Audit result: `ObservedPaperEngine`/`wrap_paper_engine` were the only Desktop Shadow wrapper with a `process_candle` mismatch. `ModularExecutionEngine.process_candle()` belongs to a separate legacy interface and has no `allow_decisions` gate. `paper_engine_observer` is only a wrapper injection point; no protocol declares a narrower signature. The one affected test double (`_FakeEngine`) now mirrors the real signature. All other `process_candle` call sites use the permissive default or the controller's explicit `False` recovery call.

### 13.3 Regression coverage

`tests/unit/observation/test_sidecar_isolation.py` now proves:

- wrapper and engine signatures match exactly, including `allow_decisions=True`;
- both `True` and `False` are forwarded in order;
- the original result object is preserved and passive shadow recording still occurs.

`tests/unit/bot/test_completed_candle_gap_recovery.py` adds the full offline integration configuration: continuous PAPER runtime, Desktop Shadow wrapper enabled, genuine completed-candle observation, verified one-bar backfill, and candle-gap recovery. It proves:

- the blocked path warms/settles but emits no prediction or retrospective PAPER order;
- the passive sidecar row for a blocked step has `order_id: null` and `risk_status: NO_ACTIONABLE_DECISION`;
- a fresh completed candle after verified continuity restores PAPER permission;
- the next prospective candle creates one normal prediction and PAPER order, with a passive sidecar row carrying the new `order_id`.

A deterministic inference double with calibrated probability `0.62` leaves the `[0.45, 0.55]` thresholds and abstention policy untouched. No broker session, genuine order, model change, threshold change, or historical journal edit was used.

Wrapper/runtime/recovery/desktop regression result:

```text
python -m pytest -q tests/unit/observation/test_sidecar_isolation.py tests/unit/bot/test_continuous_paper_runtime_regressions.py tests/unit/bot/test_paper_lifecycle_and_safety_telemetry.py tests/unit/bot/test_completed_candle_gap_recovery.py tests/integration/model_training/test_desktop_shadow_runtime.py tests/desktop/workstation/test_execution_center_panel.py
49 passed in 25.28s
```

## 14. Complete settlement journal record (new fields)

One synthetic one-bar PAPER contract, produced by the current engine and
journal, settled at the exact target candle boundary. The scenario is a
documentation fixture (EURUSD, 85% local payout assumption, synthetic prices),
not a broker event. `expiry_ts`, `target_candle_to_ts`,
`settlement_candle_to_ts`, `settlement_observation_ts`, `simulated_entry_ts`,
`contract_timing_kind`, and `broker_quote_claimed` make the settlement
reconstructible without the historical wall clock.

```json
{
  "abstention_reason": null,
  "actual_future_close": null,
  "actual_future_return": null,
  "actual_future_ts": null,
  "broker_order_id": null,
  "broker_quote_claimed": false,
  "broker_status": "",
  "calibrated_prob_up": 0.62,
  "calibrated_probability": 0.62,
  "candle_close": 1.09083,
  "candle_from_ts": 1796039400,
  "candle_size_seconds": 60,
  "candle_to_ts": 1796039460,
  "confidence": 0.62,
  "contract_timing_kind": "candle_boundary",
  "direction": "UP",
  "entry_price": 1.09083,
  "execution_mode": "PAPER",
  "exit_price": 1.090885,
  "expiry_ts": 1796039520.0,
  "fees": 0.0,
  "horizon_bars": 1,
  "model_name": "logistic_regression",
  "model_provenance": "authentic_trained",
  "model_version": "1.0.0",
  "order_state": "simulated_settled",
  "outcome_status": "pending",
  "paper_order_id": "ord_029b7effa515",
  "payout_assumption": "payout_rate=0.8500; local research simulation; not a broker-verified quote or payout",
  "raw_probability": 0.62,
  "risk_state": "active",
  "session_id": "session_example",
  "settlement_candle_to_ts": 1796039520,
  "settlement_observation_ts": 1796039520.0,
  "settlement_outcome": "WIN",
  "settlement_pnl": 85.0,
  "settlement_price_source": "research_simulated_completed_candle_close",
  "settlement_status": "SETTLED",
  "simulated_entry_ts": 1796039460.0,
  "slippage": 0.0,
  "symbol": "EURUSD",
  "target_candle_to_ts": 1796039520,
  "trade_status": "eligible_opened",
  "uncertainty": 0.38
}
```

Fields omitted here only for readability are the pre-existing provenance and
verification columns, which are present in the record and unchanged. Legacy
records that predate the field load with `expiry_ts: null`; no historical file
is rewritten.

