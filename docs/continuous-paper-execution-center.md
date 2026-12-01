# Continuous PAPER Bot — Execution Center integration

## What changed

- Added `src/iqoption_research/desktop/continuous_paper.py`: a thin, single-worker owner around the **existing** `ContinuousBotRuntime`. It performs safe dynamic discovery, strict validation, immutable cached telemetry, bounded stop handling, and final-report publication. It does not contain a second trading engine, broker connector, model loader, risk engine, or journal.
- Extended `RuntimeConfig` with `saved_account_id`; the existing `AuthenticationManager.login_saved(account_id=...)` is now called with the explicitly selected Vault account and the authenticated `session.account_id` is re-verified before broker connection.
- Extended `DesktopObservationService` ownership semantics in the runtime: a dashboard-injected service is borrowed (never started or stopped by the runtime); only a runtime-created service is owned and cleaned up.
- Extended `BotStatusSnapshot` / `BotController` telemetry with session ID, feature-buffer readiness, CALL/PUT/SKIP counts, risk rejections, and five independent authority statuses: authentication, read-only market permission, Practice wallet authority, local PAPER execution, and genuine broker execution.
- Added an explicit runtime opt-out from the default `require_practice_verification` gate for Continuous PAPER's authorized read-only observation only. Other runtime paths keep the unchanged default. Conflicting wallet evidence is preserved as `CONFLICTING` and Practice broker execution stays `BLOCKED`.
- Terminal runtime reports now update `latest_session.json` and `latest_snapshot.json`, so failed starts cannot leave pointers on an older clean replay session.
- Added an additive **Continuous PAPER Bot** section to the existing Execution Center. The existing offline PAPER controls, balances, order journal, and capability matrix are unchanged. The new section has its own balance label explicitly marked “separate from Offline PAPER balance above”.
- Added a cheap `ExecutionCenterPanel.busy()` and non-blocking `tick()` for Dashboard polling. `Dashboard.close()` now requests continuous shutdown and lets the 500 ms tick wait for final persistence; Tk never joins the worker thread.
- Added focused tests in `tests/desktop/workstation/test_continuous_paper.py` and extended `tests/desktop/workstation/test_execution_center_panel.py`.

## Final architecture

```text
Tk Execution Center (UI thread)
  ├─ cached account/model discovery (dashboard executor, off UI thread)
  ├─ masked one-time observation-token prompt (not persisted)
  ├─ immutable telemetry snapshot polling (500 ms)
  └─ Start / Stop / Emergency Stop / close → non-blocking commands
          │
          ▼
ContinuousPaperSession (one daemon worker per session)
  ├─ broker lease (one in-process supervised broker session)
  ├─ new asyncio loop inside worker thread
  └─ existing ContinuousBotRuntime
        ├─ saved Vault login with explicit account_id + session verification
        ├─ genuine AsyncIQOption client, dev_mock=False
        ├─ client.assert_read_only() (client-side protocol discipline)
        ├─ existing observation adapter / model loader / inference pipeline
        ├─ existing BotController + PaperTradingEngine + risk/settlement
        ├─ optional borrowed DesktopObservationService (read-only comparison)
        └─ persistent operational journal/summary under data/bot_sessions
```

Scientific sidecar evidence remains separate under `data/desktop_observation/`. Operational bot sessions remain under `data/bot_sessions/`. The runtime never writes snapshots, OCR text, credentials, or tokens into the operational journal.

Scientific disposition remains `NO_DEMONSTRATED_EDGE`; execution authority remains `NONE` for research bundles. Phase 48 exploratory bundles are excluded because their `p47_full_native` feature schema is incompatible with the streaming buffer and they explicitly declare `execution_authority="NONE"`.

## Compatible models discovered dynamically

Live discovery on this workspace found **11** verified, stream-compatible, authentic-provenance bundles (vault account label redacted):

- `data/phase13/candidate_models/candidate_h1_rf`
- `data/phase28/implementation-observation/model`
- `data/phase28/implementation-observation-v2/model`
- `data/phase28/operator-001/model`
- `data/phase29/implementation-001/model`
- `data/phase29/operator-20261118-090107/model`
- `data/phase29/review-001/model`
- `data/phase30/prospective-001/model`
- `data/phase30/study-001/models/logistic_regression`
- `data/phase30/study-001/models/majority_direction_prior`
- `data/phase30/study-001/models/random_forest`

Feature schemas are 11 or 13 causal streaming features. The `candidate_h1_rf` bundle joins the Phase 36 prospective evaluation report by manifest digest and displays `NO_DEMONSTRATED_EDGE · NONE · AWAITING_LABEL_COLLECTION · ProspectivePolicy/0.60/assumed-payout-0.85/v1`. Other bundles display `NO_DEMONSTRATED_EDGE` and their actual metadata (often “not declared” for instrument/timeframe/horizon); the session itself is strictly regular EURUSD / 60s M1.

Excluded: `data/ml_workspace/bundle` (missing provenance), Phase 48 exploratory bundles (incompatible schema and no execution authority), lab candidate bundles (different format), and any synthetic/unknown-provenance or quote-feature bundle.

## Test evidence

Focused new bridge/UI tests:

```text
.venv\Scripts\python.exe -m pytest tests/desktop/workstation/test_continuous_paper.py -q
10 passed in 0.76s

.venv\Scripts\python.exe -m pytest tests/desktop/workstation/test_execution_center_panel.py tests/desktop/workstation/test_continuous_paper.py -q
14 passed in 25.43s
```

Broader regression set:

```text
.venv\Scripts\python.exe -m pytest tests/desktop/workstation tests/unit/features/test_bot.py tests/integration/model_training/test_runtime.py tests/integration/model_training/test_desktop_shadow_runtime.py tests/integration/collection/test_live_observation_runtime.py tests/unit/observation -q
482 passed, 1 skipped in 154.37s (0:02:34)
```

Covered behaviours: duplicate Start rejection, three repeated Start/Stop cycles, explicit saved-account propagation and session binding, worker-failure telemetry, bounded unbounded-duration shutdown, emergency-stop latching, borrowed sidecar service ownership, OTC/Blitz/30s/incompatible-model rejection, duration parsing, dynamic discovery filtering, evaluation-verdict preservation, additive UI layout, `busy()` transitions, non-modal Tk failure handling, and Dashboard close waiting via bounded tick polling before final teardown.

Existing tests also cover SKIP/HOLD with no forced order (`tests/unit/observation/test_prediction_journal.py`), no broker trading frames from the read-only client (`tests/integration/collection/test_live_observation_runtime.py`), and genuine PAPER-only decision wrapping (`tests/integration/model_training/test_desktop_shadow_runtime.py`).

Full-suite verification was run in chunks to stay inside the shell timeout (the monolithic `pytest -q` launcher twice hit a harness shell-limit error):

```text
tests/unit -q
2269 passed, 3 warnings in 275.12s (0:04:35)

tests/integration/collection -q
268 passed in 203.24s (0:03:23)

tests/integration/model_training tests/integration/prospective_observation -q
179 passed, 3 warnings in 191.31s (0:03:11)

tests/desktop -q
244 passed in 141.80s (0:02:21)

tests/e2e -q
43 passed in 60.42s (0:01:00)

tests/scientific -q
161 passed in 26.49s

tests/performance -q
6 passed in 1121.16s (0:18:41)

Total chunked result: 3170 passed, no failures.
```

A single monolithic integration run had one load-sensitive failure:
`test_runtime_timeout_deadline_bounds_silent_stream` asserted `elapsed < 6.0` but measured `6.563 s` while 447 integration tests ran together with closed-stream logging errors. That exact test passed alone in `1.76 s`, and `tests/integration/collection` passed all 268 tests when run as its own chunk. No product assertion was changed or weakened.

## Dashboard screenshots

- `docs/screenshots/execution_center_1280x720.png` — corrected fixed-control/scrolled-detail layout at 1280×720.
- `docs/screenshots/execution_center_1366x768.png` — corrected fixed-control/scrolled-detail layout at 1366×768.
- `docs/screenshots/execution_center_operator_1536x864.png` — corrected layout at the operator's existing 1536×864 display configuration.
- `docs/screenshots/execution_center_operator_1536x864_scrolled.png` — same window scrolled to the bottom, showing full termination reason, final paths, and shadow rejection evidence while Start/Stop/Emergency Stop remain mounted.
- `docs/screenshots/continuous_paper_execution_center.png` and `docs/screenshots/continuous_paper_section.png` — refreshed from the corrected operator-size view.

Screenshots were captured from the real Tk dashboard with discovery loaded, a deterministic local UI fixture driving all audit labels, and no broker session started. They are UI-layout evidence, not broker or wallet evidence.

## Authority separation

Continuous PAPER keeps these permissions independent:

- **Authentication** proves the explicitly selected Vault account is authenticated in memory.
- **Read-only market permission** is enforced by `MarketObservationAdapter.assert_mode_permission()`, the operator's one-time observation marker, `AsyncIQOption.assert_read_only()`, and the outgoing protocol allowlist.
- **Practice wallet authority** remains a separate execution gate. Default runtime policy still requires verified Practice authority for broker execution. Continuous PAPER opts out only for authenticated read-only observation, matching the existing Market Collector path.
- **Local PAPER execution** uses the existing simulated engine, risk controls, and settlement only.
- **Genuine broker execution** remains `DISABLED` on this path.

Profile/balance conflicts are never relabelled DEMO or PRACTICE. The UI reports `CONFLICTING` (or `UNKNOWN`) wallet authority, keeps genuine broker execution `DISABLED`, and shows the complete termination reason. The read-only guarantee is enforced locally by strict outgoing frame allowlists and schema validation; IQ Option does not issue a separate broker-enforced read-only key.

## Startup / shutdown

1. Launch the workstation:

   ```powershell
   .\.venv\Scripts\python.exe -m iqoption_research.desktop.app
   ```

2. Open **Execution Center → Continuous PAPER Bot**.
3. Select an explicitly saved Windows Vault account and a verified compatible model. Use **Refresh Discovery** if the cached lists are stale.
4. Set duration to a positive number of seconds or `unbounded`.
5. Click **Start Continuous PAPER**. The UI prompts for a one-time, masked observation-authorization token. The token is held in memory only, is never written to disk/logs, and is not displayed.
6. Verify the separate status rows: Authentication, Read-only market permission, Practice wallet authority, Local PAPER execution, and Genuine broker execution. A conflicting wallet is shown as `CONFLICTING`; it does not become DEMO or PRACTICE, and genuine broker execution stays `DISABLED`.
7. Use **Stop** for graceful shutdown or **Emergency Stop (Continuous)** to latch the existing risk kill switch immediately. **Reset Stop (Offline)** affects only the Offline PAPER demo; it cannot clear a continuous runtime emergency stop.
8. Closing the dashboard window requests continuous shutdown. The window is destroyed only after the worker exits and the final report/journal are persisted.

Do not run the collector, scientific observation, Phase 48 campaign, or a second CLI bot against the same account while this session is active. The in-process broker lease and UI guards prevent overlapping dashboard-owned sessions; separate CLI processes are outside dashboard ownership and must be coordinated by the operator.

## Blockers / limitations

- No genuine live acceptance is claimed. A genuine run requires an explicit human observation token, available regular EURUSD M1 market data, successful saved-account authentication, and real inference from broker candles. These were not available during implementation, so no real-data start was performed.
- The current date is Sunday; regular FX market availability cannot be assumed. The runtime handles closed markets honestly through the existing observation watchdog and does not fabricate candles.
- An authenticated `ssid` has full broker-level account privileges. `assert_read_only()` is client-side protocol discipline, not a broker-issued read-only key.
- Cross-process broker-session exclusivity is not enforced by a global OS lock. In-process lease and dashboard busy checks prevent concurrent dashboard-owned broker sessions; external CLI processes remain an operator coordination responsibility.
- Phase 48 research bundles remain research-only with `NO_DEMONSTRATED_EDGE`; this integration does not elevate their authority.
