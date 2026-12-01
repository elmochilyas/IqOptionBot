# Windows research dashboard

Double-click `Start-ResearchDashboard.cmd` in the repository. It uses the existing
`.venv\Scripts\pythonw.exe`; no server, browser, frontend build or broker connection
starts with the dashboard. Python 3.12 with Tkinter and the repository dependencies
is required. If dependencies need refreshing, use `.venv\Scripts\python.exe -m pip
install -e .[dev]`. `tzdata` supplies IANA timezone rules on Windows.

The default study is `data/phase38/pilot_study_spec.json`. Both existing registration
anchors must be present and valid. The dashboard never registers or edits a study.
It reads the frozen model at `data/phase13/candidate_models/candidate_h1_rf` and
evidence in `data/phase34/operator_supervised_live`, including each local journal.

## Observe one session

1. Open the dashboard and inspect the model preflight, study identity, upcoming
   registered slots, session audit, and actual wallet classification.
2. During an unattempted eligible slot, click **Start Observation** once. This is
   authorization for exactly one foreground, read-only session. A visible console
   opens. Keep supervising it; provide credentials there if prompted.
3. Wait for completion or click **Stop / Cancel**. The dashboard refreshes local
   evidence and authentic labels automatically, including actual observed, eligible,
   rejected and uncommitted counts. A nonzero exit remains visible above the report.

The session keeps the existing five-observation/300-second caps and interactive
terminal requirement. It uses regular EURUSD only. A conservative guard requires
300 seconds remaining in the original slot both before dispatch and after login;
a slow login can therefore cause refusal. Calendar eligibility is not a broker
availability probe. There is no automatic launch, session retry, OTC substitution,
wallet switch, order capability, model retraining or threshold change.

## Optional saved credentials

Interactive entry remains the default. To opt in, **the operator** first runs this
existing command in their own interactive terminal:

```powershell
.venv\Scripts\python.exe -m iqoption_research.cli.main auth save-credentials
```

Then select **Use saved Windows Vault credentials for this session** before Start.
The choice is not persisted across dashboard restarts. Only the launched foreground
session loads the credentials. The GUI never prompts for or handles a password.
No credential is put in child arguments, a file, logs, IPC, or environment variables.
Known broker credential environment variables are removed from the child environment.
If no saved entry exists, the console falls back to interactive entry. An insecure
backend is refused rather than used. Storage and deletion stay with the existing
`auth save-credentials` and `auth forget-credentials` commands.

## Audit and offline work

Overview shows eligible progress toward 100, historical versus new compliant
predictions, journal-verified versus other observations, label coverage, signal
coverage, SKIP rate and Brier score. Journal receipt verification alone does not
establish schedule compliance. Metrics cover the eligible cohort reported by the
existing Phase 38 reconciler; a score based only on historical reference labels is
not new prospective evidence.

The November 20 observations before the registered schedule remain in the audit,
with their window deviation and zero eligible contribution. A recorded
`CONFLICTING_ACCOUNT_INDICATORS` classification is displayed as such; the dashboard
does not claim the practice wallet is verified.

The recovery tab is a local preview. It never executes commands found in reports.
Historical backfill requires separate operator authorization through the existing
CLI. Checkpoint publication and verification remain the unchanged, create-only
`prospective pilot-checkpoint` and `prospective pilot-verify` commands; the dashboard
does not publish or overwrite checkpoints.

Slots use the registered schedule and `Africa/Casablanca` from installed IANA
timezone data, including its date-specific UTC offset. No fixed Morocco offset is
assumed. Friday's remaining slots and subsequent weekdays appear in Registered slots.

## Startup provenance and failure isolation

Outcome candles are promoted only when their Parquet file, sidecar checksum and
durable `AUTHENTIC_BROKER_COLLECTION` receipt agree. A schema-2 receipt must match
the bound repository path, symbol, timeframe, interval, OHLC boundaries, canonical
content digest and legacy raw-payload digest. The catalog remains supplementary;
an absent or empty catalog never relaxes these checks. Unrelated receipts for other
timeframes or paths cannot promote or block M1 outcomes.

If verification or preflight fails, the dashboard renders an explicit blocked
state in Overview and the audit tabs instead of a blank page. It preserves the
original exception and an actionable recovery instruction, disables observation
start, and leaves unaffected tabs, diagnostics and Desktop Shadow status usable.
No candle, receipt, validation rule or fail-closed decision is bypassed.

## Process lifetime and limitations

- A named Windows mutex prevents two dashboards for the same checkout. Rapid clicks
  cannot dispatch twice. Create-only markers under `data/desktop/claims` record an
  attempted slot even when startup/login fails. Do not remove markers to retry a slot.
  Existing evidence in the slot also prevents a dashboard launch.
- This mutex does not prevent a separate operator from manually starting an unrelated
  CLI session. Do not operate another CLI shadow session alongside the dashboard.
- The child waits for a local startup marker until it has been assigned to a Windows
  kill-on-close job. If job assignment fails, it cannot authenticate. Closing or
  crashing the dashboard cannot leave the assigned broker process running.
- Stop requests cooperative asyncio cancellation through a secret-free local marker.
  After five seconds, a hung process is killed through the job. Ctrl+C in the console
  also uses the runner's existing cancellation path. Abrupt termination may prevent
  a final registry from being written; existing immutable evidence/journal commits
  remain preserved. No completion or missing observations are synthesized.
- The 300-second cap is the existing observation-loop cap; interactive login can
  take additional time. Closing the app cancels login too, with the same kill fallback.
- Connection/login errors are summarized by exception class and exit code, without
  copying potentially sensitive exception payloads into dashboard files. The session
  audit and verified offline report are inspectable within the app.
- No live broker session was run during implementation or testing. Native console
  lifecycle and UI checks are offline; an operator-supervised live acceptance check
  during a future eligible slot remains necessary.

## Narrow authentication review

`supervised_client` gains an explicit default-false vault option. `ShadowTrial`
passes it only when requested, while retaining the existing market-data-only client,
zero reconnect attempts, read-only assertion and unchanged wallet behavior. The CLI
checks terminal interactivity and authorization before constructing the trial.
Windows vault backend validation now requires both the exact native class name and
module, rejecting lookalike names, chainer/plaintext backends and substring matches.
Tests separately cover default prompts, explicit loading, missing-entry fallback,
insecure-backend refusal and terminal refusal before vault access, alongside the
existing Phase 8 secure-authentication suite.

![Actual offline dashboard](images/research-desktop.png)

## Read-only desktop shadow validation (prospective)

The optional `iqoption_research.desktop_observation` sidecar can observe the official
IQ Option desktop window without clicking, focusing, moving, or changing it. It is
**not** an execution adapter: no `ProductType`, account, wallet, deposit, HAUT/BAS,
order, or broker-protection behavior was added or changed.

Install the optional Windows dependencies with `.venv\Scripts\python.exe -m pip install
-e ".[desktop-observation]"` only on the supervised Windows workstation. The default
dashboard and bot commands stay unchanged. To opt in, set
`IQRESEARCH_DESKTOP_SHADOW=1` before starting either command, or add
`--desktop-shadow` to `iqresearch bot run`. Without the opt-in, observation is a
stopped `NullAdapter`; snapshots report `UNAVAILABLE` and no capture occurs.

Evidence is written to independent JSONL files under `data/desktop_observation/`:
`observation_snapshots.jsonl`, `paper_decisions.jsonl`, and
`shadow_comparisons.jsonl`. Only normalized fields are stored. Screenshots, raw OCR
text, credentials, account identifiers, and machine identifiers are never journaled.
The sanitized `calibration.json` was reviewed before transfer and contains only field
rectangles, exact window size, and DPI. It is valid only for that exact layout;
recalibration is required after any size, DPI, or layout change.

Capture and OCR run on a dedicated daemon worker. Native WGC callbacks, HWND process
identity, exact layout/DPI checks and PoC ROI preprocessing are retained. Account mode uses
the calibrated balance ROI colour with the reference orange/green HSV thresholds, now
requiring fresh agreeing frames (at least two within the bounded window); conflicting,
stale or insufficient frames remain UNKNOWN. A failed or STOP-interrupted capture
invalidates previously accumulated account evidence. PAPER decisions are captured by a
transparent `EngineStepResult` observer that returns the original result object and
swallows sidecar failures. The dashboard's **Shadow Evaluation → Prospective
Observation → Desktop Shadow** section only reads the cached snapshot in `tick()`;
it never performs capture or OCR on the UI thread.

A `MATCH` requires genuine, fresh, identity-verified, safe evidence plus agreement
on every essential field. Missing direction/OTC/instrument evidence produces
`AMBIGUOUS`; stale, future-dated, conflicting, or unidentifiable evidence produces
`REJECTED`. The current Windows adapter deliberately leaves selected direction as
`UNKNOWN`, so live comparisons remain `AMBIGUOUS` until a separately validated
direction-reading calibration exists. Visible UI agreement is never proof of order
execution, broker-side routing, wallet isolation, or verified settlement. Offline
tests use injected frames and are labelled `INJECTED_FRAME_UNVERIFIED`; they are not
genuine Windows observation.

The four scopes are kept separate: the intended direction comes only from the existing PAPER AI decision; a desktop MATCH on setup fields only means observable compatibility; direction selection, broker routing, wallet isolation and settlement remain unverified execution-specific fields; and full decision verification is not available from passive observation and is never claimed. Compatible asset, instrument, amount, expiration or payout evidence must not be reported as proof of execution.

Native read-only checks on 2026-11-29 captured genuine DEMO observations with
EURUSD OTC / BLITZ, balance 10,930.00, investment 10,008.00, expiration 30 seconds,
and observed/calculated payout 98%. These are observed values, not intended stakes.
The window was in the background: safety remained WARNING and shadow comparisons
must reject it. The worker produced a snapshot aged approximately 1.1 seconds;
a temporary STOP file immediately rejected the cached state and shutdown completed.
No focus activation, clicks, orders, account changes or credentials were involved.

Run a one-shot passive diagnostic from the repository root:

```powershell
.venv\Scripts\python.exe -m iqoption_research.desktop_observation
```

The diagnostic repeats read-only captures until account agreement is reached (or a short bounded attempt limit expires) and prints normalized state; each frame is appended to the sidecar journal. Passive panel
OPEN/CLOSED/UNKNOWN detection reuses the reference geometry thresholds and OCR
corroboration. It does not claim a new automated open/close validation. The original
supervised interaction diagnostic remains in the unchanged reference project.
Unknown direction stays AMBIGUOUS; background, stale, REAL, STOP, invalid numeric
and conflicting states cannot MATCH. Genuine execution has no sidecar implementation.

To stop observation immediately (PAPER continues independently):

```powershell
New-Item -ItemType Directory -Force data/desktop_observation
New-Item -ItemType File -Force data/desktop_observation/STOP
```

Remove STOP manually only when ready to resume passive capture. Calibration must
still match 1920�991 at 120 DPI. Other layouts fail closed.

## Validation recorded on Windows (previous dashboard release)

- Full offline suite: **2,302 passed**, three existing getpass warnings, 167.74 seconds.
- Final focused desktop suite after additional lifecycle/duplicate-evidence tests: **34 passed**.
- Desktop plus existing Phase 8 secure-auth tests: **65 passed**.
- Ruff lint and formatting: passed; MyPy: 222 source files passed.
- Application security check: all seven checks passed; `pip check`: passed.
- Manual native smoke check: duplicate-dashboard mutex rejected; a visible console
  successfully ran the existing **offline** shadow preflight; closing a Windows job
  terminated its owned sleeping process within five seconds. No live flag was used.
- Actual Tkinter overview and registered-slots tabs inspected on Windows; screenshot
  included above. Preview closed after inspection.

The PR's Safe Offline CI run validates the final commit, including the six tests
added after the initial full-suite run. No IQ Option connection was made.

Current desktop-adapter implementation, validation results and launch commands: [integration report](desktop-adapter-integration.md).
