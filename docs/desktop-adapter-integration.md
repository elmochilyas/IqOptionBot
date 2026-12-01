# Desktop observer integration — 2026-11-29

## Scope and repository state

IqOptionBot was on `main` with operator changes already present in:
`docs/research-desktop.md`, `pyproject.toml`, `bot/controller.py`, `bot/runtime.py`,
`cli/commands/bot_cmd.py`, `desktop/app.py`, `desktop/shadow_panel.py`, the untracked
`desktop_observation/` package and five desktop-observation test files. This work
extends those changes in place. No reset, stash, commit, merge or push was performed.
IQDesktopPoC and l7ench have no Git metadata. Both remain unchanged; l7ench is treated
as an archived experiment and none of its order code is imported.

## Existing architecture and integration decisions

- `bot/runtime.py:ContinuousBotRuntime` owns research lifecycle and genuine market
  observation via `observation/adapter.py:MarketObservationAdapter`. It still uses
  the existing connectors/history sources; screenshots never become candles.
- `bot/controller.py:BotController` bridges `inference/pipeline.py:ModelInferencePipeline`
  into `execution/engine.py:PaperTradingEngine`. An optional wrapper observes each
  returned `EngineStepResult`; original results, signals, risk decisions and balances
  are preserved even when the sidecar fails.
- `execution/risk.py:OperationalRiskManager` and the binary/digital/forex product
  adapters under `execution/adapters/` are unchanged. The desktop observer does not
  inherit `BaseExecutionAdapter`, whose contract includes order submission/settlement.
  It has no genuine execution implementation or route to broker transports.
- Existing execution SQLite journals, prediction journals and session persistence
  remain unchanged. Independent append-only JSONL stores normalized observations,
  PAPER decisions and comparisons under `data/desktop_observation/`.
- `desktop/app.py:Dashboard` and `desktop/shadow_panel.py:ShadowEvaluationPanel`
  retain the Research Workstation. Desktop status is inside the existing scrollable
  Prospective Observation view, with availability, DEMO/REAL/UNKNOWN, timestamp/age,
  balance, instrument, amount, expiration, payout, panel diagnostic, safety, STOP,
  and the timestamped last comparison/field results/reasons.
- Windows capture/OCR/OpenCV dependencies remain in the optional Windows extra.
  Contracts, service, comparison and PAPER wrapper import without native dependencies.
  The service performs capture off-thread; UI ticks read cached state and bounded
  journal tails. Disabled is the default. Runtime construction does not start capture.

## Changed files

| Area | Files (relative to repository root) |
| --- | --- |
| Observer package | `src/iqoption_research/desktop_observation/{__init__,__main__,account,contracts,calibration,windows_adapter,image_processing,diagnostics,service,paper,shadow,journal}.py`, `calibration.json` |
| Runtime/CLI | `src/iqoption_research/bot/{controller,runtime}.py`, `src/iqoption_research/cli/commands/bot_cmd.py` |
| Existing dashboard | `src/iqoption_research/desktop/{app,core,shadow_panel}.py` |
| Startup provenance | `src/iqoption_research/research/prospective_eval.py` |
| Packaging/docs | `pyproject.toml`, `docs/research-desktop.md`, this report |
| Unit tests | `tests/unit/observation/test_{account_recognition_hardening,desktop_observation_contracts,shadow_comparison,sidecar_isolation,windows_adapter}.py`, `tests/unit/research/test_startup_provenance_receipts.py` |
| Runtime/UI tests | `tests/integration/model_training/test_desktop_shadow_runtime.py`, `tests/desktop/workstation/test_desktop_shadow_panel.py`, `tests/desktop/workstation/test_startup_failure_isolation.py`, `tests/integration/collection/test_live_observation_runtime.py` (temporary journal isolation only) |

## Reference components retained and tightened

HWND discovery uses exact title/class and executable under Program Files; the correct
process ID output is used rather than the Win32 thread-ID return value. Geometry,
DPI and foreground state are rechecked after recognition. Hidden/minimized, changed
or ambiguous windows fail closed. WGC uses exact native callback names and bounded
frame waiting with STOP checks. Title-bar cropping uses the PoC row-luminance method.

Sanitized calibration retains the reference rectangles and requires exact physical
1920×991 / 120 DPI agreement. Out-of-bounds rectangles are rejected. Only the ROI
preprocessing/payout masks from `calibrated_reader.py`, balance HSV thresholds and
fresh-frame agreement rules from `account_header.py`, and passive panel
geometry/OCR corroboration from `genuine_interaction_diagnostic.py` were ported.
Account colour evidence is accumulated across consecutive fresh frames (at least
two within the bounded window); conflicting, stale or insufficient frames remain
UNKNOWN, and a failed or STOP-interrupted capture invalidates prior evidence.
Template guessing, mouse/keyboard input, foreground activation and account switching
were not imported. The original supervised non-trading open/close tool remains in
IQDesktopPoC. Passive panel state alone is not a newly verified interaction cycle.

Cached observations expire after ten seconds; future timestamps, non-finite values,
REAL/UNKNOWN accounts, background focus, STOP, payout conflicts and denied PAPER
risk decisions cannot MATCH. Missing selected direction remains AMBIGUOUS. The
intended direction is supplied only by the existing PAPER AI decision; the desktop
observer is not a second prediction engine and does not read HAUT/BAS. Setup-field
agreement is observable desktop compatibility only. Direction selection, broker
routing, wallet isolation and settlement remain unverified execution-specific
fields, and full decision verification is never claimed. A MATCH would mean visible
UI agreement only, never broker routing or order settlement.

## Genuine read-only checks

With the operator-restored window, the integrated one-shot diagnostic observed two
frames (`UNKNOWN`, then `DEMO` after multi-frame agreement) and reported DEMO,
EURUSD OTC, BLITZ, balance 10,930.00, amount 10,008.00, 30-second expiration and
98% observed/calculated payout. These are visible values, not recommended stakes.
The window remained in the background, so safety was WARNING and readiness PARTIAL.
No input, focus activation or orders were sent.

A STOP-file run returned 4 UNKNOWN frames, UNAVAILABLE/REJECTED and
`stop_file_present=true`; the STOP file was removed afterwards. An integrated
service check produced genuine state about one second old; its first frame correctly
reported UNKNOWN because two agreeing frames are required, with all setup fields
matching the native diagnostic. Shutdown completed within the bounded join. The
Research Workstation displayed the genuine DEMO snapshot as
`OK / PARTIAL / UI account DEMO / GENUINE_WINDOWS_OBSERVATION`, with background
focus, WARNING safety, visible fields and the execution disclaimer. No comparison
was claimed because no PAPER decision was present in that dashboard journal.

The separate Research Workstation startup provenance failure is isolated from this
sidecar. When the offline audit cannot verify outcome evidence, the dashboard keeps
research and observation starts blocked, renders the explicit integrity error in
Overview and audit tabs, and leaves the read-only Desktop Shadow service and
unaffected diagnostics tabs usable. The sidecar never supplies or relaxes research
provenance; its account, freshness and STOP checks remain independent.

## Validation

- Broad non-performance regression after the account-recognition hardening,
  telemetry isolation fix and startup provenance/failure-isolation work:
  **3,152 passed, 6 deselected, 6 warnings** in 857.10 seconds. The previous
  telemetry `WinError 5` failure did not recur.
- Focused desktop/contracts/shadow/PAPER-isolation/runtime/UI regression: **50 passed**
  with the new multi-frame account tests; the earlier 77-test run preceded the
  hardening.
- Focused startup provenance and failure-isolation regressions: **8 passed**,
  covering genuine receipt shape, fail-closed validation, blocked Overview state,
  per-panel tick isolation and Desktop Shadow independence under failed research.
- Instrumented offline startup after the fix: imports 1.561s, Tk creation 0.046s,
  dashboard construction 0.429s, first tick/render 0.097s, total 2.132s with a
  present snapshot. `Start-ResearchDashboard.cmd` became responsive in 2.20–2.53s
  across disabled/enabled and cold/warm launches; captured navigation confirmed
  Overview, Collection Center, Shadow Evaluation and Model Diagnostics tab changes.
- Ruff lint and format checks for source and tests passed (**601 files** formatted).
- Repository-wide MyPy passed (**338 source files**).
- Application security-check: all checks passed. `pip check`: passed.
- `git diff --check`: passed. CLI help exposes `bot run --desktop-shadow`.
- Six performance cases were excluded from the applicable non-performance suite;
  no performance result is claimed.

Synthetic/injected unit and runtime tests are offline evidence, separate from the
native checks above. The runtime integration test confirms identical signals,
balances and engine history with and without the sidecar; every generated PAPER
decision was journaled and compared, with fail-closed REJECTED results for the
offline null adapter. Existing model test fixtures were reused; no production model
or prediction algorithm was added or changed.

Local logs: `desktop-integration-final-regression.log`,
`desktop-integration-final-native.log`, `desktop-integration-final-native-stop.log`,
`desktop-integration-final-native-dashboard.log`. Reproduce the regression with:

```powershell
.venv\Scripts\python.exe -m pytest -m "not performance" -q --tb=short
```

## Launch commands

Run from `C:\Users\elmoc\Desktop\IqOptionBot`:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[desktop-observation]"
# One-shot passive native diagnostic (no login, focus or clicks):
.venv\Scripts\python.exe -m iqoption_research.desktop_observation
# Existing dashboard with opt-in passive observation:
$env:IQRESEARCH_DESKTOP_SHADOW = "1"
.\Start-ResearchDashboard.cmd
# Existing runtime; supply an existing verified model and existing candle dataset:
.venv\Scripts\python.exe -m iqoption_research.cli.main bot run --desktop-shadow --model-bundle <existing-bundle> --storage <existing-dataset> --bars 60
# Independent desktop stop; PAPER execution continues:
New-Item -ItemType Directory -Force data/desktop_observation
New-Item -ItemType File -Force data/desktop_observation/STOP
```

Remove STOP manually to resume passive observation. Without the environment variable
or `--desktop-shadow`, the default runtime remains unchanged. Existing live research
authorization and market-data CLI options are unchanged; no new live-order command exists.

## Remaining limitations

Foreground-positive shadow acceptance was not established: native checks observed a
background window. Current visible BLITZ/OTC state may conflict with a PAPER decision's
product/asset. Direction has no validated observation and cannot yield MATCH. Calibration
is layout-specific; other themes/sizes/DPI need separately validated calibration.
Native capture-library shutdown still depends on Windows returning from its stop call;
worker shutdown retains any timed-out worker to prevent duplicate capture loops.
No claim is made about genuine order execution or a newly automated panel open/close run.
