# Repository Stabilization & Safe Commit Audit (2026-12-01)

- **Repository**: `C:\Users\elmoc\Desktop\IqOptionBot`
- **Branch / HEAD**: `main` at `b0f2b26` (matches `origin/main`)
- **Safety Posture**: `NO_DEMONSTRATED_EDGE` · Genuine execution `DISABLED` · Execution authority `NONE`
- **Note**: `AGENTS.md` was not found at repository root during inspection.

---

## 1. Complete Change Inventory

### 1.1 Tracked Modified Files (34 files; +6,128 / -360)
- **Build & Docs**: `pyproject.toml`, `docs/research-desktop.md`
- **Auth & Connectors**: `src/iqoption_research/auth/config.py`, `src/iqoption_research/connectors/iqoption/client.py`, `src/iqoption_research/connectors/iqoption/ws_client.py`
- **Bot & CLI**: `src/iqoption_research/bot/{controller,journal,monitor,runtime,session}.py`, `src/iqoption_research/cli/commands/bot_cmd.py`
- **Execution, Inference, Observation**: `src/iqoption_research/execution/{engine,risk,safety}.py`, `src/iqoption_research/inference/pipeline.py`, `src/iqoption_research/observation/adapter.py`
- **Market Data, ML, Research**: `src/iqoption_research/market_data/{collection_engine,extended}.py`, `src/iqoption_research/ml/calibration/calibrator.py`, `src/iqoption_research/ml/tracking/artifacts.py`, `src/iqoption_research/ml/walk_forward.py`, `src/iqoption_research/research/{dataset_manager,prospective_eval}.py`
- **Desktop**: `src/iqoption_research/desktop/{app,collection_center_panel,core,execution_center_panel,laboratory_panel,shadow_panel,workstation}.py`
- **Tests**: `tests/desktop/workstation/test_execution_center_panel.py`, `tests/integration/collection/test_live_observation_runtime.py`, `tests/unit/evaluation/test_engine.py`, `tests/unit/models/test_adversarial.py`

### 1.2 Untracked Source, Tests, Scripts, Docs, and Local Files
- **Source (`src/`)**:
  - `src/iqoption_research/desktop_observation/` (`__init__.py`, `__main__.py`, `account.py`, `calibration.json`, `calibration.py`, `contracts.py`, `diagnostics.py`, `image_processing.py`, `journal.py`, `paper.py`, `service.py`, `shadow.py`, `windows_adapter.py`)
  - `src/iqoption_research/bot/persistence.py`
  - `src/iqoption_research/desktop/{continuous_paper,overview_panel,settings_panel,theme,widgets}.py`
  - `src/iqoption_research/inference/frozen_policy.py`
  - `src/iqoption_research/market_data/collection_policy.py`
  - `src/iqoption_research/observation/candle_recovery.py`
  - `src/iqoption_research/research/{next_bar,reservations}.py`
- **Tests (`tests/`)**:
  - `tests/desktop/collection_center/{test_gap_aware_workflow,test_selected_job_sync}.py`
  - `tests/desktop/workstation/{test_continuous_paper,test_desktop_shadow_panel,test_startup_failure_isolation}.py`
  - `tests/integration/collection/{test_continuous_paper_authority_separation,test_gap_aware_snapshot_registration,test_paper_fidelity_runtime_integration}.py`
  - `tests/integration/model_training/test_desktop_shadow_runtime.py`
  - `tests/unit/bot/{test_completed_candle_gap_recovery,test_continuous_paper_runtime_regressions,test_paper_audit_gap_regressions,test_paper_lifecycle_and_safety_telemetry,test_paper_settlement_horizon_regression,test_risk_and_authority_regression}.py`
  - `tests/unit/inference/test_frozen_policy_regression.py`
  - `tests/unit/market_data/test_residual_gap_recovery.py`
  - `tests/unit/ml/test_ece_argument_order.py`
  - `tests/unit/models/test_calibration_constrained_fit_regression.py`
  - `tests/unit/observation/{test_account_recognition_hardening,test_desktop_observation_contracts,test_shadow_comparison,test_sidecar_isolation,test_windows_adapter}.py`
  - `tests/unit/research/{test_next_bar_contract,test_startup_provenance_receipts}.py`
- **Scripts (`scripts/`)**: 15 scripts (`audit_*`, `capture_ui.py`, `diagnose_snapshot_eligibility.py`, `prepare_*`, `reconcile_extended_live.py`, `register_gap_aware_snapshot.py`, `reproduce_paper_settlement_timing.py`, `run_*`).
- **Docs (`docs/`)**: 17 markdown reports/protocols + 49 PNGs in `docs/screenshots/` (5.63 MB).
- **Local / Tooling**: `.serena/{.gitignore,project.yml}`, `diag_snapshot.json`, `data/research_partitions/reservations_20261201.json` (currently ignored by `data/*`).

---

## 2. Dependency-Aware Change Groups

| Group | Scope | Key Files | Dependencies & Cross-Group Overlaps |
|---|---|---|---|
| **C** | PAPER settlement, risk, gap recovery, frozen policy, calibration | `execution/{engine,risk,safety}.py`, `inference/{frozen_policy,pipeline}.py`, `observation/{adapter,candle_recovery}.py`, `ml/{calibration/calibrator,tracking/artifacts,walk_forward}.py`, 10 unit/regression tests, 3 PAPER docs | Foundation for **Group B** (`bot/runtime.py` imports `frozen_policy`, `candle_recovery`, `risk.py`). |
| **B** | Continuous PAPER runtime, persistence, Execution Center | `auth/config.py`, `bot/{controller,journal,monitor,persistence,runtime,session}.py`, `cli/commands/bot_cmd.py`, `connectors/iqoption/{client,ws_client}.py`, `desktop/{continuous_paper,execution_center_panel}.py`, integration & desktop tests, `docs/continuous-paper-execution-center.md` | Depends on **Group C**. |
| **A** | Desktop observation adapter & shadow integration | `pyproject.toml`, `desktop_observation/*`, `desktop/shadow_panel.py`, `desktop/app.py` (sidecar import), `tests/unit/observation/*`, `tests/desktop/workstation/test_{desktop_shadow_panel,startup_failure_isolation}.py`, `tests/integration/model_training/test_desktop_shadow_runtime.py`, `docs/desktop-adapter-integration.md` | `app.py` is shared with **Group H**. |
| **D** | Historical collection recovery, provenance & gap-aware snapshots | `market_data/collection_engine.py`, `research/dataset_manager.py`, `desktop/collection_center_panel.py`, `tests/desktop/collection_center/*`, `tests/integration/collection/test_gap_aware_snapshot_registration.py`, `tests/unit/market_data/test_residual_gap_recovery.py`, `docs/snapshot-registration-gap-aware-fix-20261130.md` | Independent of A/B/C; has 2 failing tests in `test_batches.py`. |
| **E** | Canonical prediction contracts, governance & ML evaluation | `research/{next_bar,prospective_eval}.py`, `desktop/{core,laboratory_panel}.py`, `tests/unit/research/*`, `docs/{prediction_contract_alignment,model_evaluation_protocol,training_protocol_v3}.md` | Independent of A/B/D. |
| **F** | Research scripts, campaign results & scientific evidence | `scripts/{audit_*,diagnose_*,prepare_*,reconcile_*,register_*,reproduce_*,run_*}.py`, 8 `docs/*.md` campaign reports | Consumes **Group E** contracts and **Group D** snapshots. |
| **G** | Continuous read-only collection policy & reservations | `market_data/{collection_policy,extended}.py`, `research/reservations.py`, `docs/fresh_data_collection_procedure_20261201.md` | `workstation.py` (**Group H**) integrates `collection_policy`. |
| **H** | Dark-theme desktop shell, sidebar, header, Overview, Settings | `desktop/{theme,widgets,overview_panel,settings_panel,app,workstation}.py`, `docs/research-desktop.md` | `app.py` touches **Group A**; `workstation.py` touches **Group G**. |
| **I** | Local tooling, diagnostics & generated screenshots | `.serena/*`, `diag_snapshot.json`, `scripts/capture_ui.py`, `docs/screenshots/**` | Keep local or curate selectively; do not commit raw dumps. |

---

## 3. Sensitive-File & Repository-Hygiene Findings

- **Credentials / Tokens**: No plaintext passwords, API keys, or session tokens (`ssid`) were found in `src/`, `tests/`, `scripts/`, or `docs/`. `calibration.json` was explicitly sanitized (`1920x991`, `dpi: 120`, no PII/credentials).
- **Masked Account / Local Paths in Screenshots**: `docs/screenshots/after/04_data_library.png`, `08_accounts.png`, and `09_settings.png` display a masked email (`e*********s@gmail.com [34b1786e]`) and local workspace path (`C:\Users\elmoc\Desktop\IqOptionBot\...`).
- **Hardcoded Local Paths**: Zero `.py` files contain `C:\Users\`. Four markdown docs (`docs/desktop-adapter-integration.md`, `docs/paper-runtime-fix-evidence.md`, `docs/phase33_operator_measurement_protocol.md`, `docs/phase44_collection_reliability_hotfix.md`) reference `C:\Users\elmoc\...` in example commands/logs.
- **Dependencies (`pyproject.toml`)**: Added optional extra `desktop-observation` (`opencv-python`, `pillow`, `windows-capture`, `winsdk`, all `win32`-gated), `package-data` for `calibration.json`, and `mypy` `ignore_missing_imports` for those packages. Core runtime dependencies were not bloated.
- **`.gitignore`**: `data/*` ignores `data/research_partitions/reservations_20261201.json`, `data/evidence_exposure.db`, `data/ml_experiments.db`, and all runtime parquet/checkpoint/session directories. `.serena/` and `diag_snapshot.json` are not currently ignored.

---

## 4. Generated Artifact Classification

| Artifact | Classification | Recommendation |
|---|---|---|
| `.serena/` | Local IDE/LSP tool config | Exclude from commits; ignore locally later. |
| `diag_snapshot.json` | Temporary collection diagnostic dump | Exclude from commits; keep local. |
| `docs/screenshots/` (49 PNGs, 5.63 MB) | Visual verification captures (`before/`, `pre_redesign_20261201/`, `pre_redesign_20261201_1920/`, `after/`, `execution_center_*.png`) | Exclude duplicate `before/` and `pre_redesign_*` sets from commits; keep only curated reference screenshots if desired. |
| `data/` (46+ dirs, 2 SQLite DBs) | Ignored runtime datasets, checkpoints, receipts, DBs | Remains ignored; never commit. |
| `data/research_partitions/reservations_20261201.json` | Research boundary metadata | Preserve locally; optionally force-add or unignore if team-shared. |

---

## 5. Exact Newly Executed Verification Results

All checks executed offline against the current working tree on `2026-12-01`:

| Check | Command | Result | Details |
|---|---|---|---|
| **Compilation** | `python -m compileall -q src/ tests/` | **PASS** | Exit code 0; 0 syntax/compile errors. |
| **Lint** | `ruff check src/ tests/` | **FAIL (41 errors)** | 22 auto-fixable; affects `persistence.py`, `app.py`, `continuous_paper.py`, `execution_center_panel.py`, `overview_panel.py`, `theme.py`, `widgets.py`, and several test files. |
| **Formatting** | `ruff format --check src/ tests/` | **FAIL (38 files)** | 38 files would be reformatted; 591 already formatted. |
| **Typecheck** | `mypy src/` | **FAIL (20 errors)** | 20 errors across 7 files (`widgets.py`, `overview_panel.py`, `session.py`, `runtime.py`, `continuous_paper.py`, `execution_center_panel.py`, `app.py`) out of 349 checked. |
| **Full Test Suite** | `pytest -q` | **3,282 passed, 2 failed** | Ran 3,284 tests in 880.45s (14m 40s), 6 warnings. Both failures are in `tests/unit/market_data/test_batches.py::test_segmented_response[True-gaps0]` and `[crash-gaps0]`. |

---

## 6. Confirmed Defects & Incomplete Implementations

### 6.1 Backend / Test / Quality Defects
1. **`tests/unit/market_data/test_batches.py` (2 failures)**: `test_segmented_response[True-gaps0]` and `[crash-gaps0]` fail at line 72 (`assert report["receipt_count"] == len(gaps) + 1`, observed `6 == 2`) after cancel/crash resume in `collection_engine.py`.
2. **Lint & Typecheck Debt**: 41 `ruff check` errors, 38 unformatted files, and 20 `mypy` errors in `src/`.

### 6.2 Operator-Recorded Remaining Desktop Issues (for subsequent implementation)
1. Global header shows `Account: None` while `Accounts` displays a remembered selected account.
2. `R3` is displayed as locked, but actual backend reservation enforcement is not yet wired/demonstrated end-to-end across all runners.
3. `Historical Backfill` input dates and selected historical job dates are visually ambiguous.
4. `R2`'s 25,000-candle target is impossible within its existing 14-calendar-day reservation (14 days × 1,440 min/day = 20,160 max calendar minutes, minus weekend closures ≈ 14,400 trading minutes).
5. `Data Library` remains an unstructured text viewer.
6. `AI Research` defaults to raw technical snapshot information.
7. `Live Testing` tables contain truncated values.
8. `Reports` primarily contains legacy observation controls.
9. `Settings` persistence and application are not demonstrated.
10. `Diagnostics` lacks a useful default system-health view.

---

## 7. Safe Preservation Strategy & Proposed Branch

- **Strategy**: Do not commit directly to `main` (`b0f2b26`) with unreviewed/failing checks. Once the operator approves, create a local stabilization branch from `b0f2b26` (preserving the exact working tree) and commit in dependency-ordered stages, running `ruff`, `mypy`, and targeted `pytest` before each commit.
- **Proposed Local Branch Name**: `stabilize/checkpoint-20261201`
  - Command (only after operator approval): `git checkout -b stabilize/checkpoint-20261201`

---

## 8. Exact Logical Commit Sequence

1. **Commit 1 — `fix(paper): align settlement horizon, frozen inference policy, risk guards, and calibration`** (Group C)
   - *Files*: `src/iqoption_research/execution/{engine,risk,safety}.py`, `src/iqoption_research/inference/{frozen_policy,pipeline}.py`, `src/iqoption_research/observation/{adapter,candle_recovery}.py`, `src/iqoption_research/ml/{calibration/calibrator,tracking/artifacts,walk_forward}.py`, `tests/unit/bot/test_{completed_candle_gap_recovery,paper_audit_gap_regressions,paper_settlement_horizon_regression,risk_and_authority_regression}.py`, `tests/unit/inference/test_frozen_policy_regression.py`, `tests/unit/ml/test_ece_argument_order.py`, `tests/unit/models/test_calibration_constrained_fit_regression.py`, `tests/unit/models/test_adversarial.py`, `tests/unit/evaluation/test_engine.py`, `docs/{paper-runtime-fix-evidence,paper_demo_fidelity_matrix,paper_fidelity_audit_session_1796039257}.md`.
   - *Verify*: `pytest tests/unit/bot/ tests/unit/inference/ tests/unit/ml/ tests/unit/models/ tests/unit/evaluation/ -q`.

2. **Commit 2 — `feat(paper): add continuous PAPER runtime, persistence, and Execution Center`** (Group B, depends on Commit 1)
   - *Files*: `src/iqoption_research/auth/config.py`, `src/iqoption_research/bot/{controller,journal,monitor,persistence,runtime,session}.py`, `src/iqoption_research/cli/commands/bot_cmd.py`, `src/iqoption_research/connectors/iqoption/{client,ws_client}.py`, `src/iqoption_research/desktop/{continuous_paper,execution_center_panel}.py`, `tests/desktop/workstation/test_{continuous_paper,execution_center_panel}.py`, `tests/integration/collection/test_{continuous_paper_authority_separation,live_observation_runtime,paper_fidelity_runtime_integration}.py`, `tests/unit/bot/test_{continuous_paper_runtime_regressions,paper_lifecycle_and_safety_telemetry}.py`, `docs/continuous-paper-execution-center.md`.
   - *Verify*: Fix `mypy`/`ruff` in `persistence.py`, `session.py`, `runtime.py`, `continuous_paper.py`, `execution_center_panel.py`; run `pytest tests/desktop/workstation/test_continuous_paper.py tests/desktop/workstation/test_execution_center_panel.py tests/integration/collection/ -q`.

3. **Commit 3 — `feat(observation): add Windows desktop observation sidecar and shadow integration`** (Group A)
   - *Files*: `pyproject.toml`, `src/iqoption_research/desktop_observation/*`, `src/iqoption_research/desktop/shadow_panel.py`, `tests/unit/observation/*`, `tests/desktop/workstation/test_{desktop_shadow_panel,startup_failure_isolation}.py`, `tests/integration/model_training/test_desktop_shadow_runtime.py`, `docs/desktop-adapter-integration.md`.
   - *Note*: Exclude `app.py` sidecar wiring or stage `app.py` hunk cleanly if split from Commit 7.

4. **Commit 4 — `fix(market-data): add gap-aware snapshot registration and residual gap recovery`** (Group D)
   - *Files*: `src/iqoption_research/market_data/collection_engine.py`, `src/iqoption_research/research/dataset_manager.py`, `src/iqoption_research/desktop/collection_center_panel.py`, `tests/desktop/collection_center/test_{gap_aware_workflow,selected_job_sync}.py`, `tests/integration/collection/test_gap_aware_snapshot_registration.py`, `tests/unit/market_data/test_residual_gap_recovery.py`, `docs/snapshot-registration-gap-aware-fix-20261130.md`.
   - *Blocker*: Must resolve the 2 failing tests in `tests/unit/market_data/test_batches.py` before committing.

5. **Commit 5 — `feat(research): align next-bar prediction contract, reservations, and collection policy`** (Groups E & G)
   - *Files*: `src/iqoption_research/research/{next_bar,prospective_eval,reservations}.py`, `src/iqoption_research/market_data/{collection_policy,extended}.py`, `src/iqoption_research/desktop/{core,laboratory_panel}.py`, `tests/unit/research/*`, `docs/{prediction_contract_alignment,model_evaluation_protocol,training_protocol_v3,fresh_data_collection_procedure_20261201}.md`.

6. **Commit 6 — `docs(research): add offline research audit scripts and campaign evidence`** (Group F)
   - *Files*: `scripts/{audit_*,diagnose_*,prepare_*,reconcile_*,register_*,reproduce_*,run_*}.py`, 8 `docs/*.md` campaign reports.

7. **Commit 7 — `feat(desktop): apply dark-theme workstation shell, sidebar navigation, Overview, and Settings`** (Group H, depends on Commits 2, 3, 5)
   - *Files*: `src/iqoption_research/desktop/{theme,widgets,overview_panel,settings_panel,app,workstation}.py`, `docs/research-desktop.md`, `scripts/capture_ui.py`.
   - *Verify*: Fix `mypy`/`ruff` in `theme.py`, `widgets.py`, `overview_panel.py`, `app.py`; run `pytest tests/desktop/ -q`.

---

## 9. Files That Must Remain Local (Excluded from Commits)

- `.serena/` (local LSP/agent config)
- `diag_snapshot.json` (temporary diagnostic output)
- `data/*` (datasets, checkpoints, receipts, SQLite DBs; ignored by `.gitignore`)
- `docs/screenshots/before/`, `docs/screenshots/pre_redesign_20261201/`, `docs/screenshots/pre_redesign_20261201_1920/`, and redundant `docs/screenshots/after/` captures containing masked account IDs / local paths

---

## 10. Recommended Remaining UI Implementation Order

1. **Fix `test_batches.py` regression** (Group D) + **R2 target & R3 reservation enforcement** (issues #2, #4) so backend truthfulness is solid.
2. **Global Header account sync** (issue #1: reflect remembered/selected vault account in header).
3. **Historical Backfill date clarity** (issue #3: separate input range vs selected job range).
4. **Data Library & AI Research** (issues #5, #6: replace raw text viewers with structured tables/cards).
5. **Live Testing & Reports** (issues #7, #8: fix truncated table columns, surface session reports).
6. **Settings persistence & Diagnostics default health view** (issues #9, #10).
