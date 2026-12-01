# Repository Stabilization Completion Report (2026-12-01)

- **Final Branch**: `stabilize/checkpoint-20261201`
- **Base Commit**: `b0f2b26` (`main` / `origin/main` unchanged)
- **Safety Posture**: `NO_DEMONSTRATED_EDGE` · Genuine execution `DISABLED` · Execution authority `NONE`

---

## 1. Commit Sequence & Hashes

| # | Hash | Commit Message | Group |
|---|---|---|---|
| 1 | `231f781` | `fix(paper): align settlement horizon, frozen inference policy, risk guards, and calibration` | Group C (22 files) |
| 2 | `c61d348` | `feat(paper): add continuous PAPER runtime, persistence, and Execution Center` | Group B (20 files) |
| 3 | `89ef334` | `feat(observation): add Windows desktop observation sidecar and shadow integration` | Group A (24 files) |
| 4 | `f696789` | `fix(market-data): add gap-aware snapshot registration and residual gap recovery` | Group D (8 files) |
| 5 | `f15c40c` | `feat(research): align next-bar prediction contract, reservations, and collection policy` | Groups E+G (12 files) |
| 6 | `518b4f7` | `docs(research): add offline research audit scripts, campaign evidence, and stabilization audit` | Group F (23 files) |
| 7 | `31794b4` | `feat(desktop): apply dark-theme workstation shell, sidebar navigation, Overview, and Settings` | Group H + `.gitignore` (9 files) |

Total across `b0f2b26..31794b4`: **118 files changed, 23,859 insertions(+), 361 deletions(-)**.

---

## 2. Collection Receipt Failure Diagnosis & Fix

- **Failing Tests**: `tests/unit/market_data/test_batches.py::test_segmented_response[True-gaps0]` and `[crash-gaps0]`.
- **Root Cause**: In `src/iqoption_research/market_data/collection_engine.py` (`resume_collection`), residual-gap probing (`_probe_open_bar`) was triggered whenever `covered` was non-empty and `0 < len(missing_bars) <= MAX_GAP_PROBES_PER_PAGE`. After an interruption (`cancel=True` or `crash`), the un-traversed contiguous prefix `[from_ts, min(covered))` (5–6 bars) was misclassified as residual gaps and probed 1 candle at a time, emitting 5 separate 1-candle receipts instead of 1 batch receipt (`receipt_count = 6` vs expected `2`).
- **Fix**: Excluded contiguous un-traversed prefixes strictly below `min(covered)` (`covered and len(missing_bars) >= 3 and max(missing_bars) < min(covered)`) from per-bar residual probing so batch pagination collects them in a single receipt, while preserving residual-gap recovery for isolated gaps (including `test_two_sunday_gaps_at_finished_cursor`).
- **Verification**: `pytest tests/unit/market_data/test_batches.py tests/unit/market_data/test_residual_gap_recovery.py -q` → **16 passed** (`6/6` + `10/10`).

---

## 3. Code-Quality & Hygiene Corrections

- **Ruff Lint**: Resolved all `41` baseline errors (`0` remaining). Fixed a real missing `assert` in `tests/desktop/workstation/test_continuous_paper.py:184`, loop-variable closure in `test_continuous_paper.py:180`, `contextlib.suppress` in `execution_center_panel.py`, unused lambda args, and ambiguous Unicode dashes.
- **Ruff Format**: Formatted all `38` unformatted files (`629 files already formatted`).
- **MyPy**: Resolved all `20` errors across `widgets.py`, `overview_panel.py`, `app.py`, `execution_center_panel.py`, `continuous_paper.py`, `bot/session.py`, and `bot/runtime.py` (`0` errors across `349` source files).
- **`.gitignore`**: Added `.serena/`, `diag_snapshot.json`, and `docs/screenshots/` to keep local IDE/diagnostic/screenshot files untracked and preserved locally.

---

## 4. Excluded Local Files (Preserved on Disk)

- `.serena/` (`project.yml`, `.gitignore`)
- `diag_snapshot.json`
- `docs/screenshots/` (`49` PNGs across `before/`, `pre_redesign_20261201/`, `pre_redesign_20261201_1920/`, `after/`, and `execution_center_*.png`)
- `data/*` (datasets, checkpoints, receipts, SQLite DBs, `data/research_partitions/reservations_20261201.json`)

---

## 5. Final Verification Results

| Check | Result | Notes |
|---|---|---|
| `ruff check src/ tests/` | **PASS** | `All checks passed!` |
| `ruff format --check src/ tests/` | **PASS** | `629 files already formatted` |
| `mypy src/` | **PASS** | `Success: no issues found in 349 source files` |
| `python -m compileall -q src/ tests/` | **PASS** | Exit code 0 |
| `git diff --check b0f2b26..HEAD` | **1 whitespace notice** | `docs/paper-runtime-fix-evidence.md:358: new blank line at EOF.` |
| `pytest -q` (full suite) | **3,283 passed, 1 failed** | 893.73s; 1 transient `TclError` (`init.tcl`) in `test_desktop_collection_workflow.py` |
| `pytest tests/desktop/collection_center/test_desktop_collection_workflow.py -q` | **PASS (1 passed)** | Passed cleanly on isolated re-run in `2.01s` |

---

## 6. Comparison Against Audit & Outstanding Issues

- All 7 planned commit groups from `docs/repository_stabilization_audit_20261201.md` were executed cleanly in dependency order.
- The 10 operator-recorded desktop/backend issues from Task 6 remain open for the next UI/backend iteration:
  1. Global header `Account: None` vs remembered account in `Accounts`.
  2. End-to-end backend `R3` reservation enforcement across runners.
  3. `Historical Backfill` input vs selected job date ambiguity.
  4. `R2` 25,000-candle target vs 14-calendar-day capacity (~14,400 trading minutes).
  5. `Data Library` unstructured text viewer.
  6. `AI Research` raw technical snapshot default.
  7. `Live Testing` truncated table columns.
  8. `Reports` legacy observation controls.
  9. `Settings` persistence and runtime application.
  10. `Diagnostics` default system-health view.
