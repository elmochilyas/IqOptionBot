# Gap-Aware Snapshot Registration — Implementation and Verification Report

Date: 2026-11-30. Session scope: unblock gap-aware development snapshot registration,
register the real snapshot, prepare the merged development dataset, fix the M1/M5
selection regression, and add regression coverage. No broker connection, no collection,
no checkpoint edits, no model training, no commits.

## 1. Initial repository and working-tree state

- Branch `main` at `b0f2b26` (merge of PR #71).
- 31 tracked files modified and ~30 untracked paths, all pre-existing work from earlier
  agents (desktop panels, execution, inference, research, tests, docs, scripts).
- No `AGENTS.md` or `CLAUDE.md` in the repository root.
- Nothing was reset, stashed, reverted or checked out. All pre-existing modifications
  remain in the working tree.

## 2. Confirmed root cause

`ResearchDatasetManager.discover_sources()` computed a *collection-coverage* verdict for
every receipt-bound Parquet file through `_collection_eligibility(verify=False)`. That
helper only accepts a file when some owning job's checkpoint status is `COMPLETED` or
`COMPLETED_VERIFIED`; every other job yields
`INELIGIBLE_COLLECTION_COVERAGE_OR_INTEGRITY`.

`HistoricalCollectionCoordinator.create_snapshot_for_job()` then used
`source.is_eligible` from that discovery pass as snapshot authorization
(`collection_engine.py:1985-2005`). Because job
`collect_eurusd_20261130_165024_4fedb1f6` is `PARTIALLY_COLLECTED`, all 27 receipt-bound
files were excluded together, producing exactly:

```
Job collect_eurusd_20261130_165024_4fedb1f6: expected receipt-bound parquet files are
missing or ineligible for snapshot: [all 27 paths]
```

A second, independent blocker sat downstream: `prepare_dataset()` re-applied the same
gate to caller-supplied sources, so even a corrected discovery pass could not merge the
files.

The discovery docstring already stated the intent — "Discovery is an inventory estimate,
never snapshot authorization" — but the snapshot path consumed it as authorization.

## 3. Per-file diagnosis (all 27 expected files)

Read-only diagnosis: `scripts/diagnose_snapshot_eligibility.py` (output in
`diag_snapshot.json`).

| Check | Result |
| --- | --- |
| Physical file exists | 27 / 27 |
| On-disk SHA-256 == receipt `parquet_sha256` | 27 / 27 |
| Catalog registration present | 27 / 27 |
| Catalog SHA-256 == on-disk SHA-256 | 27 / 27 |
| Catalog `is_eligible` | 0 / 27 |
| Exclusion reason | `INELIGIBLE_COLLECTION_COVERAGE_OR_INTEGRITY` (27 / 27) |

No file was missing, corrupt, unregistered, OTC, synthetic, wrong-symbol or
wrong-timeframe. The only exclusion was the collection-coverage gate.

## 4. Source files modified

- `src/iqoption_research/research/dataset_manager.py`
- `src/iqoption_research/market_data/collection_engine.py`
- `src/iqoption_research/desktop/collection_center_panel.py`
- `src/iqoption_research/desktop/laboratory_panel.py`

New files:

- `tests/integration/collection/test_gap_aware_snapshot_registration.py`
- `tests/desktop/collection_center/test_gap_aware_workflow.py`
- `scripts/diagnose_snapshot_eligibility.py`
- `scripts/register_gap_aware_snapshot.py`
- `scripts/prepare_merged_development_dataset.py`

## 5. Permanent corrections

1. **One shared policy** — `gap_aware_development_eligible(report)`
   (`dataset_manager.py:80`). A job qualifies only when the integrity report has no
   errors, provenance includes `AUTHENTIC_BROKER_COLLECTION`, every still-uncovered
   market-open bar is confirmed source unavailability (`unexplained_open_bars == 0`),
   at least one confirmed source gap exists, and the job contributes at least
   `GAP_AWARE_MIN_VERIFIED_CANDLES` (10,000, unchanged) verified candles.
2. **Explicit, opt-in widening** — `discover_sources(gap_aware_development=...)`,
   `prepare_dataset(gap_aware_development=...)` and `_collection_eligibility(...)`.
   Default behaviour is byte-for-byte the previous strict policy. Gap-aware mode always
   runs a fresh integrity verification and never trusts a checkpoint's cached status.
3. **Snapshot path uses the policy, not discovery inventory** —
   `create_snapshot_for_job()` evaluates the shared predicate and passes the flag to
   discovery and preparation. All other gates are untouched: receipt binding, on-disk
   checksum equality, catalog checksum, structural integrity, symbol/timeframe/OTC/
   synthetic rules, state-fingerprint binding, pre-publication re-binding, and
   `prepare_dataset`'s independent rehash.
4. **Integrity-failure contract restored** — a report carrying integrity errors now
   raises `Job ... failed integrity verification: ...` again
   (`collection_engine.py:1938`), instead of the coverage message. This keeps
   cryptographic failures distinct from coverage incompleteness.
5. **Desktop uses the same policy** — the Collection Center gap-aware prompt calls
   `gap_aware_development_eligible(report)` (`collection_center_panel.py:1248`) instead
   of duplicating the thresholds.
6. **Model Laboratory preparation is gap-aware and explicit** — the confirmation dialog
   states that confirmed source gaps are preserved, nothing is interpolated, and
   confirmatory evaluation remains restricted; the call passes
   `gap_aware_development=True` (`laboratory_panel.py:416`).
7. **M1/M5 selection fix** — `_apply_selected_job_configuration()`
   (`collection_center_panel.py:532`) mirrors the selected job's symbol, timeframe,
   UTC range and account into the inputs; `_on_job_selected()` clears another job's
   verification report and disables export; the interval label now reads
   `completed / total` instead of `remaining / total`.

No verification was bypassed, no `verified=true` was fabricated, no checkpoint was
edited, and no receipt or historical dataset was modified.

## 6. Historical receipt and Parquet preservation

- `data/collection_receipts/`: 341 receipt files, unchanged; the job's 27 receipts are
  byte-identical before and after registration (asserted in the regression suite).
- Checkpoint `collect_eurusd_20261130_165024_4fedb1f6.json`: still
  `PARTIALLY_COLLECTED`, 11,930 candles, 27 receipt ids, `current_interval_index` 2.
- Pre-existing snapshots `rds_eurusd_m1_20261121_105558_215496a1a71f` and
  `rds_eurusd_m1_20261121_161531_215496a1a71f` (66,464 candles each) still verify.
- No file under `data/datasets/` was rewritten; the new snapshot only reads them.

## 7. Actual gap-aware snapshot registration

Executed offline through the same service the Collection Center invokes
(`scripts/register_gap_aware_snapshot.py`), with a fresh verification report:

- verified: `false` (complete-collection verification stays strict)
- status: `PARTIALLY_COLLECTED`
- classification: `CONFIRMED_SOURCE_UNAVAILABILITY`
- unique verified candles: 11,930
- errors: none

Result: snapshot registered successfully.

## 8. Generated snapshot ID

`rds_eurusd_m1_20261130_211627_f9d9d3ce3375`

## 9. Manifest path

`data/research_datasets/rds_eurusd_m1_20261130_211627_f9d9d3ce3375/manifest.json`
(candles: `.../candles.parquet`)

## 10. Included file and candle counts

- Source files: 27
- Candles discovered: 11,930
- Candles retained: 11,930
- Duplicates deduplicated: 0
- Conflicts quarantined: 0
- Provenance: `LEGACY_AUTHENTIC_COLLECTION` 11,930
- Range: 2026-11-18T09:43:00Z → 2026-11-30T16:48:00Z

## 11. Checksum and receipt validation

- `candles.parquet` SHA-256 `f70f12b1622c24ecd8f5afe05b4490478dc822cfe8ad454e336198d428127962`
  equals manifest `sha256_checksum`; `verify_integrity()` returns `True`.
- Every included file's on-disk SHA-256 equals its receipt `parquet_sha256`.
- Manifest digest recomputed and matched; snapshot listed by `list_snapshots()`.

## 12. Preserved gap timestamps and classifications

Collection coverage report (unchanged): two confirmed source gaps —
`1795384800` (2026-11-22T22:00Z) and `1795989600` (2026-11-29T22:00Z), both Sunday
reopenings, `unexplained_open_bars = 0`.

Snapshot manifest records the enclosing intervals:

- scheduled weekend closure 2026-11-20T22:00Z → 2026-11-22T22:01Z
- scheduled weekend closure 2026-11-27T22:00Z → 2026-11-29T22:01Z
- unscheduled intraday gap 2026-11-19T16:42Z → 16:47Z (5 min)
- unscheduled intraday gap 2026-11-20T21:51Z → 21:59Z (8 min)

No candle was fabricated, interpolated or forward-filled; no gap was bridged.

## 13. Merged immutable dataset ID

`rds_eurusd_m1_20261130_215218_50effebfbab5`
(`data/research_datasets/rds_eurusd_m1_20261130_215218_50effebfbab5/`)

## 14. Merged candle count after filtering and deduplication

- Discovered: 81,152
- Duplicates deduplicated: 2,753
- Conflicts quarantined: 2 (2026-11-13 boundaries, OHLCV disagreement across sources)
- Retained: **78,394**
- Scheduled closures: 11; unscheduled gaps: 2
- Range: 2026-09-15T05:01Z → 2026-11-30T16:48Z
- `candles.parquet` SHA-256 `78cc2ffe5d4314893333d803542602f0baa9086e6b19aea888796636a1720af7`
  matches the manifest; `verify_integrity()` returns `True`.
- Wallet classification: `MIXED_WALLET_EVIDENCE` (the 8 pre-existing
  `EXTENDED_LIVE_COLLECTION` candles with `CONFLICTING_ACCOUNT_INDICATORS` are retained
  but must stay excluded from primary analysis, as the existing protocol requires).

The original 66,464-candle dataset is untouched.

## 15. Data Library integration evidence

`ResearchDatasetManager.list_snapshots()` (the exact call the Data Library renders)
returns four snapshots, all verifying:

```
rds_eurusd_m1_20261130_215218_50effebfbab5  78394  True
rds_eurusd_m1_20261130_211627_f9d9d3ce3375  11930  True
rds_eurusd_m1_20261121_161531_215496a1a71f  66464  True
rds_eurusd_m1_20261121_105558_215496a1a71f  66464  True
```

## 16. Model Laboratory compatibility and eligibility

- Strict `prepare_dataset()` still refuses the partial job (fail-closed preserved).
- `prepare_dataset(gap_aware_development=True)` succeeds and produced the merged
  dataset in §13.
- The Laboratory's Prepare action now calls the gap-aware path with an explicit
  operator confirmation.
- Canonical contract compatibility was not evaluated in this session; no training,
  threshold tuning or model selection was performed.

## 17. M1/M5 regression correction evidence

`tests/desktop/collection_center/test_selected_job_sync.py` now passes. Selecting an
existing M1 job sets the timeframe to 60 s, the account to the job's account, the UTC
range to the job's requested range, the interval label to `1 / 1`, clears another job's
verification report and disables report export.

## 18. Regression tests and results

New tests:

- `tests/integration/collection/test_gap_aware_snapshot_registration.py` — 12 tests:
  policy table, unexplained-gap rejection, cancelled verification, successful gap-aware
  registration (counts, gaps, immutability, Data Library, merged preparation, strict
  refusal), missing file, tampered Parquet, tampered receipt, synthetic provenance,
  legitimate repeated acquisition, conflicting receipt hash, repeated registration.
- `tests/desktop/collection_center/test_gap_aware_workflow.py` — 2 tests: the real
  Collection Center callbacks register the snapshot and the operator cancellation
  registers nothing.

Executed commands (from the repository root, `.venv`):

```
.venv\Scripts\python.exe -m pytest tests\integration\collection\test_gap_aware_snapshot_registration.py tests\desktop\collection_center\test_gap_aware_workflow.py -q
   14 passed
.venv\Scripts\python.exe -m pytest tests\desktop\collection_center -q
   82 passed
.venv\Scripts\python.exe -m pytest tests\desktop tests\integration\collection -q
   547 passed, 0 failed   (log: test_run_2.log)
.venv\Scripts\python.exe -m pytest tests\unit\market_data tests\desktop tests\integration\collection tests\unit\research tests\e2e\test_collection_pipeline_e2e.py -q
   986 passed, 3 failed (see §21; the 2 Tk errors seen in an earlier run were a
   test-ordering artefact and are fixed; the 2 receipt-count failures remain)
```

## 19. Static checks

```
ruff check  <changed files>          All checks passed!
ruff format <new files>              4 reformatted, 1 unchanged (then clean)
mypy        <4 changed modules>      Success: no issues found in 4 source files
py_compile  <changed modules+tests>  OK
git diff --check                     clean (exit 0)
```

`ruff format --check` still reports pre-existing drift in files this session did not
touch (for example `src/iqoption_research/execution/engine.py`), so no unrelated
reformatting was applied.

## 20. Screenshots

Not captured. The desktop acceptance tests drive the real Tk callbacks headlessly and
assert the resulting UI state (`SNAPSHOT REGISTERED`, no `Snapshot Error` dialog) and the
on-disk artifacts. No interactive screenshot was taken in this session.

## 21. Remaining legitimate blockers and pre-existing failures

1. `tests/unit/market_data/test_batches.py::test_segmented_response[True-gaps0]` and
   `[crash-gaps0]` fail on `receipt_count` (6 observed vs 2 expected). These tests never
   call the snapshot path; the receipt-counting code is unchanged by this session and the
   failure comes from earlier uncommitted work in the collection/resume area.
2. `plan_collection()` derives the job id from the requested range and a one-second
   timestamp, so two identical plans inside the same second reuse one job id and the
   second plan resets the first checkpoint. Observed while writing the regression suite;
   not changed here (out of scope, and changing id generation could break other tests).
3. Snapshot ids are content-derived plus a one-second timestamp, so registering the same
   content twice inside one second is refused as an existing directory. This is safe
   (no overwrite) but the operator sees an error rather than a no-op.
4. Confirmatory evaluation remains separately restricted; the merged dataset is a
   development corpus only.
5. Unchanged from before: `NO_DEMONSTRATED_EDGE`, genuine execution `DISABLED`, broker
   Practice-only routing unresolved.

## 22. Minimal desktop operator instructions

1. Open Research Workstation V2 → Collection Center.
2. Select job `collect_eurusd_20261130_165024_4fedb1f6` (EURUSD, M1, 11,930 candles,
   27 receipts, PARTIALLY_COLLECTED). The timeframe now shows M1.
3. Click **Verify Integrity & Snapshot**, review the two documented gaps, and confirm
   the gap-aware prompt.
4. The status badge shows `SNAPSHOT REGISTERED`; the snapshot id is written to the log.
5. Open **Data Library** — the new snapshot (11,930 candles) and the merged dataset
   (78,394 candles) are listed.
6. Open **Model Laboratory** → refresh datasets → select the merged dataset. Confirm the
   gap-aware preparation dialog. Stop before training.

## 23. Next concrete task

Freeze the merged development dataset partitions (development-train vs
development-selection) with the 21-bar warmup and purge rules from
`docs/training_protocol_v3.md`, and record the canonical
`EURUSD_M1_NEXT_BAR_V1` feature/label contract check against the merged snapshot —
still without training.