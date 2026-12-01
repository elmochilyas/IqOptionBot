# Dataset Eligibility and Additional Collection Plan

Date: 2026-11-30. Read-only audit; no broker session, orders or data changes.
Machine-readable evidence: `reports/prep_20261130/dataset_audit.json`,
`collection_plan.json`, `preparation_summary.md`.

## 1. Verified inventory

Source: `data/research_datasets/rds_eurusd_m1_20261121_105558_215496a1a71f/`.

| Property | Verified value |
| --- | --- |
| Rows | 66,464 |
| Coverage | 2026-09-15T05:01Z to 2026-11-20T21:59Z |
| Symbol / timeframe | EURUSD / 60 s, active_id=1, non-OTC, complete |
| Parquet SHA-256 | matches manifest `sha256_checksum` (`6398befe…`) |
| Source files | 147 |
| Collection receipts | 314 JSON receipts in `data/collection_receipts` |
| Provenance | 66,456 `LEGACY_AUTHENTIC_COLLECTION`, 8 `EXTENDED_LIVE_COLLECTION` |
| Duplicate boundaries | 1,206 collapsed at snapshot build; 0 remaining duplicate `from_ts` |
| Conflicts | 2 conflicting duplicates quarantined, never averaged |
| Segments | 14 contiguous segments |
| Gaps | 13 total: 9 scheduled weekend closures, 4 unscheduled |
| Zero-volume rows | 0 reported by manifest; volume is broker-reported |
| Quotes | `bid == ask` on every row; no executable spread |

The unscheduled gaps are two one-minute holes on 2026-11-13 and two collection gaps:
2026-11-18T09:43Z -> 2026-11-19T16:42Z (1,859 min) and
2026-11-19T16:47Z -> 2026-11-20T21:51Z (1,744 min). The large first gap is why the
evaluated window stops on 2026-11-18; it is a collection discontinuity, not a market
closure. Later data is only 5 and 8 bars and cannot support a 21-bar context plus a
target.

The 8 `EXTENDED_LIVE_COLLECTION` candles carry `CONFLICTING_ACCOUNT_INDICATORS`.
They are retained in the frozen snapshot but must be excluded from primary analysis;
the protocol records this as a provenance sensitivity check.

## 2. Overlap and eligibility

| Range | Used by | New-model eligibility |
| --- | --- | --- |
| 2026-09-15 to 2026-10-21 | Phase 30 train | Burned (fitted) |
| 2026-10-21 to 2026-10-29 | Phase 30 calibration | Burned (calibrated) |
| 2026-10-29 to 2026-11-05 | Phase 30 selection | Burned (selected) |
| 2026-11-05 to 2026-11-13 | Phase 30 test | Burned (evaluated) |
| 2026-11-14T14:41Z to 2026-11-18T09:40Z | Controlled evaluation, 3,559 rows | Burned (inspected) |
| 2026-11-18T09:43Z onward | Not usable (fragments) | Requires new collection |

All four Phase 30 partitions fall inside the dataset's time range, so the old splits
cannot be reused as an independent holdout for a new model. Identity A also lacks
training-window timestamps: its bundle save epoch is 2026-11-14T14:41:11Z, but save
time only bounds when the artifact was written. It does not prove which candles were
seen. Data saved after that time is therefore **not conclusively untouched**, and
data before it must be treated as used. Identity A cannot supply a confirmatory
holdout.

The only defensible route is genuinely new, post-evaluation data collected and frozen
before the next model is trained.

## 3. Additional collection scope

Expected counts assume the verified EURUSD schedule: five trading days per week at
1,440 minutes, with the Friday 21:00 -> Sunday 21:00 closure (≈7,200 candles/week).

| Phase | Range (UTC) | Expected candles | Purpose |
| --- | --- | --- | --- |
| 1 | 2026-11-18T09:43:00Z -> 2026-11-30T23:59:00Z | 12,376 | Close the known collection gap |
| 2 | 2026-12-01T00:00:00Z -> 2026-12-12T23:59:00Z | ~8,640 | Reach the 20,000 minimum |
| 2 extended | 2026-12-01T00:00:00Z -> 2026-12-20T23:59:00Z | 20,160 | Reach ~32,500 total |

Cumulative: ~21,000 by 2026-12-12 and ~32,500 by 2026-12-20. Target is 20,000–30,000
additional usable candles after 21-bar warmup and split purge. Market closures are
expected and are not treated as errors; they split contiguous segments.

## 4. Exact operator instructions (no session was initiated here)

Collection Center settings:

- Symbol: `EURUSD` (not an OTC instrument)
- Timeframe: `60 s`
- Start / end: the phase range above, entered as UTC
- Account: an explicitly saved account ID; read-only historical endpoint only
- Actions: **Inspect & Plan**, review the missing intervals, then **Start Collection**
- Leave `--synthetic` off; it is a fabricated test fixture and never evidence

CLI equivalents (run from the project root with the project environment):

```bash
iqresearch data collect plan \
  --symbol EURUSD \
  --from 2026-11-18T09:43:00Z \
  --to 2026-11-30T23:59:00Z \
  --timeframe 60 \
  --json

# Operator authorisation required for --live. Read-only history; no orders.
iqresearch data collect run \
  --job-id <JOB_ID_FROM_PLAN> \
  --chunk-size 500 \
  --live \
  --saved-credentials \
  --account-id <SAVED_ACCOUNT_ID> \
  --json

iqresearch data collect status --job-id <JOB_ID> --json
iqresearch data collect resume --job-id <JOB_ID> --chunk-size 500 --live \
  --saved-credentials --account-id <SAVED_ACCOUNT_ID> --json
iqresearch data collect verify --job-id <JOB_ID> --json
```

Repeat plan/run/verify for the phase 2 range. `run` and `resume` refuse to contact the
broker without `--live`; without it they only report `OFFLINE_INSPECTION`. No
credentials are printed, and the account label is the saved non-sensitive ID.

Storage:

- Raw chunks: `data/datasets/broker_authentic_collection/eurusd/60s/year=YYYY/month=MM/`
- Receipts: `data/collection_receipts/`
- Checkpoints: `data/collection_checkpoints/`
- New frozen snapshot: `data/research_datasets/rds_eurusd_m1_<timestamp>_<hash>/`

Disk estimate: ~45 bytes/row in parquet. 32,500 rows ≈ 1.5 MB; allow <10 MB
including receipts, checkpoints, manifest and snapshot copies.

## 5. Deduplication and verification procedure

1. Before running, `plan` inspects local coverage and lists missing intervals; do not
   collect intervals already verified.
2. Each chunk is written with a receipt. Identical `(symbol, active_id, from_ts,
   to_ts, OHLCV)` duplicates collapse to one candle; conflicts are quarantined, never
   averaged or overwritten.
3. After each job, `verify` must return `verified: true` with a receipt for every
   chunk. A failed verification is a stop condition.
4. Build the new snapshot with the existing research dataset builder; record source
   file hashes, counts, segments, closures, unscheduled gaps, deduplicated boundaries
   and quarantined conflicts in its manifest.
5. Re-run `scripts/audit_preparation_state.py` against the new snapshot and compare
   the computed SHA-256 with the manifest.

## 6. Completion criteria

- `data collect verify` is verified for every phase-1/phase-2 job.
- Every retained row is EURUSD, 60 s, active_id=1, non-OTC and complete.
- No duplicate `from_ts`; conflicts quarantined and counted.
- Every gap matches a scheduled closure or is listed explicitly as unscheduled with
  its duration.
- At least 20,000 additional candles remain after warmup and split purge; 30,000 is
  preferred.
- The new snapshot checksum and provenance are recorded before any model sees it.
- The confirmatory test partition stays untouched until the protocol's single final
  evaluation.

Until these conditions hold, no new confirmatory training run is authorised.
