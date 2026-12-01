# Fresh Data Collection — Operator Procedure

Date: 2026-12-01. Read-only collection only. No training, no orders.
`NO_DEMONSTRATED_EDGE`; genuine execution DISABLED.

## 1. Latest verified eligible candle

- Snapshot `rds_eurusd_m1_dev_filtered_20261201`: `to_ts` 1796057280 = **2026-11-30T16:48:00Z**.
- Existing development data: 2026-09-15T05:01Z → 2026-11-30T16:48Z (78,386 rows, 100% legacy).
- Do not recollect before 2026-11-30T16:48Z.

## 2. Chronological reservations (persist before collecting)

| Reservation | Range (UTC) | Purpose |
|---|---|---|
| R1 existing development | 2026-09-15T05:01Z → 2026-11-30T16:48Z | already inspected; development only, never confirmatory |
| R2 additional development | 2026-12-01T00:00Z → 2026-12-14T23:59Z | new development data for future hypothesis work |
| R3 confirmatory (untouched) | 2026-12-15T00:00Z → 2026-12-31T23:59Z | reserved; not to be read until a candidate and acceptance criteria are frozen |

Write this table to `data/research_partitions/reservations_20261201.json` before starting.

## 3. Isolation guarantee

`ExperimentRunner.run_suite` builds its own four-way split from whatever snapshot it is
given and never reads a reservation file. Confirmatory protection therefore depends on
**which snapshot is passed**: never pass a snapshot containing R3 to any runner. Keep
R3 in a separate snapshot and do not register it as a development dataset.

## 4. Which interface to use

- **Collection Center** for historical backfill (R2, then R3 later).
- **Continuous Observation / Observation Center** for live forward collection once the
  historical plan is complete.
Both use the same read-only connector, checkpoints and receipts.

## 5. Capability checklist (existing)

| Capability | Supported |
|---|---|
| Extended collection (up to 365-day preset) | yes |
| Persistent checkpoints + resume | yes |
| Reconnection / restart recovery | yes (`_recover_job_commit_state`) |
| Market closures and gap tracking | yes (confirmed source gaps) |
| Provenance validation and receipts | yes (AUTHENTIC_BROKER_COLLECTION) |
| Progress monitoring | yes (progress bar, cursor, receipts) |
| Immutable dataset registration | yes (Verify Integrity & Snapshot) |

## 6. Multi-day operation without re-entering credentials

Credentials are read once from the Windows Credential Vault into the saved account;
checkpoints and receipts persist on disk. Resume after a restart or a market closure
from the same job entry — no new plan and no new credential entry.

## 7. Click-by-click

1. Open Research Workstation V2 → **Collection Center**.
2. Account: select the saved EURUSD account (vault-backed).
3. Symbol: `EURUSD` (Regular Forex, not OTC).
4. Timeframe: `60 (M1 - 1 Minute)`.
5. Start UTC: `2026-12-01T00:00:00+00:00`; End UTC: `2026-12-14T23:59:00+00:00`.
6. Click **Plan** (or use the 30-day preset, then set the end date).
7. Click **Start**; confirm the read-only connection prompt.
8. Monitor: cursor, candles, receipts, duplicates, conflicts.
9. On market closure or interruption, click **Resume** on the same job.
10. When the range completes, click **Verify Integrity & Snapshot**, review gaps, confirm.
11. Open **Data Library** to confirm the new snapshot.
12. For R3, repeat with `2026-12-15T00:00:00+00:00` → `2026-12-31T23:59:00+00:00`
    and store it separately; do not open it for development work.

## 8. Outstanding limitations (not verified)

- Timestamp-level isolation from the originally frozen 11,676-row reservation is not proven.
- Per-fold boundaries and persisted prediction series were not produced by earlier runs.
- Feature causality for the V1 pipeline and the Phase 43 regime features is not established.
- No claim of statistical equivalence between tested configurations.