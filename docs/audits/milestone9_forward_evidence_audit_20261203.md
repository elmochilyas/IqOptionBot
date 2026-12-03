# Milestone 9 Frozen Dispersion Forward-Evidence Audit

**Date (UTC):** 2026-12-03  
**Repo:** `C:\Users\elmoc\Desktop\IqOptionBot`  
**Branch:** `feat/operational-data-workspace`  
**HEAD:** `0c8f64f`  
**Scope:** Read-only audit of existing frozen dispersion forward-evaluation evidence. No historical artifacts were modified, repaired, rewritten, or regenerated.

## Audited artifacts

- `data/forward_models/fwd_disp_volatility_20261202_153218_7c1408e7/`
- `data/forward_models/fwd_disp_magnitude_abs_20261202_153417_a09d3413/`

Files inspected per bundle: `manifest.json`, `artifact.joblib`, `cutoff_amendment.json`, `access_ledger.json`, `cumulative_summary.json`, `evidence_export_<id>.json`, `predictions/cumulative_predictions.parquet`, `predictions/cumulative_predictions.manifest.json`.

Evaluation dataset inspected: `data/high_res_datasets/hrds_eurusd_s5_20261203_032813_d25677ad/manifest.json` (loaded through `iqoption_research.research.high_res_dataset.load_s5_research_dataset(..., purpose="DEVELOPMENT")`).

## Verification results

| Check | VOLATILITY `...7c1408e7` | MAGNITUDE_ABS `...a09d3413` |
|---|---:|---:|
| `sha256(artifact.joblib) == manifest.artifact_sha256 == cutoff_amendment.artifact_sha256` | PASS | PASS |
| `sha256(manifest.json) == cutoff_amendment.manifest_sha256` | PASS | PASS |
| `cutoff_amendment.amendment_sha256` recomputes over payload excluding `amendment_sha256` | PASS | PASS |
| `sha256(cumulative_predictions.parquet) == prediction manifest parquet_sha256` | PASS | PASS |
| `evidence_export` manifest/ledger/summary match on-disk JSON | PASS | PASS |
| Effective prospective cutoff | `1796225700` (`2026-12-02T15:35:00Z`) | `1796225700` (`2026-12-02T15:35:00Z`) |
| All rows `decision_ts > cutoff` | PASS (min `1796225760`, `2026-12-02T15:36:00Z`) | PASS (min `1796225820`, `2026-12-02T15:36:00Z`) |
| Target window integrity (`target_start==decision_ts`, `target_end==decision_ts+300`) | PASS (max end `1796256000`, `2026-12-03T00:00:00Z`) | PASS (max end `1796256000`, `2026-12-03T00:00:00Z`) |
| Dedup / ordering | PASS (500 rows, 0 dup, monotonic) | PASS (499 rows, 0 dup, monotonic) |
| Non-overlapping selection (300s stride) | PASS (100) | PASS (100) |
| Recomputed HGB RMSE/MAE/R2 and non-overlapping RMSE/R2 match summary | PASS | PASS |
| Recomputed benchmark non-overlapping RMSE reduction % and Holm p match summary | PASS | PASS |
| Access ledger matches summary counts/dataset | PASS (new 500, skipped 0, excluded 6331) | PASS (new 499, skipped 0, excluded 6326) |
| Eval dataset identity | PASS (`hrds_eurusd_s5_20261203_032813_d25677ad`, 1 day `2026-12-02`) | PASS (same dataset, 1 day `2026-12-02`) |
| HRDS manifest SHA contract (`sha256(json.dumps(base, sort_keys=True))`) | PASS (`8dc772dd...d5c1`) | PASS |
| HRDS reservation breakdown / R3 exclusion metadata | PASS (`R1=55284, NOV30_UNCOVERED=5184, R2=32700, R3=0, OTHER=0`) | PASS |
| Reproduced eligible post-cutoff sample count via `_build_m1_based_samples` + `decision_ts > cutoff` | PASS (6831 total, 500 post-cutoff, 6331 excluded) | PASS (6825 total, 499 post-cutoff, 6326 excluded) |
| Prediction manifest reservation flags | PASS (`eval_cutoff_ts=1796225700`, `nov30_uncovered_excluded=true`, `r3_excluded=true`) | PASS |

## Discrepancies / notes

- **No evidence corruption or metric mismatch found.** Saved metrics, counts, hashes, cutoff amendment bindings, and export bindings reproduced from on-disk artifacts.
- **Minor schema observation:** prediction manifests (`schema_version=3`) do not expose a top-level `eval_snapshot_id`/`snapshot_id` field; dataset identity is present in row data (`eval_dataset_id`) and summary/ledger. This is not treated as corruption; implementation should preserve compatibility with the existing schema.
- **Operational interpretation:** both models remain `INSUFFICIENT_FRESH_DATA` / `NO_DEMONSTRATED_EDGE`, with `execution_authority=NONE`. This audit does not change that disposition.

## Audit conclusion

The existing frozen dispersion forward-evaluation evidence for the two audited models is **internally consistent and reproducible** from saved artifacts. No silent repair or historical artifact rewrite was performed.
