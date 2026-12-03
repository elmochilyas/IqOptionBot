"""Milestone 8: Frozen Dispersion Forward Evaluation (VOLATILITY 300s & MAGNITUDE_ABS 300s).

Supports operator-controlled fitting & cryptographic freezing of exploratory
non-directional regression references (HGB + target-compatible causal benchmarks)
and incremental, zero-retraining forward evaluation on strictly post-cutoff data.

Maintains NO_DEMONSTRATED_EDGE, genuine execution DISABLED, Authority NONE.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from iqoption_research.ml.forward_evaluation import DEFAULT_FORWARD_MODELS_DIR, _sha256_file
from iqoption_research.ml.multi_asset_comparison import _holm_adjust
from iqoption_research.ml.prediction_evidence import save_regression_predictions_parquet
from iqoption_research.ml.predictive_research_matrix import (
    MatrixExperimentConfig,
    ResearchObjective,
    _block_bootstrap_drmse_ci,
    _build_m1_based_samples,
    _paired_non_overlap_sq_error_p,
    _select_non_overlapping_indices,
)
from iqoption_research.research.high_res_dataset import load_s5_research_dataset

DISPERSION_OBJECTIVES: Final[tuple[str, ...]] = ("VOLATILITY", "MAGNITUDE_ABS")
MIN_FRESH_EVAL_DAYS: Final[int] = 10
MIN_FRESH_NON_OV_OBS: Final[int] = 1000


@dataclass(frozen=True, slots=True)
class DispersionReferenceSpec:
    """Preregistered specification for one frozen dispersion reference bundle."""

    dataset_id: str
    objective: str = "VOLATILITY"
    horizon_seconds: int = 300
    include_op_s5: bool = True
    seed: int = 42
    notes: str = "Exploratory frozen dispersion reference; NOT a promoted strategy candidate."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fingerprint_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _amendment_payload_sha256(payload: dict[str, Any]) -> str:
    canonical = {k: v for k, v in payload.items() if k != "amendment_sha256"}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


def resolve_effective_prospective_cutoff(
    bundle_dir: Path,
    manifest: dict[str, Any],
) -> tuple[int, dict[str, Any] | None]:
    """Resolve the effective prospective cutoff timestamp and verify any cutoff amendment."""
    train_target_end_ts = int(manifest["train_to_ts"]) + int(manifest["horizon_seconds"])
    manifest_cutoff_ts = int(manifest["eval_cutoff_ts"])
    created_ts = math.ceil(datetime.fromisoformat(str(manifest["created_at_utc"])).timestamp())
    effective_ts = max(train_target_end_ts, manifest_cutoff_ts, created_ts)

    ledger_path = bundle_dir / "access_ledger.json"
    if ledger_path.is_file():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if ledger.get("eval_cutoff_ts") is not None:
            effective_ts = max(effective_ts, int(ledger["eval_cutoff_ts"]))

    amend_path = bundle_dir / "cutoff_amendment.json"
    amendment: dict[str, Any] | None = None
    if amend_path.is_file():
        amendment = json.loads(amend_path.read_text(encoding="utf-8"))
        expected_sha = str(amendment.get("amendment_sha256", ""))
        actual_sha = _amendment_payload_sha256(amendment)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(f"Cutoff amendment SHA-256 mismatch in {amend_path}")
        if str(amendment.get("frozen_model_id", "")) != str(manifest["frozen_model_id"]):
            raise ValueError(f"Cutoff amendment frozen_model_id mismatch in {amend_path}")
        if str(amendment.get("artifact_sha256", "")) != str(manifest["artifact_sha256"]):
            raise ValueError(f"Cutoff amendment artifact_sha256 mismatch in {amend_path}")
        manifest_sha = _sha256_file(bundle_dir / "manifest.json")
        if str(amendment.get("manifest_sha256", "")) != manifest_sha:
            raise ValueError(f"Cutoff amendment manifest_sha256 mismatch in {amend_path}")
        effective_ts = max(effective_ts, int(amendment["effective_prospective_cutoff_ts"]))

    return effective_ts, amendment


def amend_dispersion_prospective_cutoff(
    root: Path,
    frozen_model_id: str,
    effective_prospective_cutoff_ts: int,
    *,
    reason: str = "Enforce genuinely prospective post-freeze evaluation cutoff.",
) -> dict[str, Any]:
    """Write a separately checksummed cutoff amendment record without altering immutable manifests."""
    bundle_dir = root / DEFAULT_FORWARD_MODELS_DIR / frozen_model_id
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen dispersion manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("bundle_type") != "DISPERSION_REGRESSION":
        raise ValueError(f"{frozen_model_id} is not a DISPERSION_REGRESSION bundle.")

    created_ts = math.ceil(datetime.fromisoformat(str(manifest["created_at_utc"])).timestamp())
    min_allowed = max(
        int(manifest["train_to_ts"]) + int(manifest["horizon_seconds"]),
        int(manifest["eval_cutoff_ts"]),
        created_ts,
    )
    if effective_prospective_cutoff_ts < min_allowed:
        raise ValueError(
            f"Proposed cutoff {effective_prospective_cutoff_ts} precedes minimum prospective "
            f"cutoff {min_allowed}."
        )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "frozen_model_id": frozen_model_id,
        "manifest_sha256": _sha256_file(manifest_path),
        "artifact_sha256": str(manifest["artifact_sha256"]),
        "original_eval_cutoff_ts": int(manifest["eval_cutoff_ts"]),
        "actual_freeze_ts": created_ts,
        "effective_prospective_cutoff_ts": int(effective_prospective_cutoff_ts),
        "reason": reason,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    payload["amendment_sha256"] = _amendment_payload_sha256(payload)
    (bundle_dir / "cutoff_amendment.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def freeze_dispersion_reference(
    root: Path,
    spec: DispersionReferenceSpec,
) -> dict[str, Any]:
    """Fit and cryptographically freeze one exploratory dispersion reference bundle."""
    obj_str = spec.objective.strip().upper()
    if obj_str not in DISPERSION_OBJECTIVES:
        raise ValueError(
            f"Unsupported dispersion objective {spec.objective!r}; allowed={DISPERSION_OBJECTIVES}"
        )
    if spec.horizon_seconds != 300:
        raise ValueError(
            f"Milestone 8 frozen dispersion supports 300s horizon only, got {spec.horizon_seconds}"
        )

    bundle = load_s5_research_dataset(root, spec.dataset_id, purpose="DEVELOPMENT")
    cfg = MatrixExperimentConfig(
        objective=ResearchObjective(obj_str),
        horizon_seconds=spec.horizon_seconds,
        include_op_s5=spec.include_op_s5,
        seed=spec.seed,
    )
    X, y, ts, names, benchmarks = _build_m1_based_samples(bundle, cfg)
    if len(y) < 100:
        raise ValueError(
            f"Insufficient eligible samples ({len(y)}) in {spec.dataset_id} to freeze."
        )

    decision_ts = ts + 60
    train_from_ts = int(decision_ts[0])
    train_to_ts = int(decision_ts[-1])
    created_dt = datetime.now(UTC)
    eval_cutoff_ts = max(train_to_ts + spec.horizon_seconds, math.ceil(created_dt.timestamp()))

    scaler = StandardScaler()
    X_scaled = np.asarray(scaler.fit_transform(X), dtype=np.float64)
    hgb_params = {"max_depth": 3, "max_iter": 100, "random_state": spec.seed}
    hgb = HistGradientBoostingRegressor(**hgb_params)
    hgb.fit(X_scaled, y)
    hist_mean = float(np.mean(y))

    har_model: LinearRegression | None = None
    if obj_str == "VOLATILITY":
        har_model = LinearRegression().fit(benchmarks["har_features"], y)
        declared_benchmarks = ["har_vol_300s", "trailing_vol_300s", "historical_mean"]
        bench_params: dict[str, Any] = {
            "har_vol_300s": {"windows_s": [60, 300, 900], "intraday_approx": True},
            "trailing_vol_300s": {"window_s": 300, "ddof": 0},
            "historical_mean": {"mean": hist_mean},
        }
    else:
        declared_benchmarks = ["vol_implied_abs_ret_300s", "historical_mean"]
        bench_params = {
            "vol_implied_abs_ret_300s": {"assumption": "zero_mean_iid_gaussian_5s"},
            "historical_mean": {"mean": hist_mean},
        }

    frozen_id = f"fwd_disp_{obj_str.lower()}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    bundle_dir = root / DEFAULT_FORWARD_MODELS_DIR / frozen_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = bundle_dir / "artifact.joblib"
    joblib.dump(
        {
            "objective": obj_str,
            "horizon_seconds": spec.horizon_seconds,
            "include_op_s5": spec.include_op_s5,
            "feature_names": names,
            "scaler": scaler,
            "hgb_model": hgb,
            "har_model": har_model,
            "historical_mean": hist_mean,
        },
        artifact_path,
    )
    artifact_sha = _sha256_file(artifact_path)

    manifest = {
        "schema_version": 1,
        "bundle_type": "DISPERSION_REGRESSION",
        "frozen_model_id": frozen_id,
        "bundle_dir": str(bundle_dir),
        "bundle_sha256": artifact_sha,
        "artifact_file": artifact_path.name,
        "artifact_sha256": artifact_sha,
        "r1_snapshot_id": spec.dataset_id,
        "dataset_id": spec.dataset_id,
        "dataset_sha256": bundle.manifest.manifest_sha256,
        "target_symbol": bundle.manifest.target_symbol,
        "objective": obj_str,
        "horizon_seconds": spec.horizon_seconds,
        "include_op_s5": spec.include_op_s5,
        "model_family": "hist_gradient_boosting_regressor",
        "model_params": hgb_params,
        "declared_benchmarks": declared_benchmarks,
        "benchmark_params": bench_params,
        "feature_names": names,
        "feature_fingerprint": _fingerprint_text("|".join(names)),
        "target_fingerprint": _fingerprint_text(f"{obj_str}:{spec.horizon_seconds}"),
        "seed": spec.seed,
        "train_from_ts": train_from_ts,
        "train_to_ts": train_to_ts,
        "eval_cutoff_ts": eval_cutoff_ts,
        "train_samples": len(y),
        "created_at_utc": created_dt.isoformat(),
        "is_exploratory_reference": True,
        "execution_authority": "NONE",
        "disposition": "NO_DEMONSTRATED_EDGE",
        "notes": spec.notes,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / "access_ledger.json").write_text(
        json.dumps(
            {
                "training_dataset_id": spec.dataset_id,
                "eval_cutoff_ts": eval_cutoff_ts,
                "inspected_evaluations": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def evaluate_dispersion_forward_incremental(
    root: Path,
    frozen_model_id: str,
    eval_dataset_id: str,
) -> dict[str, Any]:
    """Evaluate a frozen dispersion reference on strictly post-cutoff unseen data."""
    bundle_dir = root / DEFAULT_FORWARD_MODELS_DIR / frozen_model_id
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen dispersion manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("bundle_type") != "DISPERSION_REGRESSION":
        raise ValueError(f"{frozen_model_id} is not a DISPERSION_REGRESSION bundle.")

    artifact_path = bundle_dir / str(manifest["artifact_file"])
    actual_sha = _sha256_file(artifact_path)
    if actual_sha != manifest["artifact_sha256"]:
        raise ValueError(
            f"Frozen artifact SHA-256 mismatch for {frozen_model_id}: "
            f"expected {manifest['artifact_sha256']}, got {actual_sha}"
        )
    artifact = joblib.load(artifact_path)

    obj_str = str(manifest["objective"])
    horizon_s = int(manifest["horizon_seconds"])
    eval_cutoff_ts, _ = resolve_effective_prospective_cutoff(bundle_dir, manifest)

    eval_bundle = load_s5_research_dataset(root, eval_dataset_id, purpose="DEVELOPMENT")
    cfg = MatrixExperimentConfig(
        objective=ResearchObjective(obj_str),
        horizon_seconds=horizon_s,
        include_op_s5=bool(manifest["include_op_s5"]),
        seed=int(manifest["seed"]),
    )
    X, y, ts, names, benchmarks = _build_m1_based_samples(eval_bundle, cfg)
    if names != artifact["feature_names"]:
        raise ValueError("Feature mismatch between frozen artifact and evaluation dataset.")

    decision_ts = ts + 60
    cum_pq = bundle_dir / "predictions" / "cumulative_predictions.parquet"
    existing_df = pd.read_parquet(cum_pq) if cum_pq.is_file() else pd.DataFrame()
    seen_ts = (
        {int(t) for t in existing_df["decision_ts"].to_numpy()} if not existing_df.empty else set()
    )

    post_cutoff_mask = decision_ts > eval_cutoff_ts
    excluded_before_cutoff = int(np.sum(~post_cutoff_mask))
    keep_indices = [
        i
        for i in range(len(decision_ts))
        if post_cutoff_mask[i] and int(decision_ts[i]) not in seen_ts
    ]
    skipped_dup = int(np.sum(post_cutoff_mask)) - len(keep_indices)

    if keep_indices:
        idx = np.asarray(keep_indices, dtype=np.int64)
        X_new = np.asarray(artifact["scaler"].transform(X[idx]), dtype=np.float64)
        pred_hgb = np.asarray(artifact["hgb_model"].predict(X_new), dtype=np.float64)
        pred_mean = np.full(len(idx), float(artifact["historical_mean"]), dtype=np.float64)
        new_rows: list[dict[str, Any]] = []
        if obj_str == "VOLATILITY":
            pred_har = np.maximum(
                0.0,
                np.asarray(
                    artifact["har_model"].predict(benchmarks["har_features"][idx]),
                    dtype=np.float64,
                ),
            )
            pred_trail = np.asarray(benchmarks["trailing_vol_300s"][idx], dtype=np.float64)
            for k in range(len(idx)):
                dts = int(decision_ts[idx[k]])
                new_rows.append({
                    "decision_ts": dts,
                    "target_start_ts": dts,
                    "target_end_ts": dts + horizon_s,
                    "eval_dataset_id": eval_dataset_id,
                    "y_true": float(y[idx[k]]),
                    "pred_hgb": float(pred_hgb[k]),
                    "pred_har_vol_300s": float(pred_har[k]),
                    "pred_trailing_vol_300s": float(pred_trail[k]),
                    "pred_historical_mean": float(pred_mean[k]),
                })
        else:
            pred_vi = np.asarray(benchmarks["vol_implied_abs_ret_300s"][idx], dtype=np.float64)
            for k in range(len(idx)):
                dts = int(decision_ts[idx[k]])
                new_rows.append({
                    "decision_ts": dts,
                    "target_start_ts": dts,
                    "target_end_ts": dts + horizon_s,
                    "eval_dataset_id": eval_dataset_id,
                    "y_true": float(y[idx[k]]),
                    "pred_hgb": float(pred_hgb[k]),
                    "pred_vol_implied_abs_ret_300s": float(pred_vi[k]),
                    "pred_historical_mean": float(pred_mean[k]),
                })
        combined_df = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
        combined_df = combined_df.sort_values("decision_ts").reset_index(drop=True)
        save_regression_predictions_parquet(
            bundle_dir,
            trial_id="cumulative_predictions",
            suite_id=frozen_model_id,
            snapshot_id=eval_dataset_id,
            snapshot_sha256=eval_bundle.manifest.manifest_sha256,
            model_family="hist_gradient_boosting_regressor",
            model_config=manifest["model_params"],
            objective=obj_str,
            horizon_seconds=horizon_s,
            rows=combined_df.to_dict(orient="records"),
            fold_boundaries=[],
            reservation_classification={
                "eval_cutoff_ts": eval_cutoff_ts,
                "nov30_uncovered_excluded": True,
                "r3_excluded": True,
            },
        )
        # save_regression_predictions_parquet writes under bundle_dir/predictions/
    else:
        combined_df = existing_df

    # Update access ledger
    ledger_path = bundle_dir / "access_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger.setdefault("inspected_evaluations", []).append({
        "eval_dataset_id": eval_dataset_id,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "newly_evaluated_count": len(keep_indices),
        "skipped_duplicate_count": skipped_dup,
        "excluded_before_cutoff_count": excluded_before_cutoff,
    })
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    summary = _build_cumulative_dispersion_summary(
        manifest=manifest,
        eval_dataset_id=eval_dataset_id,
        combined_df=combined_df,
        newly_evaluated_count=len(keep_indices),
        skipped_duplicate_count=skipped_dup,
        excluded_before_cutoff_count=excluded_before_cutoff,
    )
    (bundle_dir / "cumulative_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _build_cumulative_dispersion_summary(
    *,
    manifest: dict[str, Any],
    eval_dataset_id: str,
    combined_df: pd.DataFrame,
    newly_evaluated_count: int,
    skipped_duplicate_count: int,
    excluded_before_cutoff_count: int,
) -> dict[str, Any]:
    obj_str = str(manifest["objective"])
    horizon_s = int(manifest["horizon_seconds"])
    seed = int(manifest["seed"])
    bench_col_map = (
        {
            "har_vol_300s": "pred_har_vol_300s",
            "trailing_vol_300s": "pred_trailing_vol_300s",
            "historical_mean": "pred_historical_mean",
        }
        if obj_str == "VOLATILITY"
        else {
            "vol_implied_abs_ret_300s": "pred_vol_implied_abs_ret_300s",
            "historical_mean": "pred_historical_mean",
        }
    )

    if combined_df.empty:
        return {
            "frozen_model_id": manifest["frozen_model_id"],
            "objective": obj_str,
            "horizon_seconds": horizon_s,
            "eval_dataset_id": eval_dataset_id,
            "newly_evaluated_count": newly_evaluated_count,
            "skipped_duplicate_count": skipped_duplicate_count,
            "excluded_before_cutoff_count": excluded_before_cutoff_count,
            "total_observations": 0,
            "non_overlapping_observations": 0,
            "distinct_eval_days": 0,
            "sufficient_for_decision": False,
            "status": "NO_POST_CUTOFF_OBSERVATIONS",
            "execution_authority": "NONE",
            "disposition": "NO_DEMONSTRATED_EDGE",
        }

    cum_ts = combined_df["decision_ts"].to_numpy(dtype=np.int64)
    y_true = combined_df["y_true"].to_numpy(dtype=np.float64)
    p_hgb = combined_df["pred_hgb"].to_numpy(dtype=np.float64)
    non_ov_idx = _select_non_overlapping_indices(cum_ts, horizon_s)

    dates = [datetime.fromtimestamp(int(t), tz=UTC).strftime("%Y-%m-%d") for t in cum_ts]
    distinct_days = sorted(set(dates))

    comp_map: dict[str, dict[str, Any]] = {}
    raw_ps: list[float | None] = []
    b_names = list(bench_col_map.keys())
    for b_name, col in bench_col_map.items():
        pb = combined_df[col].to_numpy(dtype=np.float64)
        b_rmse = float(math.sqrt(mean_squared_error(y_true, pb)))
        b_non_rmse = float(math.sqrt(mean_squared_error(y_true[non_ov_idx], pb[non_ov_idx])))
        h_rmse = float(math.sqrt(mean_squared_error(y_true, p_hgb)))
        h_non_rmse = float(math.sqrt(mean_squared_error(y_true[non_ov_idx], p_hgb[non_ov_idx])))
        ci = _block_bootstrap_drmse_ci(
            y_true[non_ov_idx], pb[non_ov_idx], p_hgb[non_ov_idx], seed=seed
        )
        raw_ps.append(
            _paired_non_overlap_sq_error_p(y_true[non_ov_idx], p_hgb[non_ov_idx], pb[non_ov_idx])
        )
        comp_map[b_name] = {
            "rmse": b_rmse,
            "mae": float(mean_absolute_error(y_true, pb)),
            "r2": float(r2_score(y_true, pb)) if np.std(y_true) > 1e-15 else 0.0,
            "non_overlapping_rmse": b_non_rmse,
            "non_overlapping_mae": float(mean_absolute_error(y_true[non_ov_idx], pb[non_ov_idx])),
            "non_overlapping_r2": (
                float(r2_score(y_true[non_ov_idx], pb[non_ov_idx]))
                if np.std(y_true[non_ov_idx]) > 1e-15
                else 0.0
            ),
            "hgb_rmse_reduction_pct": (1.0 - h_rmse / b_rmse) * 100.0 if b_rmse > 0 else 0.0,
            "hgb_non_ov_rmse_reduction_pct": (
                (1.0 - h_non_rmse / b_non_rmse) * 100.0 if b_non_rmse > 0 else 0.0
            ),
            "drmse_95ci": list(ci) if ci is not None else None,
        }

    holm_ps = _holm_adjust(raw_ps)
    for b_name, hp in zip(b_names, holm_ps, strict=True):
        comp_map[b_name]["holm_p"] = hp

    daily_breakdown: list[dict[str, Any]] = []
    for d in distinct_days:
        mask = np.asarray([x == d for x in dates], dtype=bool)
        yd = y_true[mask]
        pd_h = p_hgb[mask]
        daily_breakdown.append({
            "utc_date": d,
            "count": int(np.sum(mask)),
            "hgb_rmse": float(math.sqrt(mean_squared_error(yd, pd_h))),
            "hgb_r2": float(r2_score(yd, pd_h)) if len(yd) > 1 and np.std(yd) > 1e-15 else 0.0,
        })

    mid = len(y_true) // 2
    chronological_halves = [
        {
            "half": idx_h,
            "count": len(y_true[sl]),
            "hgb_rmse": float(math.sqrt(mean_squared_error(y_true[sl], p_hgb[sl]))),
            "hgb_r2": (
                float(r2_score(y_true[sl], p_hgb[sl]))
                if len(y_true[sl]) > 1 and np.std(y_true[sl]) > 1e-15
                else 0.0
            ),
        }
        for idx_h, sl in enumerate((slice(0, mid), slice(mid, len(y_true))))
        if len(y_true[sl]) > 0
    ]

    sufficient = (
        len(distinct_days) >= MIN_FRESH_EVAL_DAYS and len(non_ov_idx) >= MIN_FRESH_NON_OV_OBS
    )
    primary_bench = b_names[0]
    primary_ci = comp_map[primary_bench]["drmse_95ci"]
    primary_p = comp_map[primary_bench]["holm_p"]
    ci_pos = bool(primary_ci is not None and primary_ci[0] > 0.0)
    if not sufficient:
        status = "INSUFFICIENT_FRESH_DATA"
    elif (
        comp_map[primary_bench]["hgb_non_ov_rmse_reduction_pct"] > 0
        and ci_pos
        and (primary_p or 1.0) <= 0.05
    ):
        status = "VALIDATED_NON_DIRECTIONAL_INCREMENTAL_GAIN"
    else:
        status = "NO_INCREMENTAL_GAIN_OVER_BENCHMARK"

    return {
        "frozen_model_id": manifest["frozen_model_id"],
        "objective": obj_str,
        "horizon_seconds": horizon_s,
        "eval_dataset_id": eval_dataset_id,
        "eval_from_ts": int(cum_ts[0]),
        "eval_to_ts": int(cum_ts[-1]),
        "newly_evaluated_count": newly_evaluated_count,
        "skipped_duplicate_count": skipped_duplicate_count,
        "excluded_before_cutoff_count": excluded_before_cutoff_count,
        "total_observations": len(y_true),
        "non_overlapping_observations": len(non_ov_idx),
        "distinct_eval_days": len(distinct_days),
        "distinct_eval_dates": distinct_days,
        "sufficient_for_decision": sufficient,
        "status": status,
        "hgb_metrics": {
            "rmse": float(math.sqrt(mean_squared_error(y_true, p_hgb))),
            "mae": float(mean_absolute_error(y_true, p_hgb)),
            "r2": float(r2_score(y_true, p_hgb)) if np.std(y_true) > 1e-15 else 0.0,
            "non_overlapping_rmse": float(
                math.sqrt(mean_squared_error(y_true[non_ov_idx], p_hgb[non_ov_idx]))
            ),
            "non_overlapping_mae": float(
                mean_absolute_error(y_true[non_ov_idx], p_hgb[non_ov_idx])
            ),
            "non_overlapping_r2": (
                float(r2_score(y_true[non_ov_idx], p_hgb[non_ov_idx]))
                if np.std(y_true[non_ov_idx]) > 1e-15
                else 0.0
            ),
        },
        "benchmark_comparisons": comp_map,
        "daily_breakdown": daily_breakdown,
        "chronological_halves": chronological_halves,
        "execution_authority": "NONE",
        "disposition": "NO_DEMONSTRATED_EDGE",
    }
