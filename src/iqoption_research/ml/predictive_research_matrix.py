"""Milestone 6: Alternative prediction target framework, controlled matrix, and stopping rules."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from iqoption_research.ml.calibration.calibrator import CalibrationMethod, ProbabilityCalibrator
from iqoption_research.ml.intraminute_features import (
    S5_FEATURE_NAMES,
    _compute_single_s5_window_vector,
    compute_high_res_features,
)
from iqoption_research.ml.models.baselines import MajorityClassModel
from iqoption_research.ml.multi_asset_comparison import _compute_ece, _holm_adjust
from iqoption_research.ml.prediction_evidence import save_trial_predictions_parquet
from iqoption_research.ml.research_engine import (
    DEFAULT_HYPOTHETICAL_PAYOUT,
    DecisionCriteria,
    evaluate_payout_economics,
    paired_baseline_comparison,
)
from iqoption_research.ml.walk_forward import create_model_instance
from iqoption_research.research.high_res_dataset import HighResResearchBundle

DEFAULT_MATRIX_DIR: Final[Path] = Path("data/research_matrix")


class ResearchObjective(StrEnum):
    DIRECTIONAL = "DIRECTIONAL"
    VOLATILITY = "VOLATILITY"
    MAGNITUDE_SIGNED = "MAGNITUDE_SIGNED"
    MAGNITUDE_ABS = "MAGNITUDE_ABS"
    EVENT_CONDITIONED = "EVENT_CONDITIONED"


class ResearchOutcomeTier(StrEnum):
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    NO_PREDICTIVE_STRUCTURE_DETECTED = "NO_PREDICTIVE_STRUCTURE_DETECTED"
    EXPLORATORY_SIGNAL = "EXPLORATORY_SIGNAL"
    DEVELOPMENT_CANDIDATE = "DEVELOPMENT_CANDIDATE"
    READY_FOR_INDEPENDENT_CONFIRMATION = "READY_FOR_INDEPENDENT_CONFIRMATION"


SUPPORTED_HORIZONS_SECONDS: Final[dict[ResearchObjective, tuple[int, ...]]] = {
    ResearchObjective.DIRECTIONAL: (30, 60, 300, 900),
    ResearchObjective.VOLATILITY: (60, 300, 900),
    ResearchObjective.MAGNITUDE_SIGNED: (60, 300, 900),
    ResearchObjective.MAGNITUDE_ABS: (60, 300, 900),
    ResearchObjective.EVENT_CONDITIONED: (60, 300),
}

PREDEFINED_EVENT_CONDITIONS: Final[tuple[str, ...]] = (
    "VOL_EXPANSION",
    "VOL_COMPRESSION",
    "STRONG_DIRECTIONAL",
    "SHORT_TERM_REVERSAL",
    "TRENDING_REGIME",
    "RANGING_REGIME",
)

CLASSIFICATION_MODELS: Final[tuple[str, ...]] = (
    "majority_class",
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
)

REGRESSION_MODELS: Final[tuple[str, ...]] = (
    "historical_mean",
    "causal_persistence",
    "ridge",
    "random_forest_regressor",
    "hist_gradient_boosting_regressor",
)


@dataclass(frozen=True, slots=True)
class MatrixExperimentConfig:
    """Predefined, leak-free configuration for one Milestone 6 research run."""

    objective: ResearchObjective
    horizon_seconds: int
    event_condition: str | None = None
    include_op_s5: bool = False
    n_folds: int = 3
    calibration_method: str = "sigmoid"
    confidence_threshold: float = 0.55
    payout_rate: float = DEFAULT_HYPOTHETICAL_PAYOUT
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective.value,
            "horizon_seconds": self.horizon_seconds,
            "event_condition": self.event_condition,
            "include_op_s5": self.include_op_s5,
            "n_folds": self.n_folds,
            "calibration_method": self.calibration_method,
            "confidence_threshold": self.confidence_threshold,
            "payout_rate": self.payout_rate,
            "seed": self.seed,
        }


def _build_30s_s5_samples(
    bundle: HighResResearchBundle,
    *,
    include_op_s5: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Build 30s-stepped causal S5 features and 30s binary direction labels."""
    s5_by_ts = {int(c.from_ts): c for c in bundle.s5_candles if c.is_complete}
    op_by_ts = (
        {int(c.from_ts): c for c in bundle.aux_op_s5_candles if c.is_complete}
        if include_op_s5 and bundle.aux_op_s5_candles
        else None
    )
    if not bundle.s5_candles:
        raise ValueError("No S5 candles available for 30s directional objective.")
    min_ts = int(bundle.s5_candles[0].from_ts)
    max_ts = int(bundle.s5_candles[-1].from_ts)
    start_f = ((min_ts + 300 + 29) // 30) * 30

    rows_x: list[list[float]] = []
    rows_y: list[int] = []
    rows_ts: list[int] = []
    names = list(S5_FEATURE_NAMES)
    if op_by_ts is not None:
        names = names + [f"op_{n}" for n in S5_FEATURE_NAMES] + ["op_s5_spot_ret_diff_60s"]

    ret60_idx = S5_FEATURE_NAMES.index("s5_ret_60s")
    for f_ts in range(start_f, max_ts - 30 + 1, 30):
        # Entry candle closes at f_ts (last S5 bar [f_ts - 5, f_ts)); target closes at f_ts + 30
        entry_bar = s5_by_ts.get(f_ts - 5)
        target_bar = s5_by_ts.get(f_ts + 25)
        if entry_bar is None or target_bar is None:
            continue
        if abs(float(target_bar.close) - float(entry_bar.close)) <= 1e-12:
            continue
        bars_60 = [s5_by_ts.get(f_ts - 300 + k * 5) for k in range(60)]
        if any(b is None for b in bars_60):
            continue
        vec = _compute_single_s5_window_vector([b for b in bars_60 if b is not None])
        if vec is None:
            continue
        if op_by_ts is not None:
            op_60 = [op_by_ts.get(f_ts - 300 + k * 5) for k in range(60)]
            if any(b is None for b in op_60):
                continue
            op_vec = _compute_single_s5_window_vector([b for b in op_60 if b is not None])
            if op_vec is None:
                continue
            vec = vec + op_vec + [op_vec[ret60_idx] - vec[ret60_idx]]
        rows_x.append(vec)
        rows_y.append(1 if float(target_bar.close) > float(entry_bar.close) else 0)
        rows_ts.append(f_ts)

    X = np.asarray(rows_x, dtype=np.float64)
    y = np.asarray(rows_y, dtype=np.int64)
    ts = np.asarray(rows_ts, dtype=np.int64)
    return X, y, ts, names, np.zeros(len(y), dtype=np.float64)


def _build_m1_based_samples(
    bundle: HighResResearchBundle,
    config: MatrixExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Build M1+S5 causal features and objective-specific targets for 60s/300s/900s."""
    fm = compute_high_res_features(bundle)
    use_c = bool(
        config.include_op_s5 and fm.arm_c_features is not None and fm.arm_c_warmup_mask is not None
    )
    X_all = fm.arm_c_features if use_c and fm.arm_c_features is not None else fm.arm_b_features
    names = list(fm.arm_c_names if use_c and fm.arm_c_names is not None else fm.arm_b_names)
    invalid = fm.warmup_mask | (
        fm.arm_c_warmup_mask if use_c and fm.arm_c_warmup_mask is not None else False
    )

    m1_by_from = {int(c.from_ts): c for c in bundle.m1_candles}
    s5_by_from = {int(c.from_ts): c for c in bundle.s5_candles if c.is_complete}
    horizon_s = int(config.horizon_seconds)

    keep_idx: list[int] = []
    targets: list[float] = []
    pers_base: list[float] = []

    rv60_col = names.index("s5_realized_vol_60s") if "s5_realized_vol_60s" in names else 0

    for i, m1 in enumerate(bundle.m1_candles):
        if invalid[i]:
            continue
        f_ts = int(m1.to_ts)
        # Target M1 candle ends at f_ts + horizon_s -> its from_ts is f_ts + horizon_s - 60
        target_m1 = m1_by_from.get(f_ts + horizon_s - 60)
        if target_m1 is None:
            continue
        if config.objective in {ResearchObjective.DIRECTIONAL, ResearchObjective.EVENT_CONDITIONED}:
            diff = float(target_m1.close) - float(m1.close)
            if abs(diff) <= 1e-12:
                continue
            targets.append(1.0 if diff > 0 else 0.0)
            pers_base.append(0.5)
        elif config.objective == ResearchObjective.MAGNITUDE_SIGNED:
            targets.append(math.log(float(target_m1.close) / float(m1.close)))
            pers_base.append(0.0)
        elif config.objective == ResearchObjective.MAGNITUDE_ABS:
            targets.append(abs(math.log(float(target_m1.close) / float(m1.close))))
            pers_base.append(float(X_all[i, rv60_col]))
        elif config.objective == ResearchObjective.VOLATILITY:
            n_s5 = horizon_s // 5
            fut_bars = [s5_by_from.get(f_ts + k * 5) for k in range(n_s5)]
            if any(b is None for b in fut_bars):
                continue
            fut_closes = [float(b.close) for b in fut_bars if b is not None]
            fut_rets = [
                math.log(fut_closes[k] / fut_closes[k - 1]) for k in range(1, len(fut_closes))
            ]
            targets.append(float(np.std(fut_rets, ddof=0)))
            pers_base.append(float(X_all[i, rv60_col]))
        keep_idx.append(i)

    idx_arr = np.asarray(keep_idx, dtype=np.int64)
    dtype_y = (
        np.int64
        if config.objective in {ResearchObjective.DIRECTIONAL, ResearchObjective.EVENT_CONDITIONED}
        else np.float64
    )
    return (
        X_all[idx_arr],
        np.asarray(targets, dtype=dtype_y),
        fm.timestamps[idx_arr],
        names,
        np.asarray(pers_base, dtype=np.float64),
    )


def _event_mask_for_fold(
    X_tr: np.ndarray,
    X_val: np.ndarray,
    names: list[str],
    condition: str,
) -> np.ndarray:
    """Compute causal event mask on validation rows using fixed or train-only quantiles."""
    if condition == "VOL_EXPANSION":
        col = names.index("s5_range_expansion_ratio")
        return X_val[:, col] >= 1.5
    if condition == "VOL_COMPRESSION":
        col = names.index("s5_range_expansion_ratio")
        return X_val[:, col] <= 0.7
    if condition == "STRONG_DIRECTIONAL":
        col = names.index("s5_ret_60s")
        thresh = float(np.quantile(np.abs(X_tr[:, col]), 0.75))
        return np.abs(X_val[:, col]) >= thresh
    if condition == "SHORT_TERM_REVERSAL":
        col = names.index("s5_reversal_freq_60s")
        return X_val[:, col] >= 0.45
    if condition == "TRENDING_REGIME":
        col = names.index("s5_path_efficiency_60s")
        return X_val[:, col] >= 0.55
    if condition == "RANGING_REGIME":
        col = names.index("s5_path_efficiency_60s")
        return X_val[:, col] < 0.35
    raise ValueError(f"Unsupported event condition: {condition}")


def _evaluate_classification_objective(
    out_dir: Path,
    comp_id: str,
    bundle: HighResResearchBundle,
    config: MatrixExperimentConfig,
    X: np.ndarray,
    y: np.ndarray,
    ts: np.ndarray,
    names: list[str],
    progress_callback: Callable[[int, int, str, str], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> dict[str, Any]:
    n = len(y)
    step_s = 30 if config.horizon_seconds == 30 else 60
    horizon_bars = max(1, config.horizon_seconds // step_s)
    purge = horizon_bars + 5
    min_train = max(150, int(0.30 * n)) if n >= 500 else max(80, int(0.40 * n))
    avail = n - min_train
    if avail < config.n_folds * 25:
        raise ValueError(f"Insufficient eligible samples ({n}) for {config.n_folds} folds.")
    val_len = avail // config.n_folds

    model_results: list[dict[str, Any]] = []
    probs_by_model: dict[str, np.ndarray] = {}
    y_eval_ref: np.ndarray | None = None
    ts_eval_ref: np.ndarray | None = None
    fold_bounds: list[dict[str, Any]] = []

    for idx_m, mf in enumerate(CLASSIFICATION_MODELS, start=1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled by operator.")
        if progress_callback is not None:
            progress_callback(idx_m, len(CLASSIFICATION_MODELS), mf, config.objective.value)

        all_p, all_y, all_ts, all_f, all_base = [], [], [], [], []
        for fold_i in range(config.n_folds):
            tr_end = min_train + fold_i * val_len
            val_start = tr_end + purge
            val_end = n if fold_i == config.n_folds - 1 else min(n, tr_end + val_len)
            if val_start >= val_end - 10:
                continue
            X_tr_raw, y_tr = X[:tr_end], y[:tr_end]
            X_val_raw, y_val, ts_val = (
                X[val_start:val_end],
                y[val_start:val_end],
                ts[val_start:val_end],
            )

            if config.objective == ResearchObjective.EVENT_CONDITIONED and config.event_condition:
                ev_mask = _event_mask_for_fold(X_tr_raw, X_val_raw, names, config.event_condition)
                if int(np.sum(ev_mask)) < 5:
                    continue
                X_val_raw = X_val_raw[ev_mask]
                y_val = y_val[ev_mask]
                ts_val = ts_val[ev_mask]

            cal_split = max(40, int(0.8 * len(y_tr)))
            if cal_split >= len(y_tr) - 15:
                cal_split = len(y_tr)
            scaler = StandardScaler()
            scaler.fit(X_tr_raw[:cal_split])
            X_fit = np.asarray(scaler.transform(X_tr_raw[:cal_split]), dtype=np.float64)
            y_fit = y_tr[:cal_split]
            X_val = np.asarray(scaler.transform(X_val_raw), dtype=np.float64)

            if mf == "hist_gradient_boosting":
                model: Any = HistGradientBoostingClassifier(
                    max_depth=3, max_iter=100, random_state=config.seed
                )
                model.fit(X_fit, y_fit)
                raw_val = model.predict_proba(X_val)
            else:
                model = create_model_instance(mf, {"random_state": config.seed})
                model.fit(X_fit, y_fit, feature_names=names)
                raw_val = model.predict_proba(X_val)

            if config.calibration_method in {"sigmoid", "isotonic"} and cal_split < len(y_tr) - 15:
                X_cal = np.asarray(scaler.transform(X_tr_raw[cal_split:]), dtype=np.float64)
                raw_cal = model.predict_proba(X_cal)
                cal = ProbabilityCalibrator(
                    method=(
                        CalibrationMethod.ISOTONIC
                        if config.calibration_method == "isotonic"
                        else CalibrationMethod.SIGMOID
                    )
                )
                cal.fit(raw_cal, y_tr[cal_split:])
                probs_2d = np.asarray(cal.calibrate(raw_val), dtype=np.float64)
            else:
                probs_2d = np.asarray(raw_val, dtype=np.float64)
            probs = probs_2d[:, 1] if probs_2d.ndim == 2 else probs_2d

            base_m = MajorityClassModel().fit(X_fit, y_fit, feature_names=names)
            bp_2d = np.asarray(base_m.predict_proba(X_val), dtype=np.float64)
            bp = bp_2d[:, 1] if bp_2d.ndim == 2 else bp_2d
            all_p.append(probs)
            all_y.append(y_val)
            all_ts.append(ts_val)
            all_f.append(np.full(len(y_val), fold_i, dtype=np.int64))
            all_base.append((bp >= 0.5).astype(np.int64))

        if not all_p:
            raise ValueError("No valid evaluation folds produced for objective/condition.")
        p_cat = np.concatenate(all_p)
        y_cat = np.concatenate(all_y)
        ts_cat = np.concatenate(all_ts)
        f_cat = np.concatenate(all_f)
        b_cat = np.concatenate(all_base)
        probs_by_model[mf] = p_cat
        if y_eval_ref is None:
            y_eval_ref, ts_eval_ref = y_cat, ts_cat
            for fid in sorted({int(f) for f in f_cat}):
                fts = ts_cat[f_cat == fid]
                fold_bounds.append({
                    "fold": fid,
                    "val_start_ts": int(fts[0]),
                    "val_end_ts": int(fts[-1]),
                    "count": len(fts),
                })

        # Non-overlapping sensitivity check (every k-th bar where k = horizon_bars)
        stride = max(1, horizon_bars)
        non_ov_auc = (
            float(roc_auc_score(y_cat[::stride], p_cat[::stride]))
            if len(np.unique(y_cat[::stride])) > 1
            else 0.5
        )
        payout = evaluate_payout_economics(
            y_true=y_cat,
            p_up=p_cat,
            fold_ids=f_cat,
            selective_threshold=config.confidence_threshold,
            payout_rate=config.payout_rate,
        )
        decisive = (p_cat >= config.confidence_threshold) | (
            p_cat <= (1.0 - config.confidence_threshold)
        )
        matched_base = (
            float(np.mean(b_cat[decisive] == y_cat[decisive]))
            if int(np.sum(decisive)) > 0
            else float(np.mean(b_cat == y_cat))
        )
        auc = float(roc_auc_score(y_cat, p_cat)) if len(np.unique(y_cat)) > 1 else 0.5
        ll = float(log_loss(y_cat, np.clip(p_cat, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        brier = float(brier_score_loss(y_cat, p_cat))
        ece = _compute_ece(y_cat, p_cat)

        # Save per-observation predictions
        save_trial_predictions_parquet(
            out_dir,
            trial_id=f"{comp_id}_{mf}",
            suite_id=comp_id,
            snapshot_id=bundle.manifest.dataset_id,
            snapshot_sha256=bundle.manifest.manifest_sha256,
            partition_manifest_id="milestone6_matrix",
            model_family=mf,
            feature_set=f"{config.objective.value}_{config.horizon_seconds}s",
            horizon_bars=horizon_bars,
            calibration_method=config.calibration_method,
            confidence_threshold=config.confidence_threshold,
            rows=[
                {
                    "decision_ts": int(ts_cat[k]),
                    "y_true": int(y_cat[k]),
                    "calibrated_prob_up": float(p_cat[k]),
                    "accepted": bool(decisive[k]),
                    "fold": int(f_cat[k]),
                    "baseline_direction": "UP" if int(b_cat[k]) == 1 else "DOWN",
                }
                for k in range(len(ts_cat))
            ],
            fold_boundaries=fold_bounds,
        )
        model_results.append({
            "model_family": mf,
            "total_observations": len(y_cat),
            "accepted_signals": payout.accepted_signals,
            "coverage": payout.coverage,
            "roc_auc": auc,
            "non_overlapping_roc_auc": non_ov_auc,
            "log_loss": ll,
            "brier_score": brier,
            "calibration_ece": ece,
            "decisive_win_rate": float(payout.decisive_win_rate or 0.0),
            "expected_value_at_payout": float(payout.expected_value_per_signal or 0.0),
            "matched_baseline_accuracy": matched_base,
            "fold_stability_ratio": payout.fold_stability_ratio,
        })

    if y_eval_ref is None or ts_eval_ref is None:
        raise ValueError("No valid evaluation folds produced for objective.")
    base_probs = probs_by_model["majority_class"]
    raw_p: list[float | None] = []
    for r in model_results:
        if r["model_family"] == "majority_class":
            raw_p.append(None)
        else:
            cand_p = probs_by_model[r["model_family"]]
            p_val = paired_baseline_comparison(
                y_true=y_eval_ref,
                cand_pred=(cand_p >= 0.5).astype(np.int64),
                cand_prob=cand_p,
                base_pred=(base_probs >= 0.5).astype(np.int64),
                base_prob=base_probs,
                timestamps=ts_eval_ref,
            ).approx_two_sided_p
            raw_p.append(p_val)
    adj_p = _holm_adjust(raw_p)
    for r, rp, ap in zip(model_results, raw_p, adj_p, strict=True):
        r["raw_p_vs_baseline"] = rp
        r["holm_p_vs_baseline"] = ap

    return {
        "evaluation_observations": len(y_eval_ref),
        "fold_boundaries": fold_bounds,
        "model_results": model_results,
    }


def _evaluate_regression_objective(
    config: MatrixExperimentConfig,
    X: np.ndarray,
    y: np.ndarray,
    ts: np.ndarray,
    pers_base: np.ndarray,
    progress_callback: Callable[[int, int, str, str], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> dict[str, Any]:
    n = len(y)
    horizon_bars = max(1, config.horizon_seconds // 60)
    purge = horizon_bars + 5
    min_train = max(150, int(0.30 * n)) if n >= 500 else max(80, int(0.40 * n))
    avail = n - min_train
    if avail < config.n_folds * 25:
        raise ValueError(f"Insufficient eligible samples ({n}) for {config.n_folds} folds.")
    val_len = avail // config.n_folds

    model_results: list[dict[str, Any]] = []
    fold_bounds: list[dict[str, Any]] = []
    eval_n = 0

    for idx_m, mf in enumerate(REGRESSION_MODELS, start=1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled by operator.")
        if progress_callback is not None:
            progress_callback(idx_m, len(REGRESSION_MODELS), mf, config.objective.value)

        all_pred, all_y, all_ts, all_f = [], [], [], []
        for fold_i in range(config.n_folds):
            tr_end = min_train + fold_i * val_len
            val_start = tr_end + purge
            val_end = n if fold_i == config.n_folds - 1 else min(n, tr_end + val_len)
            if val_start >= val_end - 10:
                continue
            X_tr_raw, y_tr = X[:tr_end], y[:tr_end]
            X_val_raw, y_val, ts_val = (
                X[val_start:val_end],
                y[val_start:val_end],
                ts[val_start:val_end],
            )

            if mf == "historical_mean":
                preds = np.full(len(y_val), float(np.mean(y_tr)), dtype=np.float64)
            elif mf == "causal_persistence":
                preds = pers_base[val_start:val_end]
            else:
                scaler = StandardScaler()
                X_tr = np.asarray(scaler.fit_transform(X_tr_raw), dtype=np.float64)
                X_val = np.asarray(scaler.transform(X_val_raw), dtype=np.float64)
                if mf == "ridge":
                    reg: Any = Ridge(alpha=10.0, random_state=config.seed)
                elif mf == "random_forest_regressor":
                    reg = RandomForestRegressor(
                        n_estimators=100, max_depth=6, random_state=config.seed, n_jobs=1
                    )
                else:
                    reg = HistGradientBoostingRegressor(
                        max_depth=3, max_iter=100, random_state=config.seed
                    )
                reg.fit(X_tr, y_tr)
                preds = np.asarray(reg.predict(X_val), dtype=np.float64)

            all_pred.append(preds)
            all_y.append(y_val)
            all_ts.append(ts_val)
            all_f.append(np.full(len(y_val), fold_i, dtype=np.int64))

        pred_cat = np.concatenate(all_pred)
        y_cat = np.concatenate(all_y)
        ts_cat = np.concatenate(all_ts)
        f_cat = np.concatenate(all_f)
        eval_n = len(y_cat)
        if not fold_bounds:
            for fid in sorted({int(f) for f in f_cat}):
                fts = ts_cat[f_cat == fid]
                fold_bounds.append({
                    "fold": fid,
                    "val_start_ts": int(fts[0]),
                    "val_end_ts": int(fts[-1]),
                    "count": len(fts),
                })

        rmse = float(math.sqrt(mean_squared_error(y_cat, pred_cat)))
        mae = float(mean_absolute_error(y_cat, pred_cat))
        r2 = float(r2_score(y_cat, pred_cat))
        sign_acc = (
            float(np.mean((pred_cat >= 0.0) == (y_cat >= 0.0)))
            if config.objective == ResearchObjective.MAGNITUDE_SIGNED
            else None
        )
        model_results.append({
            "model_family": mf,
            "total_observations": eval_n,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "sign_accuracy": sign_acc,
        })

    return {
        "evaluation_observations": eval_n,
        "fold_boundaries": fold_bounds,
        "model_results": model_results,
    }


def _classify_outcome_and_stopping(
    bundle: HighResResearchBundle,
    config: MatrixExperimentConfig,
    eval_summary: dict[str, Any],
) -> tuple[ResearchOutcomeTier, dict[str, Any]]:
    suff = bundle.manifest.sufficiency
    stat_ready = bool(suff.get("statistical_evaluation_ready", False))
    conf_ready = bool(suff.get("independent_confirmation_ready", False))
    criteria = DecisionCriteria()
    break_even = 1.0 / (1.0 + config.payout_rate)

    if config.objective in {ResearchObjective.DIRECTIONAL, ResearchObjective.EVENT_CONDITIONED}:
        cands = [r for r in eval_summary["model_results"] if r["model_family"] != "majority_class"]
        any_cand = any(
            r["accepted_signals"] >= criteria.min_accepted_signals
            and r["decisive_win_rate"] >= criteria.min_accuracy
            and r["decisive_win_rate"] > break_even
            and r["expected_value_at_payout"] >= criteria.min_ev_per_signal
            and (r["decisive_win_rate"] - r["matched_baseline_accuracy"]) * 100.0
            >= criteria.min_baseline_improvement_pct
            and r["calibration_ece"] <= criteria.max_ece
            and r["fold_stability_ratio"] >= criteria.min_fold_stability
            and r.get("holm_p_vs_baseline") is not None
            and r["holm_p_vs_baseline"] <= 0.05
            for r in cands
        )
        any_expl = any(
            r["roc_auc"] >= 0.53
            and r.get("holm_p_vs_baseline") is not None
            and r["holm_p_vs_baseline"] <= 0.05
            for r in cands
        )
        if not stat_ready:
            tier = (
                ResearchOutcomeTier.EXPLORATORY_SIGNAL
                if any_expl
                else ResearchOutcomeTier.INSUFFICIENT_DATA
            )
            action = "COLLECT_MORE_DAYS_BEFORE_PROMOTION" if not any_cand else "COLLECT_MORE_DAYS"
        elif any_cand:
            tier = (
                ResearchOutcomeTier.READY_FOR_INDEPENDENT_CONFIRMATION
                if conf_ready
                else ResearchOutcomeTier.DEVELOPMENT_CANDIDATE
            )
            action = "ADVANCE_TO_VALIDATION"
        else:
            tier = ResearchOutcomeTier.NO_PREDICTIVE_STRUCTURE_DETECTED
            action = "STOP_HYPOTHESIS_NO_EDGE"
    else:
        base_rmse = next(
            r["rmse"]
            for r in eval_summary["model_results"]
            if r["model_family"] == "historical_mean"
        )
        best_r2 = max(
            r["r2"]
            for r in eval_summary["model_results"]
            if r["model_family"] not in {"historical_mean", "causal_persistence"}
        )
        best_rmse = min(
            r["rmse"]
            for r in eval_summary["model_results"]
            if r["model_family"] not in {"historical_mean", "causal_persistence"}
        )
        if not stat_ready:
            tier = (
                ResearchOutcomeTier.EXPLORATORY_SIGNAL
                if best_r2 > 0.02 and best_rmse < base_rmse
                else ResearchOutcomeTier.INSUFFICIENT_DATA
            )
            action = "EXPLORATORY_NON_DIRECTIONAL_ONLY"
        elif best_r2 > 0.02 and best_rmse < base_rmse:
            tier = ResearchOutcomeTier.EXPLORATORY_SIGNAL
            action = "NON_DIRECTIONAL_STRUCTURE_ONLY_NOT_EXECUTABLE"
        else:
            tier = ResearchOutcomeTier.NO_PREDICTIVE_STRUCTURE_DETECTED
            action = "STOP_HYPOTHESIS_NO_EDGE"

    stopping = {
        "stopping_action": action,
        "repeat_unchanged_permitted": False,
        "additional_data_justified": not stat_ready,
        "note": (
            "Volatility/magnitude predictability is NOT directional predictability or binary-option edge."
            if config.objective
            not in {ResearchObjective.DIRECTIONAL, ResearchObjective.EVENT_CONDITIONED}
            else "Directional candidate promotion requires DecisionCriteria + statistical_evaluation_ready."
        ),
    }
    return tier, stopping


def run_predictive_research_matrix_item(
    root: Path,
    bundle: HighResResearchBundle,
    config: MatrixExperimentConfig,
    *,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute one predefined Milestone 6 research objective/horizon comparison."""
    allowed_h = SUPPORTED_HORIZONS_SECONDS[config.objective]
    if config.horizon_seconds not in allowed_h:
        raise ValueError(
            f"Unsupported horizon {config.horizon_seconds}s for {config.objective.value}; allowed={allowed_h}"
        )
    if (
        config.objective == ResearchObjective.EVENT_CONDITIONED
        and config.event_condition not in PREDEFINED_EVENT_CONDITIONS
    ):
        raise ValueError(
            f"Invalid event_condition {config.event_condition!r}; allowed={PREDEFINED_EVENT_CONDITIONS}"
        )

    if config.objective == ResearchObjective.DIRECTIONAL and config.horizon_seconds == 30:
        X, y, ts, names, pers_base = _build_30s_s5_samples(
            bundle, include_op_s5=config.include_op_s5
        )
    else:
        X, y, ts, names, pers_base = _build_m1_based_samples(bundle, config)

    comp_id = f"m6_{config.objective.value.lower()}_{config.horizon_seconds}s_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    out_dir = root / DEFAULT_MATRIX_DIR / comp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if config.objective in {ResearchObjective.DIRECTIONAL, ResearchObjective.EVENT_CONDITIONED}:
        eval_summary = _evaluate_classification_objective(
            out_dir, comp_id, bundle, config, X, y, ts, names, progress_callback, cancel_check
        )
    else:
        eval_summary = _evaluate_regression_objective(
            config, X, y, ts, pers_base, progress_callback, cancel_check
        )

    tier, stopping = _classify_outcome_and_stopping(bundle, config, eval_summary)
    report_path = out_dir / "matrix_report.json"
    report = {
        "comparison_id": comp_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset_id": bundle.manifest.dataset_id,
        "target_symbol": bundle.manifest.target_symbol,
        "config": config.to_dict(),
        "eligible_observations": len(y),
        "evaluation_observations": eval_summary["evaluation_observations"],
        "fold_boundaries": eval_summary["fold_boundaries"],
        "sufficiency": bundle.manifest.sufficiency,
        "outcome_tier": tier.value,
        "stopping_rule": stopping,
        "model_results": eval_summary["model_results"],
        "report_path": str(report_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
