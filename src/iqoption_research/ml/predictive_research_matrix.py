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
from sklearn.linear_model import LinearRegression, Ridge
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
from iqoption_research.ml.prediction_evidence import (
    save_regression_predictions_parquet,
    save_trial_predictions_parquet,
)
from iqoption_research.ml.research_engine import (
    DEFAULT_HYPOTHETICAL_PAYOUT,
    DecisionCriteria,
    evaluate_payout_economics,
    paired_baseline_comparison,
)
from iqoption_research.ml.walk_forward import create_model_instance
from iqoption_research.research.high_res_dataset import HighResResearchBundle
from iqoption_research.research.reservations import (
    R3_END,
    R3_START,
    UNCOVERED_END,
    UNCOVERED_START,
)

DEFAULT_MATRIX_DIR: Final[Path] = Path("data/research_matrix")
MAX_FEATURE_LOOKBACK_SECONDS: Final[int] = 900


class ResearchObjective(StrEnum):
    DIRECTIONAL = "DIRECTIONAL"
    VOLATILITY = "VOLATILITY"
    MAGNITUDE_SIGNED = "MAGNITUDE_SIGNED"
    MAGNITUDE_ABS = "MAGNITUDE_ABS"
    EVENT_CONDITIONED = "EVENT_CONDITIONED"


class ResearchOutcomeTier(StrEnum):
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    NO_PREDICTIVE_STRUCTURE_DETECTED = "NO_PREDICTIVE_STRUCTURE_DETECTED"
    NO_INCREMENTAL_IMPROVEMENT = "NO_INCREMENTAL_IMPROVEMENT"
    EXPLORATORY_SIGNAL = "EXPLORATORY_SIGNAL"
    EXPLORATORY_INCREMENTAL_IMPROVEMENT = "EXPLORATORY_INCREMENTAL_IMPROVEMENT"
    DEVELOPMENT_CANDIDATE = "DEVELOPMENT_CANDIDATE"
    READY_FOR_INDEPENDENT_CONFIRMATION = "READY_FOR_INDEPENDENT_CONFIRMATION"
    READY_FOR_FROZEN_VALIDATION = "READY_FOR_FROZEN_VALIDATION"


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
    "ridge",
    "random_forest_regressor",
    "hist_gradient_boosting_regressor",
)

VOLATILITY_BENCHMARKS: Final[tuple[str, ...]] = (
    "historical_mean",
    "trailing_vol_300s",
    "ewma_vol_300s",
    "har_vol_300s",
)

MAGNITUDE_ABS_BENCHMARKS: Final[tuple[str, ...]] = (
    "historical_mean",
    "trailing_abs_ret_300s",
    "rolling_mean_abs_ret_300s",
    "ewma_abs_ret_300s",
    "vol_implied_abs_ret_300s",
)

MAGNITUDE_SIGNED_BENCHMARKS: Final[tuple[str, ...]] = (
    "historical_mean",
    "causal_persistence",
)


def _iso_to_epoch(iso_str: str) -> int:
    return int(datetime.fromisoformat(iso_str).timestamp())


_UNC_START_TS: Final[int] = _iso_to_epoch(UNCOVERED_START)
_UNC_END_TS: Final[int] = _iso_to_epoch(UNCOVERED_END)
_R3_START_TS: Final[int] = _iso_to_epoch(R3_START)
_R3_END_TS: Final[int] = _iso_to_epoch(R3_END)


def _is_window_reservation_eligible(win_start_ts: int, win_end_ts: int) -> bool:
    """Enforce that the entire [feature_start, target_end] window excludes NOV30_UNCOVERED and R3."""
    if win_end_ts > _UNC_START_TS and win_start_ts < _UNC_END_TS:
        return False
    return not (win_end_ts > _R3_START_TS and win_start_ts < _R3_END_TS)


def _select_non_overlapping_indices(ts: np.ndarray, horizon_seconds: int) -> np.ndarray:
    """Deterministically select chronological indices whose [t, t + H] target windows do not overlap."""
    if len(ts) == 0:
        return np.empty(0, dtype=np.int64)
    selected: list[int] = []
    last_ts = -(10**18)
    for idx, t in enumerate(ts):
        ti = int(t)
        if ti - last_ts >= horizon_seconds:
            selected.append(idx)
            last_ts = ti
    return np.asarray(selected, dtype=np.int64)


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
        # Enforce reservation eligibility across the entire [feature_start, target_end] window
        if not _is_window_reservation_eligible(f_ts - 300, f_ts + 30):
            continue
        # Entry candle closes at f_ts (last S5 bar [f_ts - 5, f_ts)); target closes at f_ts + 30
        entry_bar = s5_by_ts.get(f_ts - 5)
        target_bar = s5_by_ts.get(f_ts + 25)
        if entry_bar is None or target_bar is None:
            continue
        # Ensure contiguous future S5 bars (no market closures or missing boundaries in [f_ts, f_ts+30))
        if any(s5_by_ts.get(f_ts + k * 5) is None for k in range(6)):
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


def _s5_log_ret_std(bars: list[Any]) -> float:
    closes = [float(b.close) for b in bars]
    rets = [math.log(closes[k] / closes[k - 1]) for k in range(1, len(closes))]
    return float(np.std(rets, ddof=0))


def _build_m1_based_samples(
    bundle: HighResResearchBundle,
    config: MatrixExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, np.ndarray]]:
    """Build M1+S5 causal features, objective-specific targets, and target-compatible benchmarks."""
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
    bench_lists: dict[str, list[Any]] = {}
    if config.objective == ResearchObjective.VOLATILITY:
        bench_lists = {"trailing_vol_300s": [], "ewma_vol_300s": [], "har_features": []}
    elif config.objective == ResearchObjective.MAGNITUDE_ABS:
        bench_lists = {
            "trailing_abs_ret_300s": [],
            "rolling_mean_abs_ret_300s": [],
            "ewma_abs_ret_300s": [],
            "vol_implied_abs_ret_300s": [],
        }
    elif config.objective == ResearchObjective.MAGNITUDE_SIGNED:
        bench_lists = {"causal_persistence": []}

    for i, m1 in enumerate(bundle.m1_candles):
        if invalid[i]:
            continue
        f_ts = int(m1.to_ts)
        # Feature lookback starts at the shared maximum history window.
        feat_start_ts = (
            f_ts - MAX_FEATURE_LOOKBACK_SECONDS
            if config.objective in {ResearchObjective.VOLATILITY, ResearchObjective.MAGNITUDE_ABS}
            else f_ts - 300
        )
        if not _is_window_reservation_eligible(feat_start_ts, f_ts + horizon_s):
            continue
        target_m1 = m1_by_from.get(f_ts + horizon_s - 60)
        if target_m1 is None:
            continue

        if config.objective in {ResearchObjective.DIRECTIONAL, ResearchObjective.EVENT_CONDITIONED}:
            diff = float(target_m1.close) - float(m1.close)
            if abs(diff) <= 1e-12:
                continue
            targets.append(1.0 if diff > 0 else 0.0)
        elif config.objective == ResearchObjective.MAGNITUDE_SIGNED:
            targets.append(math.log(float(target_m1.close) / float(m1.close)))
            bench_lists["causal_persistence"].append(0.0)
        elif config.objective == ResearchObjective.MAGNITUDE_ABS:
            # Require 12 trailing M1-stepped 300s windows (f_ts - 960 .. f_ts) for identical comparator coverage
            hist_abs: list[float] = []
            missing_hist = False
            for j in range(11, -1, -1):
                end_ts = f_ts - j * 60
                start_ts = end_ts - 300
                b_end = s5_by_from.get(end_ts - 5)
                b_start = s5_by_from.get(start_ts - 5)
                if b_end is None or b_start is None:
                    missing_hist = True
                    break
                hist_abs.append(abs(math.log(float(b_end.close) / float(b_start.close))))
            trail_s5 = [s5_by_from.get(f_ts - 300 + k * 5) for k in range(60)]
            if missing_hist or any(b is None for b in trail_s5):
                continue
            trail_vol_300 = _s5_log_ret_std([b for b in trail_s5 if b is not None])
            ewma_abs = hist_abs[0]
            alpha = 0.15
            for val in hist_abs[1:]:
                ewma_abs = alpha * val + (1.0 - alpha) * ewma_abs
            targets.append(abs(math.log(float(target_m1.close) / float(m1.close))))
            bench_lists["trailing_abs_ret_300s"].append(hist_abs[-1])
            bench_lists["rolling_mean_abs_ret_300s"].append(float(np.mean(hist_abs)))
            bench_lists["ewma_abs_ret_300s"].append(float(ewma_abs))
            # Gaussian i.i.d. 5s-return expectation: E[|sum_1^59 r_k|] = sqrt(2/pi) * sqrt(59) * sigma_5s
            bench_lists["vol_implied_abs_ret_300s"].append(
                math.sqrt(2.0 / math.pi) * math.sqrt(59.0) * trail_vol_300
            )
        elif config.objective == ResearchObjective.VOLATILITY:
            n_s5 = horizon_s // 5
            fut_bars = [s5_by_from.get(f_ts + k * 5) for k in range(n_s5)]
            # Require a contiguous causal lookback shared by all dispersion features.
            past_180 = [
                s5_by_from.get(f_ts - MAX_FEATURE_LOOKBACK_SECONDS + k * 5)
                for k in range(MAX_FEATURE_LOOKBACK_SECONDS // 5)
            ]
            if any(b is None for b in fut_bars) or any(b is None for b in past_180):
                continue
            fut_ok = [b for b in fut_bars if b is not None]
            past_ok = [b for b in past_180 if b is not None]
            rv_60 = _s5_log_ret_std(past_ok[-12:])
            rv_300 = _s5_log_ret_std(past_ok[-60:])
            rv_900 = _s5_log_ret_std(past_ok)
            past_closes = [float(b.close) for b in past_ok]
            past_rets = [
                math.log(past_closes[k] / past_closes[k - 1]) for k in range(1, len(past_closes))
            ]
            lam = 0.94
            ewma_var = past_rets[0] ** 2
            for r in past_rets[1:]:
                ewma_var = lam * ewma_var + (1.0 - lam) * (r**2)
            targets.append(_s5_log_ret_std(fut_ok))
            bench_lists["trailing_vol_300s"].append(rv_300)
            bench_lists["ewma_vol_300s"].append(math.sqrt(max(0.0, ewma_var)))
            bench_lists["har_features"].append([rv_60, rv_300, rv_900])
        keep_idx.append(i)

    idx_arr = np.asarray(keep_idx, dtype=np.int64)
    dtype_y = (
        np.int64
        if config.objective in {ResearchObjective.DIRECTIONAL, ResearchObjective.EVENT_CONDITIONED}
        else np.float64
    )
    benchmarks = {k: np.asarray(v, dtype=np.float64) for k, v in bench_lists.items()}
    return (
        X_all[idx_arr],
        np.asarray(targets, dtype=dtype_y),
        fm.timestamps[idx_arr],
        names,
        benchmarks,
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
        fold_cal_diags: list[dict[str, Any]] = []
        for fold_i in range(config.n_folds):
            tr_end = min_train + fold_i * val_len
            val_start = tr_end + purge
            val_end = n if fold_i == config.n_folds - 1 else min(n, tr_end + val_len)
            if val_start >= val_end - 10:
                continue
            X_tr_raw, y_tr, ts_tr = X[:tr_end], y[:tr_end], ts[:tr_end]
            X_val_raw, y_val, ts_val = (
                X[val_start:val_end],
                y[val_start:val_end],
                ts[val_start:val_end],
            )
            if int(ts_val[0]) - int(ts_tr[-1]) < config.horizon_seconds:
                raise ValueError(
                    f"Train/validation temporal purge violated in fold {fold_i}: "
                    f"gap={int(ts_val[0]) - int(ts_tr[-1])}s < {config.horizon_seconds}s"
                )

            if config.objective == ResearchObjective.EVENT_CONDITIONED and config.event_condition:
                ev_mask = _event_mask_for_fold(X_tr_raw, X_val_raw, names, config.event_condition)
                if int(np.sum(ev_mask)) < 5:
                    continue
                X_val_raw = X_val_raw[ev_mask]
                y_val = y_val[ev_mask]
                ts_val = ts_val[ev_mask]

            # Horizon-dependent purge between model fitting and calibration
            fit_end = max(40, int(0.8 * len(y_tr)) - purge)
            cal_start = fit_end + purge
            scaler = StandardScaler()
            scaler.fit(X_tr_raw[:fit_end])
            X_fit = np.asarray(scaler.transform(X_tr_raw[:fit_end]), dtype=np.float64)
            y_fit = y_tr[:fit_end]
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

            cal_degen_reason: str | None = None
            can_calibrate = (
                config.calibration_method in {"sigmoid", "isotonic"}
                and cal_start <= len(y_tr) - 20
                and len(np.unique(y_tr[cal_start:])) > 1
            )
            if can_calibrate:
                if int(ts_tr[cal_start]) - int(ts_tr[fit_end - 1]) < config.horizon_seconds:
                    raise ValueError(
                        f"Fit/calibration temporal purge violated in fold {fold_i}: "
                        f"gap={int(ts_tr[cal_start]) - int(ts_tr[fit_end - 1])}s < {config.horizon_seconds}s"
                    )
                X_cal = np.asarray(scaler.transform(X_tr_raw[cal_start:]), dtype=np.float64)
                raw_cal = model.predict_proba(X_cal)
                cal = ProbabilityCalibrator(
                    method=(
                        CalibrationMethod.ISOTONIC
                        if config.calibration_method == "isotonic"
                        else CalibrationMethod.SIGMOID
                    )
                )
                cal.fit(raw_cal, y_tr[cal_start:])
                cal_degen_reason = cal.degeneracy_reason
                probs_2d = np.asarray(cal.calibrate(raw_val), dtype=np.float64)
            else:
                probs_2d = np.asarray(raw_val, dtype=np.float64)
            probs = probs_2d[:, 1] if probs_2d.ndim == 2 else probs_2d

            uniq_p = len(np.unique(np.round(probs, 12)))
            p_min, p_max = float(np.min(probs)), float(np.max(probs))
            fold_acc = int(
                np.sum(
                    (probs >= config.confidence_threshold)
                    | (probs <= (1.0 - config.confidence_threshold))
                )
            )
            fold_is_degen = bool(
                cal_degen_reason is not None or uniq_p <= 1 or (p_max - p_min) <= 1e-6
            )
            fold_cal_diags.append({
                "fold": fold_i,
                "fit_count": int(fit_end),
                "cal_count": int(max(0, len(y_tr) - cal_start)) if can_calibrate else 0,
                "val_count": len(y_val),
                "unique_prob_count": uniq_p,
                "min_prob": p_min,
                "max_prob": p_max,
                "accepted_signals": fold_acc,
                "is_degenerate": fold_is_degen,
                "degeneracy_reason": cal_degen_reason
                or ("CONSTANT_PROBABILITY" if uniq_p <= 1 else None),
            })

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

        # Timestamp-interval-based non-overlapping selection (handles irregular event subsets)
        non_ov_idx = _select_non_overlapping_indices(ts_cat, config.horizon_seconds)
        non_ov_auc = (
            float(roc_auc_score(y_cat[non_ov_idx], p_cat[non_ov_idx]))
            if len(non_ov_idx) > 1 and len(np.unique(y_cat[non_ov_idx])) > 1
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
        overall_uniq_p = len(np.unique(np.round(p_cat, 12)))
        model_results.append({
            "model_family": mf,
            "total_observations": len(y_cat),
            "non_overlapping_observations": len(non_ov_idx),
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
            "unique_prob_count": overall_uniq_p,
            "calibration_degenerate": any(d["is_degenerate"] for d in fold_cal_diags),
            "calibration_diagnostics": fold_cal_diags,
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


def _paired_non_overlap_sq_error_p(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> float:
    """Two-sided paired t/z-test p-value on squared-error differences (b - a) over non-overlapping rows."""
    if len(y_true) < 5:
        return 1.0
    diff = (y_true - pred_b) ** 2 - (y_true - pred_a) ** 2
    sd = float(np.std(diff, ddof=1))
    if sd <= 1e-18:
        return 1.0
    se = sd / math.sqrt(len(diff))
    z = float(np.mean(diff)) / se
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _block_bootstrap_drmse_ci(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    *,
    seed: int,
    n_boot: int = 400,
    block_size: int = 12,
) -> tuple[float, float] | None:
    n = len(y_true)
    if n < 10:
        return None
    blk = min(block_size, n)
    n_blocks = max(1, math.ceil(n / blk))
    rng = np.random.default_rng(seed)
    base_sq = (y_true - pred_base) ** 2
    cand_sq = (y_true - pred_cand) ** 2
    diffs = np.empty(n_boot, dtype=np.float64)
    max_start = max(1, n - blk + 1)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:n]
        diffs[b] = math.sqrt(float(np.mean(base_sq[idx]))) - math.sqrt(float(np.mean(cand_sq[idx])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def _evaluate_regression_objective(
    out_dir: Path,
    comp_id: str,
    bundle: HighResResearchBundle,
    config: MatrixExperimentConfig,
    X: np.ndarray,
    y: np.ndarray,
    ts: np.ndarray,
    benchmarks: dict[str, np.ndarray],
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

    if config.objective == ResearchObjective.VOLATILITY:
        bench_names = list(VOLATILITY_BENCHMARKS)
    elif config.objective == ResearchObjective.MAGNITUDE_ABS:
        bench_names = list(MAGNITUDE_ABS_BENCHMARKS)
    else:
        bench_names = list(MAGNITUDE_SIGNED_BENCHMARKS)

    all_models = bench_names + list(REGRESSION_MODELS)
    model_results: list[dict[str, Any]] = []
    fold_bounds: list[dict[str, Any]] = []
    preds_by_model: dict[str, np.ndarray] = {}
    y_eval_ref: np.ndarray | None = None
    ts_eval_ref: np.ndarray | None = None
    f_eval_ref: np.ndarray | None = None

    model_cfg_map: dict[str, dict[str, Any]] = {
        "ridge": {"alpha": 10.0, "random_state": config.seed},
        "random_forest_regressor": {
            "n_estimators": 100,
            "max_depth": 6,
            "random_state": config.seed,
            "n_jobs": 1,
        },
        "hist_gradient_boosting_regressor": {
            "max_depth": 3,
            "max_iter": 100,
            "random_state": config.seed,
        },
        "har_vol_300s": {
            "type": "LinearRegression(rv_60s, rv_300s, rv_900s)",
            "intraday_approx": True,
        },
        "ewma_vol_300s": {"lambda": 0.94},
        "ewma_abs_ret_300s": {"alpha": 0.15, "window_steps": 12},
        "rolling_mean_abs_ret_300s": {"window_steps": 12},
        "vol_implied_abs_ret_300s": {"distributional_assumption": "zero_mean_iid_gaussian_5s"},
    }

    for idx_m, mf in enumerate(all_models, start=1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled by operator.")
        if progress_callback is not None:
            progress_callback(idx_m, len(all_models), mf, config.objective.value)

        all_pred, all_y, all_ts, all_f = [], [], [], []
        per_fold: list[dict[str, Any]] = []
        for fold_i in range(config.n_folds):
            tr_end = min_train + fold_i * val_len
            val_start = tr_end + purge
            val_end = n if fold_i == config.n_folds - 1 else min(n, tr_end + val_len)
            if val_start >= val_end - 10:
                continue
            X_tr_raw, y_tr, ts_tr = X[:tr_end], y[:tr_end], ts[:tr_end]
            X_val_raw, y_val, ts_val = (
                X[val_start:val_end],
                y[val_start:val_end],
                ts[val_start:val_end],
            )
            if int(ts_val[0]) - int(ts_tr[-1]) < config.horizon_seconds:
                raise ValueError(
                    f"Train/validation temporal purge violated in fold {fold_i}: "
                    f"gap={int(ts_val[0]) - int(ts_tr[-1])}s < {config.horizon_seconds}s"
                )

            if mf == "historical_mean":
                preds = np.full(len(y_val), float(np.mean(y_tr)), dtype=np.float64)
            elif mf == "har_vol_300s":
                har_feat = benchmarks["har_features"]
                har_reg = LinearRegression().fit(har_feat[:tr_end], y_tr)
                preds = np.maximum(
                    0.0, np.asarray(har_reg.predict(har_feat[val_start:val_end]), dtype=np.float64)
                )
            elif mf in benchmarks:
                preds = np.asarray(benchmarks[mf][val_start:val_end], dtype=np.float64)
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

            per_fold.append({
                "fold": fold_i,
                "count": len(y_val),
                "rmse": float(math.sqrt(mean_squared_error(y_val, preds))),
                "mae": float(mean_absolute_error(y_val, preds)),
                "r2": float(r2_score(y_val, preds)),
            })
            all_pred.append(preds)
            all_y.append(y_val)
            all_ts.append(ts_val)
            all_f.append(np.full(len(y_val), fold_i, dtype=np.int64))

        pred_cat = np.concatenate(all_pred)
        y_cat = np.concatenate(all_y)
        ts_cat = np.concatenate(all_ts)
        f_cat = np.concatenate(all_f)
        preds_by_model[mf] = pred_cat
        if y_eval_ref is None:
            y_eval_ref, ts_eval_ref, f_eval_ref = y_cat, ts_cat, f_cat
            for fid in sorted({int(f) for f in f_cat}):
                fts = ts_cat[f_cat == fid]
                fold_bounds.append({
                    "fold": fid,
                    "val_start_ts": int(fts[0]),
                    "val_end_ts": int(fts[-1]),
                    "count": len(fts),
                })

        non_ov_idx = _select_non_overlapping_indices(ts_cat, config.horizon_seconds)
        non_ov_rmse = float(math.sqrt(mean_squared_error(y_cat[non_ov_idx], pred_cat[non_ov_idx])))
        non_ov_mae = float(mean_absolute_error(y_cat[non_ov_idx], pred_cat[non_ov_idx]))
        non_ov_r2 = float(r2_score(y_cat[non_ov_idx], pred_cat[non_ov_idx]))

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
            "is_benchmark": mf in bench_names,
            "total_observations": len(y_cat),
            "non_overlapping_observations": len(non_ov_idx),
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "non_overlapping_rmse": non_ov_rmse,
            "non_overlapping_mae": non_ov_mae,
            "non_overlapping_r2": non_ov_r2,
            "sign_accuracy": sign_acc,
            "per_fold": per_fold,
        })

    if y_eval_ref is None or ts_eval_ref is None or f_eval_ref is None:
        raise ValueError("No valid evaluation folds produced for regression objective.")

    non_ov_idx = _select_non_overlapping_indices(ts_eval_ref, config.horizon_seconds)
    # Predefined strongest causal benchmark: lowest non-overlapping OOS RMSE among causal benchmarks
    causal_bench_names = [b for b in bench_names if b != "historical_mean"]
    strongest_causal = min(
        [r for r in model_results if r["model_family"] in causal_bench_names],
        key=lambda r: r["non_overlapping_rmse"],
    )["model_family"]

    # Compute error reductions vs every benchmark + Holm-adjusted paired p-values + block-bootstrap 95% CI
    raw_p_list: list[float | None] = []
    pair_keys: list[tuple[str, str]] = []
    for r in model_results:
        mf = r["model_family"]
        imp_vs_all: dict[str, dict[str, float]] = {}
        for b in bench_names:
            b_res = next(x for x in model_results if x["model_family"] == b)
            imp_vs_all[b] = {
                "rmse_reduction_pct": (1.0 - r["rmse"] / b_res["rmse"]) * 100.0
                if b_res["rmse"] > 0
                else 0.0,
                "mae_reduction_pct": (1.0 - r["mae"] / b_res["mae"]) * 100.0
                if b_res["mae"] > 0
                else 0.0,
                "non_ov_rmse_reduction_pct": (
                    (1.0 - r["non_overlapping_rmse"] / b_res["non_overlapping_rmse"]) * 100.0
                    if b_res["non_overlapping_rmse"] > 0
                    else 0.0
                ),
            }
        r["improvement_vs_benchmarks"] = imp_vs_all
        if mf in REGRESSION_MODELS:
            ci = _block_bootstrap_drmse_ci(
                y_eval_ref[non_ov_idx],
                preds_by_model[strongest_causal][non_ov_idx],
                preds_by_model[mf][non_ov_idx],
                seed=config.seed,
            )
            r["drmse_vs_strongest_causal_95ci"] = list(ci) if ci is not None else None
            for b in causal_bench_names:
                raw_p_list.append(
                    _paired_non_overlap_sq_error_p(
                        y_eval_ref[non_ov_idx],
                        preds_by_model[mf][non_ov_idx],
                        preds_by_model[b][non_ov_idx],
                    )
                )
                pair_keys.append((mf, b))
        else:
            r["drmse_vs_strongest_causal_95ci"] = None

    holm_vals = _holm_adjust(raw_p_list)
    holm_map = {pair_keys[i]: holm_vals[i] for i in range(len(pair_keys))}
    for r in model_results:
        mf = r["model_family"]
        if mf in REGRESSION_MODELS:
            r["holm_p_vs_strongest_causal"] = holm_map.get((mf, strongest_causal))
            r["holm_p_vs_all_causal"] = {b: holm_map[mf, b] for b in causal_bench_names}
        else:
            r["holm_p_vs_strongest_causal"] = None

        # Persist immutable per-observation Parquet evidence + SHA-256 manifest
        p_arr = preds_by_model[mf]
        mean_arr = preds_by_model["historical_mean"]
        strong_arr = preds_by_model[strongest_causal]
        save_regression_predictions_parquet(
            out_dir,
            trial_id=f"{comp_id}_{mf}",
            suite_id=comp_id,
            snapshot_id=bundle.manifest.dataset_id,
            snapshot_sha256=bundle.manifest.manifest_sha256,
            model_family=mf,
            model_config=model_cfg_map.get(mf, {}),
            objective=config.objective.value,
            horizon_seconds=config.horizon_seconds,
            rows=[
                {
                    "decision_ts": int(ts_eval_ref[k]),
                    "target_start_ts": int(ts_eval_ref[k]),
                    "target_end_ts": int(ts_eval_ref[k]) + config.horizon_seconds,
                    "fold": int(f_eval_ref[k]),
                    "y_true": float(y_eval_ref[k]),
                    "y_pred": float(p_arr[k]),
                    "baseline_historical_mean": float(mean_arr[k]),
                    "baseline_strongest_causal": float(strong_arr[k]),
                }
                for k in range(len(ts_eval_ref))
            ],
            fold_boundaries=fold_bounds,
            reservation_classification={
                "source_reservations": bundle.manifest.reservation_breakdown,
                "nov30_uncovered_excluded": True,
                "r3_excluded": True,
            },
        )

    # Day concentration for best learned model vs strongest causal benchmark
    best_learned = min(
        [r for r in model_results if r["model_family"] in REGRESSION_MODELS],
        key=lambda r: r["non_overlapping_rmse"],
    )["model_family"]
    eval_dates = [datetime.fromtimestamp(int(t), tz=UTC).strftime("%Y-%m-%d") for t in ts_eval_ref]
    day_conc: list[dict[str, Any]] = []
    for d_str in sorted(set(eval_dates)):
        d_mask = np.asarray([d == d_str for d in eval_dates], dtype=bool)
        if int(np.sum(d_mask)) < 5:
            continue
        yd = y_eval_ref[d_mask]
        pb = preds_by_model[best_learned][d_mask]
        ps = preds_by_model[strongest_causal][d_mask]
        day_conc.append({
            "utc_date": d_str,
            "count": int(np.sum(d_mask)),
            "best_model_r2": float(r2_score(yd, pb)) if np.std(yd) > 1e-15 else 0.0,
            "strongest_causal_r2": float(r2_score(yd, ps)) if np.std(yd) > 1e-15 else 0.0,
            "best_model_rmse": float(math.sqrt(mean_squared_error(yd, pb))),
            "strongest_causal_rmse": float(math.sqrt(mean_squared_error(yd, ps))),
        })

    return {
        "evaluation_observations": len(y_eval_ref),
        "non_overlapping_observations": len(non_ov_idx),
        "strongest_causal_benchmark": strongest_causal,
        "best_learned_model": best_learned,
        "day_concentration": day_conc,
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
        strongest_name = str(eval_summary.get("strongest_causal_benchmark", "historical_mean"))
        strong_res = next(
            r for r in eval_summary["model_results"] if r["model_family"] == strongest_name
        )
        strong_rmse = float(strong_res.get("non_overlapping_rmse", strong_res["rmse"]))
        learned = [
            r for r in eval_summary["model_results"] if r["model_family"] in REGRESSION_MODELS
        ]
        best_res = min(learned, key=lambda r: float(r.get("non_overlapping_rmse", r["rmse"])))
        best_r2 = float(best_res.get("non_overlapping_r2", best_res["r2"]))
        best_rmse = float(best_res.get("non_overlapping_rmse", best_res["rmse"]))
        holm_p = best_res.get("holm_p_vs_strongest_causal")
        ci = best_res.get("drmse_vs_strongest_causal_95ci")
        ci_positive = bool(ci is not None and len(ci) == 2 and float(ci[0]) > 0.0)
        beats_strongest = best_rmse < strong_rmse and best_r2 > 0.02

        if not beats_strongest:
            tier = ResearchOutcomeTier.NO_INCREMENTAL_IMPROVEMENT
            action = "STOP_NO_INCREMENTAL_GAIN_OVER_CAUSAL_BENCHMARK"
        elif not stat_ready:
            tier = (
                ResearchOutcomeTier.EXPLORATORY_INCREMENTAL_IMPROVEMENT
                if ci_positive
                else ResearchOutcomeTier.INSUFFICIENT_DATA
            )
            action = "EXPLORATORY_NON_DIRECTIONAL_ONLY"
        elif holm_p is not None and float(holm_p) <= 0.05 and ci_positive:
            tier = ResearchOutcomeTier.READY_FOR_FROZEN_VALIDATION
            action = "READY_FOR_FROZEN_FORWARD_VALIDATION_NON_EXECUTABLE"
        else:
            tier = ResearchOutcomeTier.NO_INCREMENTAL_IMPROVEMENT
            action = "STOP_INSUFFICIENT_INCREMENTAL_EVIDENCE"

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
    """Execute one predefined Milestone 6/7 research objective/horizon comparison."""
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
        X, y, ts, names, _ = _build_30s_s5_samples(bundle, include_op_s5=config.include_op_s5)
        benchmarks: dict[str, np.ndarray] = {}
    else:
        X, y, ts, names, benchmarks = _build_m1_based_samples(bundle, config)

    comp_id = f"m6_{config.objective.value.lower()}_{config.horizon_seconds}s_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    out_dir = root / DEFAULT_MATRIX_DIR / comp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if config.objective in {ResearchObjective.DIRECTIONAL, ResearchObjective.EVENT_CONDITIONED}:
        eval_summary = _evaluate_classification_objective(
            out_dir, comp_id, bundle, config, X, y, ts, names, progress_callback, cancel_check
        )
    else:
        eval_summary = _evaluate_regression_objective(
            out_dir, comp_id, bundle, config, X, y, ts, benchmarks, progress_callback, cancel_check
        )

    tier, stopping = _classify_outcome_and_stopping(bundle, config, eval_summary)
    report_path = out_dir / "matrix_report.json"
    report: dict[str, Any] = {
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
    for extra_key in (
        "non_overlapping_observations",
        "strongest_causal_benchmark",
        "best_learned_model",
        "day_concentration",
    ):
        if extra_key in eval_summary:
            report[extra_key] = eval_summary[extra_key]
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
