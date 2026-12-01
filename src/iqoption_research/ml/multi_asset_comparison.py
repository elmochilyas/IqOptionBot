"""Controlled Arm A vs Arm B multi-asset research comparison (Milestone 4, Workstream E).

Compares:
- Arm A: Existing EURUSD-only causal features.
- Arm B: Identical EURUSD features + synchronized cross-asset features.

Both arms use identical eligible evaluation timestamps, target labels, horizon,
chronological walk-forward partitions, model family, hyperparameters, calibration
protocol, confidence threshold, and evaluation criteria.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from iqoption_research.ml.calibration.calibrator import CalibrationMethod, ProbabilityCalibrator
from iqoption_research.ml.cross_asset_features import compute_cross_asset_features
from iqoption_research.ml.models.baselines import MajorityClassModel
from iqoption_research.ml.prediction_evidence import save_trial_predictions_parquet
from iqoption_research.ml.research_engine import (
    DEFAULT_HYPOTHETICAL_PAYOUT,
    ResearchDecision,
    evaluate_payout_economics,
    paired_baseline_comparison,
)
from iqoption_research.ml.targets import TargetSpec, TargetType, generate_targets
from iqoption_research.ml.targets.specs import TiePolicy
from iqoption_research.ml.walk_forward import create_model_instance
from iqoption_research.research.multi_asset_dataset import AlignedMultiAssetBundle

DEFAULT_COMPARISON_DIR: Final[Path] = Path("data/multi_asset_comparisons")
SUPPORTED_COMPARISON_FAMILIES: Final[tuple[str, ...]] = (
    "logistic_regression",
    "random_forest",
)


@dataclass(frozen=True, slots=True)
class ArmEvaluationMetrics:
    """Evaluation metrics for one arm (Arm A or Arm B) of a controlled comparison."""

    arm_name: str
    model_family: str
    total_observations: int
    accepted_signals: int
    coverage: float
    roc_auc: float
    log_loss_value: float
    brier_score: float
    calibration_ece: float
    decisive_win_rate: float
    expected_value_at_payout: float
    matched_baseline_accuracy: float
    positive_fold_count: int
    total_folds: int
    fold_stability_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ControlledComparisonRow:
    """Paired Arm A vs Arm B comparison for one model family."""

    model_family: str
    arm_a: ArmEvaluationMetrics
    arm_b: ArmEvaluationMetrics
    delta_auc: float
    delta_log_loss: float  # negative means Arm B improved (lower log loss)
    delta_brier: float  # negative means Arm B improved (lower brier)
    delta_ev: float
    paired_arm_b_vs_a: dict[str, Any]
    holm_adjusted_p: float | None
    statistically_significant_holm: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_family": self.model_family,
            "arm_a": self.arm_a.to_dict(),
            "arm_b": self.arm_b.to_dict(),
            "delta_auc": self.delta_auc,
            "delta_log_loss": self.delta_log_loss,
            "delta_brier": self.delta_brier,
            "delta_ev": self.delta_ev,
            "paired_arm_b_vs_a": self.paired_arm_b_vs_a,
            "holm_adjusted_p": self.holm_adjusted_p,
            "statistically_significant_holm": self.statistically_significant_holm,
        }


@dataclass(frozen=True, slots=True)
class ControlledMultiAssetComparisonReport:
    """Full report for a predefined Arm A vs Arm B comparison family."""

    comparison_id: str
    hypothesis_id: str
    aligned_dataset_id: str
    created_at_utc: str
    horizon_bars: int
    calibration_method: str
    confidence_threshold: float
    payout_rate: float
    eligible_observations: int
    predefined_family: tuple[str, ...]
    rows: tuple[ControlledComparisonRow, ...]
    verdict: str
    genuine_execution_disabled: bool
    output_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "hypothesis_id": self.hypothesis_id,
            "aligned_dataset_id": self.aligned_dataset_id,
            "created_at_utc": self.created_at_utc,
            "horizon_bars": self.horizon_bars,
            "calibration_method": self.calibration_method,
            "confidence_threshold": self.confidence_threshold,
            "payout_rate": self.payout_rate,
            "eligible_observations": self.eligible_observations,
            "predefined_family": list(self.predefined_family),
            "rows": [r.to_dict() for r in self.rows],
            "verdict": self.verdict,
            "genuine_execution_disabled": self.genuine_execution_disabled,
            "output_dir": self.output_dir,
        }


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi) if b == n_bins - 1 else (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / len(y_true)) * abs(
                float(np.mean(y_true[mask])) - float(np.mean(probs[mask]))
            )
    return float(ece)


def _holm_adjust(p_values: list[float | None]) -> list[float | None]:
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None and not math.isnan(p)]
    if not indexed:
        return [None] * len(p_values)
    indexed.sort(key=lambda pair: pair[1])
    m = len(indexed)
    adjusted: list[float | None] = [None] * len(p_values)
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _walk_forward_arm(
    X: np.ndarray,
    y: np.ndarray,
    ts: np.ndarray,
    feature_names: list[str],
    *,
    model_family: str,
    n_folds: int,
    horizon_bars: int,
    calibration_method: str,
    seed: int,
    hyperparameters: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run chronological walk-forward on pre-aligned eligible samples."""
    n = len(y)
    min_train = max(200, int(0.30 * n)) if n >= 700 else max(100, int(0.40 * n))
    avail_val = n - min_train
    if avail_val < n_folds * 30:
        raise ValueError(f"Insufficient eligible samples ({n}) for {n_folds}-fold comparison.")
    val_len = avail_val // n_folds
    purge = horizon_bars + 5

    all_probs: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_ts: list[np.ndarray] = []
    all_folds: list[np.ndarray] = []
    all_base_dir: list[np.ndarray] = []

    hp = {"random_state": seed, **(hyperparameters or {})}

    for fold_i in range(n_folds):
        tr_end = min_train + fold_i * val_len
        val_start = tr_end + purge
        val_end = n if fold_i == n_folds - 1 else min(n, tr_end + val_len)
        if val_start >= val_end - 10:
            continue

        X_tr_raw, y_tr = X[:tr_end], y[:tr_end]
        X_val_raw, y_val, ts_val = X[val_start:val_end], y[val_start:val_end], ts[val_start:val_end]

        cal_split = max(50, int(0.8 * len(y_tr)))
        if cal_split >= len(y_tr) - 20:
            cal_split = len(y_tr)

        scaler = StandardScaler()
        scaler.fit(X_tr_raw[:cal_split])
        X_fit = np.asarray(scaler.transform(X_tr_raw[:cal_split]), dtype=np.float64)
        y_fit = y_tr[:cal_split]
        X_val = np.asarray(scaler.transform(X_val_raw), dtype=np.float64)

        model = create_model_instance(model_family, hp)
        model.fit(X_fit, y_fit, feature_names=feature_names)
        raw_val_probs = model.predict_proba(X_val)

        if calibration_method.lower() in {"sigmoid", "isotonic"} and cal_split < len(y_tr) - 20:
            X_cal = np.asarray(scaler.transform(X_tr_raw[cal_split:]), dtype=np.float64)
            y_cal = y_tr[cal_split:]
            raw_cal = model.predict_proba(X_cal)
            method = (
                CalibrationMethod.ISOTONIC
                if calibration_method.lower() == "isotonic"
                else CalibrationMethod.SIGMOID
            )
            cal = ProbabilityCalibrator(method=method)
            cal.fit(raw_cal, y_cal)
            probs_2d = np.asarray(cal.calibrate(raw_val_probs), dtype=np.float64)
        else:
            probs_2d = np.asarray(raw_val_probs, dtype=np.float64)

        probs = probs_2d[:, 1] if probs_2d.ndim == 2 else probs_2d

        base_model = MajorityClassModel().fit(X_fit, y_fit, feature_names=feature_names)
        base_probs_2d = np.asarray(base_model.predict_proba(X_val), dtype=np.float64)
        base_probs = base_probs_2d[:, 1] if base_probs_2d.ndim == 2 else base_probs_2d
        base_dirs = (base_probs >= 0.5).astype(np.int64)

        all_probs.append(np.asarray(probs, dtype=np.float64))
        all_y.append(np.asarray(y_val, dtype=np.int64))
        all_ts.append(np.asarray(ts_val, dtype=np.int64))
        all_folds.append(np.full(len(y_val), fold_i, dtype=np.int64))
        all_base_dir.append(base_dirs)

    if not all_probs:
        raise ValueError("No valid walk-forward folds produced.")

    return (
        np.concatenate(all_probs),
        np.concatenate(all_y),
        np.concatenate(all_ts),
        np.concatenate(all_folds),
        np.concatenate(all_base_dir),
    )


def _summarize_arm(
    arm_name: str,
    model_family: str,
    probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    base_dirs: np.ndarray,
    *,
    confidence_threshold: float,
    payout_rate: float,
) -> ArmEvaluationMetrics:
    payout = evaluate_payout_economics(
        y_true=y_true,
        p_up=probs,
        fold_ids=folds,
        selective_threshold=confidence_threshold,
        payout_rate=payout_rate,
    )
    decisive_mask = (probs >= confidence_threshold) | (probs <= (1.0 - confidence_threshold))
    matched_base_acc = (
        float(np.mean(base_dirs[decisive_mask] == y_true[decisive_mask]))
        if int(np.sum(decisive_mask)) > 0
        else float(np.mean(base_dirs == y_true))
    )
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    ll = float(log_loss(y_true, clipped, labels=[0, 1]))
    brier = float(brier_score_loss(y_true, probs))
    ece = _compute_ece(y_true, probs)

    return ArmEvaluationMetrics(
        arm_name=arm_name,
        model_family=model_family,
        total_observations=len(y_true),
        accepted_signals=payout.accepted_signals,
        coverage=payout.coverage,
        roc_auc=auc,
        log_loss_value=ll,
        brier_score=brier,
        calibration_ece=ece,
        decisive_win_rate=float(payout.decisive_win_rate or 0.0),
        expected_value_at_payout=float(payout.expected_value_per_signal or 0.0),
        matched_baseline_accuracy=matched_base_acc,
        positive_fold_count=payout.positive_fold_count,
        total_folds=payout.total_folds,
        fold_stability_ratio=payout.fold_stability_ratio,
    )


def run_controlled_multi_asset_comparison(
    root: Path,
    bundle: AlignedMultiAssetBundle,
    *,
    model_families: tuple[str, ...] = SUPPORTED_COMPARISON_FAMILIES,
    horizon_bars: int = 1,
    n_folds: int = 3,
    calibration_method: str = "sigmoid",
    confidence_threshold: float = 0.55,
    payout_rate: float = DEFAULT_HYPOTHETICAL_PAYOUT,
    seed: int = 42,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> ControlledMultiAssetComparisonReport:
    """Execute predefined Arm A vs Arm B controlled comparison on identical timestamps."""
    for mf in model_families:
        if mf not in SUPPORTED_COMPARISON_FAMILIES:
            raise ValueError(
                f"Unsupported comparison model family {mf!r}; "
                f"supported: {SUPPORTED_COMPARISON_FAMILIES}"
            )

    feat_mat = compute_cross_asset_features(bundle)
    target_spec = TargetSpec(
        target_type=TargetType.DIRECTION_BINARY,
        horizon_bars=horizon_bars,
        tie_policy=TiePolicy.EXCLUDE,
    )
    targets_all, t_mask = generate_targets(
        bundle.target_candles, target_spec, enforce_temporal_continuity=True
    )
    eligible_mask = t_mask & (~feat_mat.warmup_mask)
    eligible_idx = np.flatnonzero(eligible_mask)
    if len(eligible_idx) < 300:
        raise ValueError(
            f"Insufficient common eligible observations ({len(eligible_idx)}) for comparison."
        )

    X_a = feat_mat.arm_a_features[eligible_idx]
    X_b = feat_mat.arm_b_features[eligible_idx]
    y = targets_all[eligible_idx]
    ts = feat_mat.timestamps[eligible_idx]

    comp_id = f"macomp_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    out_dir = root / DEFAULT_COMPARISON_DIR / comp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    raw_p_vals: list[float | None] = []
    total_steps = len(model_families) * 2
    step_idx = 0

    for mf in model_families:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled by operator.")
        step_idx += 1
        if progress_callback is not None:
            progress_callback(step_idx, total_steps, mf, "Arm A (EURUSD-only)")
        probs_a, y_a, ts_a, folds_a, base_a = _walk_forward_arm(
            X_a,
            y,
            ts,
            feat_mat.arm_a_names,
            model_family=mf,
            n_folds=n_folds,
            horizon_bars=horizon_bars,
            calibration_method=calibration_method,
            seed=seed,
        )
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled by operator.")
        step_idx += 1
        if progress_callback is not None:
            progress_callback(step_idx, total_steps, mf, "Arm B (EURUSD + Cross-Asset)")
        probs_b, y_b, ts_b, folds_b, base_b = _walk_forward_arm(
            X_b,
            y,
            ts,
            feat_mat.arm_b_names,
            model_family=mf,
            n_folds=n_folds,
            horizon_bars=horizon_bars,
            calibration_method=calibration_method,
            seed=seed,
        )
        if not np.array_equal(ts_a, ts_b):
            raise RuntimeError("Arm A and Arm B timestamps diverged during walk-forward.")

        m_a = _summarize_arm(
            "Arm_A_EURUSD_Only",
            mf,
            probs_a,
            y_a,
            folds_a,
            base_a,
            confidence_threshold=confidence_threshold,
            payout_rate=payout_rate,
        )
        m_b = _summarize_arm(
            "Arm_B_MultiAsset",
            mf,
            probs_b,
            y_b,
            folds_b,
            base_b,
            confidence_threshold=confidence_threshold,
            payout_rate=payout_rate,
        )

        # Persist per-observation evidence for both arms
        for arm_tag, pr, bs in (
            ("arm_a", probs_a, base_a),
            ("arm_b", probs_b, base_b),
        ):
            rows = [
                {
                    "decision_ts": int(ts_a[k]),
                    "y_true": int(y_a[k]),
                    "calibrated_prob_up": float(pr[k]),
                    "accepted": bool(
                        pr[k] >= confidence_threshold or pr[k] <= (1.0 - confidence_threshold)
                    ),
                    "fold": int(folds_a[k]),
                    "baseline_direction": "UP" if int(bs[k]) == 1 else "DOWN",
                }
                for k in range(len(ts_a))
            ]
            save_trial_predictions_parquet(
                out_dir,
                trial_id=f"{comp_id}_{mf}_{arm_tag}",
                suite_id=comp_id,
                snapshot_id=bundle.manifest.aligned_dataset_id,
                snapshot_sha256=bundle.manifest.manifest_sha256,
                partition_manifest_id="aligned_development",
                model_family=mf,
                feature_set=f"price_action_volatility_trend_temporal+{arm_tag}",
                horizon_bars=horizon_bars,
                calibration_method=calibration_method,
                confidence_threshold=confidence_threshold,
                rows=rows,
                fold_boundaries=[],
            )

        paired_b_vs_a = paired_baseline_comparison(
            y_true=y_a,
            cand_pred=(probs_b >= 0.5).astype(np.int64),
            cand_prob=probs_b,
            base_pred=(probs_a >= 0.5).astype(np.int64),
            base_prob=probs_a,
            timestamps=ts_a,
        )
        raw_p_vals.append(paired_b_vs_a.approx_two_sided_p)
        raw_rows.append({
            "mf": mf,
            "m_a": m_a,
            "m_b": m_b,
            "paired": paired_b_vs_a.to_dict(),
        })

    holm_ps = _holm_adjust(raw_p_vals)
    final_rows: list[ControlledComparisonRow] = []
    any_sig_positive = False

    for idx, item in enumerate(raw_rows):
        m_a = item["m_a"]
        m_b = item["m_b"]
        hp = holm_ps[idx]
        sig = bool(
            hp is not None
            and hp < 0.05
            and (m_b.brier_score < m_a.brier_score)
            and (m_b.expected_value_at_payout > 0.0)
        )
        if sig:
            any_sig_positive = True
        final_rows.append(
            ControlledComparisonRow(
                model_family=item["mf"],
                arm_a=m_a,
                arm_b=m_b,
                delta_auc=m_b.roc_auc - m_a.roc_auc,
                delta_log_loss=m_b.log_loss_value - m_a.log_loss_value,
                delta_brier=m_b.brier_score - m_a.brier_score,
                delta_ev=m_b.expected_value_at_payout - m_a.expected_value_at_payout,
                paired_arm_b_vs_a=item["paired"],
                holm_adjusted_p=hp,
                statistically_significant_holm=sig,
            )
        )

    verdict = (
        ResearchDecision.DEVELOPMENT_CANDIDATE.value
        if any_sig_positive
        else ResearchDecision.NO_DEMONSTRATED_EDGE.value
    )

    report = ControlledMultiAssetComparisonReport(
        comparison_id=comp_id,
        hypothesis_id="HYP_G_MULTI_ASSET_SYNCHRONIZED_CONTEXT",
        aligned_dataset_id=bundle.manifest.aligned_dataset_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        horizon_bars=horizon_bars,
        calibration_method=calibration_method,
        confidence_threshold=confidence_threshold,
        payout_rate=payout_rate,
        eligible_observations=len(eligible_idx),
        predefined_family=tuple(model_families),
        rows=tuple(final_rows),
        verdict=verdict,
        genuine_execution_disabled=True,
        output_dir=str(out_dir),
    )
    (out_dir / "comparison_summary.json").write_text(
        json.dumps(report.to_dict(), indent=2), encoding="utf-8"
    )
    return report
