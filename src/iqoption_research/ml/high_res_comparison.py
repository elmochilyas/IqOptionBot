"""Milestone 5C Task 3: Controlled Arm A / B / C high-resolution comparison."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np

from iqoption_research.ml.intraminute_features import compute_high_res_features
from iqoption_research.ml.multi_asset_comparison import (
    ArmEvaluationMetrics,
    _holm_adjust,
    _summarize_arm,
    _walk_forward_arm,
)
from iqoption_research.ml.prediction_evidence import save_trial_predictions_parquet
from iqoption_research.ml.research_engine import (
    DEFAULT_HYPOTHETICAL_PAYOUT,
    DecisionCriteria,
    paired_baseline_comparison,
)
from iqoption_research.ml.targets import TargetSpec, TargetType, generate_targets
from iqoption_research.ml.targets.specs import TiePolicy
from iqoption_research.research.high_res_dataset import HighResResearchBundle

DEFAULT_HIGH_RES_COMPARISON_DIR: Final[Path] = Path("data/high_res_comparisons")
HIGH_RES_MODEL_FAMILIES: Final[tuple[str, ...]] = (
    "majority_class",
    "logistic_regression",
    "random_forest",
)


@dataclass(frozen=True, slots=True)
class HighResComparisonRow:
    """Paired Arm A vs Arm B (and optional Arm C) comparison for one model family."""

    model_family: str
    arm_a: ArmEvaluationMetrics
    arm_b: ArmEvaluationMetrics
    arm_c: ArmEvaluationMetrics | None
    delta_auc_b_vs_a: float
    delta_brier_b_vs_a: float
    delta_logloss_b_vs_a: float
    raw_p_b_vs_a: float | None
    holm_p_b_vs_a: float | None
    delta_auc_c_vs_a: float | None
    raw_p_c_vs_a: float | None
    holm_p_c_vs_a: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_family": self.model_family,
            "arm_a": self.arm_a.to_dict(),
            "arm_b": self.arm_b.to_dict(),
            "arm_c": self.arm_c.to_dict() if self.arm_c is not None else None,
            "delta_auc_b_vs_a": self.delta_auc_b_vs_a,
            "delta_brier_b_vs_a": self.delta_brier_b_vs_a,
            "delta_logloss_b_vs_a": self.delta_logloss_b_vs_a,
            "raw_p_b_vs_a": self.raw_p_b_vs_a,
            "holm_p_b_vs_a": self.holm_p_b_vs_a,
            "delta_auc_c_vs_a": self.delta_auc_c_vs_a,
            "raw_p_c_vs_a": self.raw_p_c_vs_a,
            "holm_p_c_vs_a": self.holm_p_c_vs_a,
        }


@dataclass(frozen=True, slots=True)
class HighResComparisonReport:
    """Complete persisted report for a controlled Arm A/B/C high-resolution comparison."""

    comparison_id: str
    created_at_utc: str
    dataset_id: str
    target_symbol: str
    horizon_bars: int
    n_folds: int
    eligible_observations: int
    evaluation_observations_per_arm: int
    calibration_method: str
    confidence_threshold: float
    payout_rate: float
    arm_c_included: bool
    sufficiency: dict[str, Any]
    fold_boundaries: list[dict[str, Any]]
    rows: list[HighResComparisonRow]
    verdict: str
    report_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "created_at_utc": self.created_at_utc,
            "dataset_id": self.dataset_id,
            "target_symbol": self.target_symbol,
            "horizon_bars": self.horizon_bars,
            "n_folds": self.n_folds,
            "eligible_observations": self.eligible_observations,
            "evaluation_observations_per_arm": self.evaluation_observations_per_arm,
            "calibration_method": self.calibration_method,
            "confidence_threshold": self.confidence_threshold,
            "payout_rate": self.payout_rate,
            "arm_c_included": self.arm_c_included,
            "sufficiency": self.sufficiency,
            "fold_boundaries": self.fold_boundaries,
            "rows": [r.to_dict() for r in self.rows],
            "verdict": self.verdict,
            "report_path": self.report_path,
        }


def run_controlled_high_res_comparison(
    root: Path,
    bundle: HighResResearchBundle,
    *,
    model_families: tuple[str, ...] = HIGH_RES_MODEL_FAMILIES,
    horizon_bars: int = 1,
    n_folds: int = 3,
    calibration_method: str = "sigmoid",
    confidence_threshold: float = 0.55,
    payout_rate: float = DEFAULT_HYPOTHETICAL_PAYOUT,
    seed: int = 42,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> HighResComparisonReport:
    """Run controlled Arm A (M1) vs Arm B (M1+S5) vs optional Arm C (+EURUSD_OP S5) comparison."""
    for mf in model_families:
        if mf not in HIGH_RES_MODEL_FAMILIES:
            raise ValueError(f"Unsupported model family {mf!r}; allowed: {HIGH_RES_MODEL_FAMILIES}")

    feat_mat = compute_high_res_features(bundle)
    target_spec = TargetSpec(
        target_type=TargetType.DIRECTION_BINARY,
        horizon_bars=horizon_bars,
        tie_policy=TiePolicy.EXCLUDE,
    )
    targets_all, t_mask = generate_targets(
        bundle.m1_candles, target_spec, enforce_temporal_continuity=True
    )
    eligible_mask = t_mask & (~feat_mat.warmup_mask)
    arm_c_enabled = feat_mat.arm_c_features is not None and feat_mat.arm_c_warmup_mask is not None
    if arm_c_enabled and feat_mat.arm_c_warmup_mask is not None:
        eligible_mask = eligible_mask & (~feat_mat.arm_c_warmup_mask)

    eligible_idx = np.flatnonzero(eligible_mask)
    if len(eligible_idx) < 250:
        raise ValueError(
            f"Insufficient common eligible M1 observations ({len(eligible_idx)}) for {n_folds}-fold comparison."
        )

    X_a = feat_mat.arm_a_features[eligible_idx]
    X_b = feat_mat.arm_b_features[eligible_idx]
    X_c = (
        feat_mat.arm_c_features[eligible_idx]
        if arm_c_enabled and feat_mat.arm_c_features is not None
        else None
    )
    y = targets_all[eligible_idx]
    ts = feat_mat.timestamps[eligible_idx]

    comp_id = f"hrcomp_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    out_dir = root / DEFAULT_HIGH_RES_COMPARISON_DIR / comp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    arms_per_model = 3 if arm_c_enabled else 2
    total_steps = len(model_families) * arms_per_model
    step_idx = 0
    raw_entries: list[dict[str, Any]] = []
    p_values: list[float | None] = []
    fold_bounds: list[dict[str, Any]] = []

    for mf in model_families:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled by operator.")
        step_idx += 1
        if progress_callback is not None:
            progress_callback(step_idx, total_steps, mf, "Arm A (M1 Only)")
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

        if not fold_bounds:
            for fid in sorted({int(f) for f in folds_a}):
                f_ts = ts_a[folds_a == fid]
                fold_bounds.append({
                    "fold": fid,
                    "val_start_ts": int(f_ts[0]),
                    "val_end_ts": int(f_ts[-1]),
                    "count": len(f_ts),
                })

        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled by operator.")
        step_idx += 1
        if progress_callback is not None:
            progress_callback(step_idx, total_steps, mf, "Arm B (M1 + S5)")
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
        if not np.array_equal(ts_a, ts_b) or not np.array_equal(y_a, y_b):
            raise RuntimeError("Arm A and Arm B timestamps/labels diverged.")

        probs_c = y_c = ts_c = folds_c = base_c = None
        if X_c is not None and feat_mat.arm_c_names is not None:
            if cancel_check is not None and cancel_check():
                raise RuntimeError("Cancelled by operator.")
            step_idx += 1
            if progress_callback is not None:
                progress_callback(step_idx, total_steps, mf, "Arm C (M1 + S5 + OP S5)")
            probs_c, y_c, ts_c, folds_c, base_c = _walk_forward_arm(
                X_c,
                y,
                ts,
                feat_mat.arm_c_names,
                model_family=mf,
                n_folds=n_folds,
                horizon_bars=horizon_bars,
                calibration_method=calibration_method,
                seed=seed,
            )
            if not np.array_equal(ts_a, ts_c) or not np.array_equal(y_a, y_c):
                raise RuntimeError("Arm C timestamps/labels diverged from Arm A.")

        m_a = _summarize_arm(
            "Arm_A_M1_Only",
            mf,
            probs_a,
            y_a,
            folds_a,
            base_a,
            confidence_threshold=confidence_threshold,
            payout_rate=payout_rate,
        )
        m_b = _summarize_arm(
            "Arm_B_M1_Plus_S5",
            mf,
            probs_b,
            y_b,
            folds_b,
            base_b,
            confidence_threshold=confidence_threshold,
            payout_rate=payout_rate,
        )
        m_c = (
            _summarize_arm(
                "Arm_C_Plus_OP_S5",
                mf,
                probs_c,
                y_c,
                folds_c,
                base_c,
                confidence_threshold=confidence_threshold,
                payout_rate=payout_rate,
            )
            if probs_c is not None
            and y_c is not None
            and folds_c is not None
            and base_c is not None
            else None
        )

        arm_triples: list[tuple[str, np.ndarray, np.ndarray]] = [
            ("arm_a", probs_a, base_a),
            ("arm_b", probs_b, base_b),
        ]
        if probs_c is not None and base_c is not None:
            arm_triples.append(("arm_c", probs_c, base_c))

        for arm_tag, pr, bs in arm_triples:
            rows_pq = [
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
                snapshot_id=bundle.manifest.dataset_id,
                snapshot_sha256=bundle.manifest.manifest_sha256,
                partition_manifest_id="high_res_development",
                model_family=mf,
                feature_set=f"m1_causal+{arm_tag}",
                horizon_bars=horizon_bars,
                calibration_method=calibration_method,
                confidence_threshold=confidence_threshold,
                rows=rows_pq,
                fold_boundaries=fold_bounds,
            )

        p_ba = paired_baseline_comparison(
            y_true=y_a,
            cand_pred=(probs_b >= 0.5).astype(np.int64),
            cand_prob=probs_b,
            base_pred=(probs_a >= 0.5).astype(np.int64),
            base_prob=probs_a,
            timestamps=ts_a,
        ).approx_two_sided_p
        p_values.append(p_ba)

        p_ca: float | None = None
        if probs_c is not None:
            p_ca = paired_baseline_comparison(
                y_true=y_a,
                cand_pred=(probs_c >= 0.5).astype(np.int64),
                cand_prob=probs_c,
                base_pred=(probs_a >= 0.5).astype(np.int64),
                base_prob=probs_a,
                timestamps=ts_a,
            ).approx_two_sided_p
        p_values.append(p_ca)

        raw_entries.append({
            "mf": mf,
            "m_a": m_a,
            "m_b": m_b,
            "m_c": m_c,
            "p_ba": p_ba,
            "p_ca": p_ca,
        })

    adj_p = _holm_adjust(p_values)
    rows_out: list[HighResComparisonRow] = []
    any_candidate = False
    stat_ready = bool(bundle.manifest.sufficiency.get("statistical_evaluation_ready", False))
    criteria = DecisionCriteria()
    break_even_acc = 1.0 / (1.0 + payout_rate)

    def _passes_gates(arm: ArmEvaluationMetrics, holm_p: float | None) -> bool:
        if not stat_ready:
            return False
        baseline_imp_pct = (arm.decisive_win_rate - arm.matched_baseline_accuracy) * 100.0
        return (
            arm.accepted_signals >= criteria.min_accepted_signals
            and arm.decisive_win_rate >= criteria.min_accuracy
            and arm.decisive_win_rate > break_even_acc
            and arm.expected_value_at_payout >= criteria.min_ev_per_signal
            and baseline_imp_pct >= criteria.min_baseline_improvement_pct
            and arm.calibration_ece <= criteria.max_ece
            and arm.fold_stability_ratio >= criteria.min_fold_stability
            and holm_p is not None
            and holm_p <= 0.05
        )

    for i, entry in enumerate(raw_entries):
        m_a = entry["m_a"]
        m_b = entry["m_b"]
        m_c = entry["m_c"]
        holm_ba = adj_p[2 * i]
        holm_ca = adj_p[2 * i + 1]
        if _passes_gates(m_b, holm_ba) or (m_c is not None and _passes_gates(m_c, holm_ca)):
            any_candidate = True

        rows_out.append(
            HighResComparisonRow(
                model_family=entry["mf"],
                arm_a=m_a,
                arm_b=m_b,
                arm_c=m_c,
                delta_auc_b_vs_a=m_b.roc_auc - m_a.roc_auc,
                delta_brier_b_vs_a=m_b.brier_score - m_a.brier_score,
                delta_logloss_b_vs_a=m_b.log_loss_value - m_a.log_loss_value,
                raw_p_b_vs_a=entry["p_ba"],
                holm_p_b_vs_a=holm_ba,
                delta_auc_c_vs_a=(m_c.roc_auc - m_a.roc_auc) if m_c is not None else None,
                raw_p_c_vs_a=entry["p_ca"],
                holm_p_c_vs_a=holm_ca,
            )
        )

    verdict = "CANDIDATE_FOR_VALIDATION" if any_candidate else "NO_DEMONSTRATED_EDGE"
    report_path = out_dir / "comparison_report.json"
    report = HighResComparisonReport(
        comparison_id=comp_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        dataset_id=bundle.manifest.dataset_id,
        target_symbol=bundle.manifest.target_symbol,
        horizon_bars=horizon_bars,
        n_folds=n_folds,
        eligible_observations=len(eligible_idx),
        evaluation_observations_per_arm=len(ts_a),
        calibration_method=calibration_method,
        confidence_threshold=confidence_threshold,
        payout_rate=payout_rate,
        arm_c_included=arm_c_enabled,
        sufficiency=bundle.manifest.sufficiency,
        fold_boundaries=fold_bounds,
        rows=rows_out,
        verdict=verdict,
        report_path=str(report_path),
    )
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report
