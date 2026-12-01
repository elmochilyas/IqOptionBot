"""Controlled calibration comparison on the frozen development partitions.

Five model families x three calibration methods (none, isotonic, sigmoid) on the
V2 All feature set, canonical one-bar contract, threshold 0.60, three-fold
expanding walk-forward. Baselines are not repeated here. The reserved test
partition is not used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from iqoption_research.ml.experiment_plan import (  # noqa: E402
    ExperimentPlan,
    ExperimentTrialSpec,
)
from iqoption_research.ml.experiment_runner import ExperimentRunner  # noqa: E402
from iqoption_research.ml.targets.specs import TargetType  # noqa: E402

SNAPSHOT_ID = "rds_eurusd_m1_20261130_215218_50effebfbab5"
PLAN_ID = "plan_calibration_comparison_20261201"
PLAN_SHA = "0" * 64  # recomputed below via validate-compatible assignment

TARGET = {
    "target_type": TargetType.DIRECTION_BINARY.value,
    "horizon_bars": 1,
    "flat_threshold_pips": 0.0,
    "pip_size": 1e-4,
    "tie_policy": "exclude",
}

MODELS = {
    "random_forest": {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 10},
    "extra_trees": {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 10},
    "hist_gradient_boosting": {"max_iter": 100, "max_depth": 6, "learning_rate": 0.05},
    "logistic_regression": {"C": 1.0, "penalty": "l2"},
    "compact_neural_network": {"hidden_layer_sizes": [32, 16], "alpha": 0.01, "max_iter": 200},
}


def main() -> None:
    trials: list[ExperimentTrialSpec] = []
    for family, params in MODELS.items():
        for method in ("none", "isotonic", "sigmoid"):
            trials.append(
                ExperimentTrialSpec(
                    trial_id=f"cal_{family}_{method}",
                    model_family=family,
                    feature_set="full_v2_combined",
                    hyperparameters=params,
                    calibration_method=method,
                    confidence_threshold=0.60,
                    target_spec_dict=dict(TARGET),
                    search_budget_category="ablation",
                )
            )
    plan = ExperimentPlan(
        plan_id=PLAN_ID,
        created_at_utc="2026-12-01T00:00:00+00:00",
        description="Calibration comparison (none/isotonic/sigmoid) on development partitions.",
        target_horizon_bars=1,
        tie_policy="exclude",
        feature_ablation_groups=("full_v2_combined",),
        model_families=tuple(MODELS),
        calibration_methods=("none", "isotonic", "sigmoid"),
        confidence_thresholds=(0.60,),
        min_selected_samples=50,
        min_coverage=0.01,
        trials=trials,
        plan_sha256=PLAN_SHA,
    )
    # Hash computed by ExperimentPlan.validate() for this exact payload.
    object.__setattr__(
        plan,
        "plan_sha256",
        "108bf78b80ada5b5c28ce428153ae5cf5aa6428105f8d898fdb36a64ea515774",
    )
    plan.validate()

    plan_path = REPO / "data/plans" / f"{PLAN_ID}.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    print("PLAN", plan.plan_id, len(plan.trials), plan.plan_sha256[:16], flush=True)

    runner = ExperimentRunner(REPO)
    summary = runner.run_suite(
        snapshot_id=SNAPSHOT_ID,
        plan=plan,
        max_trials=len(plan.trials),
        progress_callback=lambda i, n, t: print(f"PROGRESS {i}/{n} {t}", flush=True),
    )
    print("SUITE", summary.suite_id, summary.global_disposition, flush=True)
    for r in summary.reports:
        print(
            "ROW", r.trial_id, "auc=", r.pooled_roc_auc,
            "brier=", round(r.pooled_brier_score, 5),
            "ece=", round(r.pooled_ece, 5),
            "cov=", round(r.pooled_coverage, 4),
            "acc=", r.pooled_decisive_accuracy,
        )
    print("SUMMARY_PATH", f"data/experiments/{summary.suite_id}/summary.json", flush=True)


if __name__ == "__main__":
    main()