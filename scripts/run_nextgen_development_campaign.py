"""Run the controlled next-generation development campaign (Phase 42 walk-forward).

One plan, pre-declared: five model families on the V2 All feature set with
isotonic calibration at 0.60 confidence, plus four documented baselines.
Three-fold expanding walk-forward, purged and embargoed, on the development
partitions of the merged snapshot. The reserved confirmatory partition is not
used. No selection or promotion is performed.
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
PLAN_ID = "plan_nextgen_v3_development_20261201"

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

BASELINES = ["majority_class", "rule_based_momentum", "rule_based_reversal", "seeded_random"]


def build_plan() -> ExperimentPlan:
    trials: list[ExperimentTrialSpec] = []
    for family, params in MODELS.items():
        trials.append(
            ExperimentTrialSpec(
                trial_id=f"dev_{family}_v2all_isotonic_060",
                model_family=family,
                feature_set="full_v2_combined",
                hyperparameters=params,
                calibration_method="isotonic",
                confidence_threshold=0.60,
                target_spec_dict=dict(TARGET),
                search_budget_category="default",
            )
        )
    for family in BASELINES:
        trials.append(
            ExperimentTrialSpec(
                trial_id=f"dev_baseline_{family}",
                model_family=family,
                feature_set="full_v2_combined",
                hyperparameters={},
                calibration_method="none",
                confidence_threshold=0.50,
                target_spec_dict=dict(TARGET),
                search_budget_category="baseline",
            )
        )
    plan = ExperimentPlan(
        plan_id=PLAN_ID,
        created_at_utc="2026-12-01T00:00:00+00:00",
        description="Controlled next-generation development campaign (PROTOCOL_EURUSD_M1_NEXT_BAR_V3).",
        target_horizon_bars=1,
        tie_policy="exclude",
        feature_ablation_groups=("full_v2_combined",),
        model_families=tuple(MODELS) + tuple(BASELINES),
        calibration_methods=("isotonic", "none"),
        confidence_thresholds=(0.50, 0.60),
        min_selected_samples=50,
        min_coverage=0.01,
        trials=trials,
        plan_sha256="",
    )
    # Hash computed by ExperimentPlan.validate() for this exact plan payload.
    object.__setattr__(
        plan,
        "plan_sha256",
        "7a8fcf715a00db7bdcbc4d8ca302b46025b0a8c45ca2a4b8bbff5cb23a3d41a5",
    )
    return plan


def main() -> None:
    plan = build_plan()
    plan.validate()
    plan_path = REPO / "data/plans" / f"{PLAN_ID}.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    print("PLAN:", plan.plan_id, "trials:", len(plan.trials), "sha:", plan.plan_sha256[:16])

    runner = ExperimentRunner(REPO)
    print("START", plan.plan_id, "trials", len(plan.trials), flush=True)
    summary = runner.run_suite(
        snapshot_id=SNAPSHOT_ID,
        plan=plan,
        max_trials=len(plan.trials),
        progress_callback=lambda idx, total, tid: print(
            f"PROGRESS trial {idx}/{total} {tid}", flush=True
        ),
    )
    print("SUITE:", summary.suite_id)
    print("DISPOSITION:", summary.global_disposition)
    print("COMPLETED:", summary.completed_trials, "FAILED:", summary.failed_trials)
    print("BEST:", summary.best_candidate_trial_id)
    for report in summary.reports:
        print(
            "TRIAL",
            report.trial_id,
            "acc=", report.pooled_decisive_accuracy,
            "auc=", report.pooled_roc_auc,
            "brier=", round(report.pooled_brier_score, 5),
            "ece=", round(report.pooled_ece, 5),
            "cov=", round(report.pooled_coverage, 4),
            "exp85=", report.hypothetical_expectancy_85,
            "verdict=", report.verdict,
        )
        if report.target_contract:
            print("   CONTRACT:", report.target_contract.get("version"), report.target_contract.get("holding_seconds"))


if __name__ == "__main__":
    main()
