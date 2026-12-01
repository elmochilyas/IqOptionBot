"""Limited H5 developmental campaign (five-bar target) on the filtered snapshot.

Contract EURUSD_M1_FIVE_BAR_V1: decision at completed M1 candle F, entry at F
close, target at F+300 close, five contiguous future candles, ties excluded,
horizon-specific purge (5 bars) and embargo. Logistic regression, no calibration,
threshold 0.50 for directional diagnostics only.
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

SNAPSHOT_ID = "rds_eurusd_m1_dev_filtered_20261201"
PLAN_ID = "plan_h5_development_20261201"

TARGET = {
    "target_type": TargetType.DIRECTION_BINARY.value,
    "horizon_bars": 5,
    "flat_threshold_pips": 0.0,
    "pip_size": 1e-4,
    "tie_policy": "exclude",
}

TRIALS = [
    ("H5_A_v2_all", "full_v2_combined"),
    ("H5_B_regime_temporal", "price_action_volatility_trend_temporal"),
]
BASELINES = ["majority_class", "rule_based_momentum", "rule_based_reversal", "seeded_random"]


def main() -> None:
    trials: list[ExperimentTrialSpec] = []
    for name, preset in TRIALS:
        trials.append(
            ExperimentTrialSpec(
                trial_id=name,
                model_family="logistic_regression",
                feature_set=preset,
                hyperparameters={"C": 1.0, "penalty": "l2"},
                calibration_method="none",
                confidence_threshold=0.50,
                target_spec_dict=dict(TARGET),
                search_budget_category="ablation",
            )
        )
    for family in BASELINES:
        trials.append(
            ExperimentTrialSpec(
                trial_id=f"H5_baseline_{family}",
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
        description="H5 developmental campaign (EURUSD_M1_FIVE_BAR_V1), development partitions.",
        target_horizon_bars=5,
        tie_policy="exclude",
        feature_ablation_groups=tuple(p for _, p in TRIALS),
        model_families=("logistic_regression",) + tuple(BASELINES),
        calibration_methods=("none",),
        confidence_thresholds=(0.50,),
        min_selected_samples=50,
        min_coverage=0.01,
        trials=trials,
        plan_sha256="0" * 64,
    )
    # Hash computed by ExperimentPlan.validate() for this exact payload.
    object.__setattr__(
        plan,
        "plan_sha256",
        "f62563ea5494a7d53f070fbb3381d377b592bac0c2d3556aa7680fedef4eb016",
    )
    plan.validate()
    (REPO / "data/plans" / f"{PLAN_ID}.json").write_text(
        json.dumps(plan.to_dict(), indent=2), encoding="utf-8"
    )
    print("PLAN", plan.plan_id, plan.plan_sha256[:16], flush=True)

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
            "ROW", r.trial_id, "features=", r.feature_count,
            "auc=", r.pooled_roc_auc, "brier=", round(r.pooled_brier_score, 5),
            "ece=", round(r.pooled_ece, 5), "cov=", round(r.pooled_coverage, 4),
            "acc=", r.pooled_decisive_accuracy,
        )
    print("SUMMARY_PATH", f"data/experiments/{summary.suite_id}/summary.json", flush=True)


if __name__ == "__main__":
    main()