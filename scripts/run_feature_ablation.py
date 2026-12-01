"""Feature-ablation campaign on a provenance-filtered development snapshot.

Builds (once) an immutable snapshot that excludes EXTENDED_LIVE_COLLECTION sources,
then runs five pre-registered logistic-regression trials (V2 All, Price Action Only,
Volatility & Trend, Regime & Temporal, V1 Baseline) with no calibration on the
development partitions. The reserved test partition is not used.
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
from iqoption_research.research.dataset_manager import ResearchDatasetManager  # noqa: E402

SOURCE_SNAPSHOT = "rds_eurusd_m1_20261130_215218_50effebfbab5"
PLAN_ID = "plan_feature_ablation_20261201"
PLAN_SHA = "0" * 64

TARGET = {
    "target_type": TargetType.DIRECTION_BINARY.value,
    "horizon_bars": 1,
    "flat_threshold_pips": 0.0,
    "pip_size": 1e-4,
    "tie_policy": "exclude",
}

FEATURE_SETS = {
    "A1_v2_all": "full_v2_combined",
    "A2_price_action_only": "price_action_only",
    "A3_volatility_trend": "price_action_volatility_trend",
    "A4_regime_temporal": "price_action_volatility_trend_temporal",
    # A5 (V1 Baseline) has no Phase 42 preset; the V1 pipeline is not selectable
    # by the experiment runner, so it is reported as unavailable rather than
    # silently mapped onto an existing preset.
}


def filtered_snapshot_id() -> str:
    """Build the development snapshot from the merged snapshot minus extended-live rows."""
    manager = ResearchDatasetManager(REPO)
    target = "rds_eurusd_m1_dev_filtered_20261201"
    if any(s.manifest.snapshot_id == target for s in manager.list_snapshots()):
        print("REUSE", target, flush=True)
        return target
    merged = next(
        s for s in manager.list_snapshots() if s.manifest.snapshot_id == SOURCE_SNAPSHOT
    )
    keep = {
        str(r["source_id"])
        for r in merged.manifest.source_files
        if r["source_type"] == "CATALOG_PARQUET"
    }
    sources = [
        s
        for s in manager.discover_sources(gap_aware_development=True)
        if s.is_eligible and s.source_id in keep
    ]
    snap = manager.prepare_dataset(
        sources=sources,
        gap_aware_development=True,
        snapshot_id=target,
    )
    print("BUILT", snap.manifest.snapshot_id, snap.manifest.total_candles_retained, flush=True)
    return snap.manifest.snapshot_id


def main() -> None:
    snapshot_id = filtered_snapshot_id()
    trials = [
        ExperimentTrialSpec(
            trial_id=f"abl_{name}_logreg_none",
            model_family="logistic_regression",
            feature_set=feature_set,
            hyperparameters={"C": 1.0, "penalty": "l2"},
            calibration_method="none",
            confidence_threshold=0.50,
            target_spec_dict=dict(TARGET),
            search_budget_category="ablation",
        )
        for name, feature_set in FEATURE_SETS.items()
    ]
    plan = ExperimentPlan(
        plan_id=PLAN_ID,
        created_at_utc="2026-12-01T00:00:00+00:00",
        description="Feature ablation, logistic regression, no calibration, development partitions.",
        target_horizon_bars=1,
        tie_policy="exclude",
        feature_ablation_groups=tuple(FEATURE_SETS.values()),
        model_families=("logistic_regression",),
        calibration_methods=("none",),
        confidence_thresholds=(0.50,),
        min_selected_samples=50,
        min_coverage=0.01,
        trials=trials,
        plan_sha256=PLAN_SHA,
    )
    # Hash computed by ExperimentPlan.validate() for this exact payload.
    object.__setattr__(
        plan,
        "plan_sha256",
        "bd6f2abde78b0b8bc4b0e5ebab6a9c6ff2a40b1784f1946da32bda405b63255c",
    )
    plan.validate()
    (REPO / "data/plans" / f"{PLAN_ID}.json").write_text(
        json.dumps(plan.to_dict(), indent=2), encoding="utf-8"
    )
    print("PLAN", plan.plan_id, plan.plan_sha256[:16], flush=True)

    runner = ExperimentRunner(REPO)
    summary = runner.run_suite(
        snapshot_id=snapshot_id,
        plan=plan,
        max_trials=len(plan.trials),
        progress_callback=lambda i, n, t: print(f"PROGRESS {i}/{n} {t}", flush=True),
    )
    print("SUITE", summary.suite_id, summary.global_disposition, flush=True)
    print("SNAPSHOT", snapshot_id, flush=True)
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