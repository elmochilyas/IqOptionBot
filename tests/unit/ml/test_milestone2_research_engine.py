"""Offline verification suite for Milestone 2: Research Intelligence & Strategy Discovery."""

from __future__ import annotations

import contextlib
import hashlib
import tkinter as tk
from collections.abc import Iterator
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel
from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.ml.experiment_runner import ExperimentRunner
from iqoption_research.ml.features_v2 import CausalFeaturePipelineV2
from iqoption_research.ml.partitions import create_partition_manifest, verify_partition_integrity
from iqoption_research.ml.research_engine import (
    HYPOTHESIS_REGISTRY,
    DecisionCriteria,
    ResearchDecision,
    build_experiment_plan_for_hypothesis,
    evaluate_payout_economics,
    evaluate_research_decision,
    paired_baseline_comparison,
    sweep_development_thresholds,
)
from iqoption_research.ml.targets.generator import generate_targets
from iqoption_research.ml.targets.specs import TargetSpec, TargetType, TiePolicy
from iqoption_research.ml.walk_forward import WalkForwardEvaluationReport
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import DiscoveredSource, ResearchDatasetManager
from iqoption_research.research.reservations import ReservationError, ensure_reservation_file


def _make_synthetic_candles(start_ts: int, count: int) -> list[Candle]:
    candles: list[Candle] = []
    price = 1.1000
    for i in range(count):
        ts = start_ts + i * 60
        delta = 0.00015 if (i % 3 != 0) else -0.0002
        open_p = price
        close_p = round(open_p + delta, 5)
        high_p = round(max(open_p, close_p) + 0.0001, 5)
        low_p = round(min(open_p, close_p) - 0.0001, 5)
        candles.append(
            Candle(
                active_id=1,
                symbol="EURUSD",
                size=CandleSize.MIN_1,
                from_ts=ts,
                to_ts=ts + 60,
                at_ts=ts * 1_000_000_000,
                open=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=100.0 + (i % 7) * 5.0,
                bid=close_p,
                ask=round(close_p + 0.0001, 5),
            )
        )
        price = close_p
    return candles


def test_hypothesis_registry_and_plan_builder() -> None:
    categories = {h.category for h in HYPOTHESIS_REGISTRY}
    assert categories == {"A", "B", "C", "D", "E", "F", "G"}

    plan = build_experiment_plan_for_hypothesis(
        "HYP_A_MOMENTUM_REVERSAL", horizon_bars=5, max_trials=3, seed=42
    )
    assert len(plan.trials) == 3
    assert plan.target_horizon_bars == 5
    assert plan.trials[0].model_family == "majority_class"
    assert plan.trials[0].target_spec_dict["horizon_bars"] == 5


def test_feature_causality_and_h1_h5_label_boundaries() -> None:
    t0 = int(datetime(2026, 11, 1, 0, 0, tzinfo=UTC).timestamp())
    candles_orig = _make_synthetic_candles(t0, 80)
    candles_mod = list(candles_orig)
    # Perturb future candle at index 60; features at index <= 59 must remain identical
    c60 = candles_mod[60]
    candles_mod[60] = Candle(
        active_id=c60.active_id,
        symbol=c60.symbol,
        size=c60.size,
        from_ts=c60.from_ts,
        to_ts=c60.to_ts,
        at_ts=c60.at_ts,
        open=c60.open,
        high=c60.high + 0.01,
        low=c60.low - 0.01,
        close=c60.close + 0.005,
        volume=9999.0,
        bid=c60.bid,
        ask=c60.ask,
    )

    pipe = CausalFeaturePipelineV2(preset_name="price_action_volatility")
    f_orig = pipe.compute_features(candles_orig[:60])
    f_mod = pipe.compute_features(candles_mod[:60])
    np.testing.assert_allclose(f_orig.features, f_mod.features, equal_nan=True)

    # Canonical H1 & H5 target contracts exclude missing/last bars cleanly
    h1_spec = TargetSpec(TargetType.DIRECTION_BINARY, horizon_bars=1, tie_policy=TiePolicy.EXCLUDE)
    h5_spec = TargetSpec(TargetType.DIRECTION_BINARY, horizon_bars=5, tie_policy=TiePolicy.EXCLUDE)
    y_h1, mask_h1 = generate_targets(candles_orig, h1_spec)
    y_h5, mask_h5 = generate_targets(candles_orig, h5_spec)
    assert len(y_h1) == len(candles_orig)
    assert len(y_h5) == len(candles_orig)
    assert bool(mask_h1[-1]) is False
    assert all(not bool(m) for m in mask_h5[-5:])


def test_partition_purge_embargo_and_integrity() -> None:
    t0 = int(datetime(2026, 11, 1, 0, 0, tzinfo=UTC).timestamp())
    candles = _make_synthetic_candles(t0, 1200)
    manifest = create_partition_manifest(
        candles, "rds_test", "a" * 64, purging_horizon_bars=5, embargo_bars=5, is_synthetic=True
    )
    ok, msg = verify_partition_integrity(manifest, candles)
    assert ok, msg
    min_gap = (5 + 5) * 60
    assert manifest.val_partition.from_ts - manifest.train_partition.to_ts >= min_gap
    assert manifest.calibration_partition.from_ts - manifest.val_partition.to_ts >= min_gap
    assert (
        manifest.protected_test_partition.from_ts - manifest.calibration_partition.to_ts >= min_gap
    )


def test_payout_economics_tie_handling_and_threshold_sweep() -> None:
    y_true = [1, 0, 1, 1, 0, 1]
    p_up = [0.70, 0.25, 0.80, 0.51, 0.15, 0.90]
    ties = [False, False, True, False, False, False]
    folds = [0, 0, 0, 1, 1, 1]

    rep = evaluate_payout_economics(
        y_true, p_up, payout_rate=0.85, selective_threshold=0.60, tie_mask=ties, fold_ids=folds
    )
    # 0.51 is abstained -> 5 accepted signals, 1 tie, 4 wins, 0 losses
    assert rep.break_even_probability == pytest.approx(1.0 / 1.85)
    assert rep.accepted_signals == 5
    assert rep.ties == 1
    assert rep.wins == 4
    assert rep.losses == 0
    assert rep.simulated_net_return == pytest.approx(4 * 0.85)
    assert rep.fold_stability_ratio == pytest.approx(1.0)

    sweep = sweep_development_thresholds(y_true, p_up, thresholds=(0.50, 0.60, 0.85))
    assert [s.accepted_signals for s in sweep] == [6, 5, 2]


def test_paired_comparison_and_research_decision_engine() -> None:
    t0 = int(datetime(2026, 11, 1, 0, 0, tzinfo=UTC).timestamp())
    # 5 days x 60 observations = 300 matched observations
    n = 300
    ts = [t0 + (i // 60) * 86400 + (i % 60) * 60 for i in range(n)]
    y_true = [1 if i % 2 == 0 else 0 for i in range(n)]
    cand_pred = list(y_true)
    # Introduce realistic small variation across day blocks so day-block std > 0
    cand_pred[0] = 1 - y_true[0]
    cand_pred[65] = 1 - y_true[65]
    cand_pred[66] = 1 - y_true[66]
    cand_prob = [0.80 if y == 1 else 0.20 for y in y_true]
    base_pred = [1] * n
    base_prob = [0.50] * n

    paired = paired_baseline_comparison(
        y_true,
        cand_pred,
        cand_prob,
        base_pred,
        base_prob,
        ts,
        n_hypotheses=2,
        bootstrap_replicates=200,
    )
    assert paired.n_day_blocks == 5
    assert paired.accuracy_delta == pytest.approx(0.49)
    assert paired.brier_improvement is not None and paired.brier_improvement > 0.20
    assert paired.statistically_significant_holm is True

    weak_report = WalkForwardEvaluationReport(
        trial_id="t_weak",
        model_family="logistic_regression",
        feature_set="price_action",
        feature_count=12,
        hyperparameters={},
        calibration_method="sigmoid",
        confidence_threshold=0.55,
        target_horizon_bars=1,
        tie_policy="exclude",
        fold_count=3,
        fold_results=(),
        total_valid_opportunities=500,
        total_selected_samples=250,
        total_wins=126,
        total_losses=124,
        total_ties=0,
        pooled_decisive_accuracy=0.504,
        pooled_coverage=0.50,
        pooled_brier_score=0.251,
        pooled_log_loss=0.693,
        pooled_ece=0.02,
        worst_fold_accuracy=0.49,
        fold_accuracy_std=0.01,
        majority_baseline_accuracy_on_mask=0.505,
        baseline_improvement_pct=-0.1,
        hypothetical_expectancy_85=-0.01,
        payout_sensitivity={0.85: -0.01},
        wilson_ci_95=(0.45, 0.56),
        day_block_bootstrap_ci_95=None,
        two_day_block_sensitivity_ci_95=None,
        verdict="NO_DEMONSTRATED_EDGE",
        research_disposition="NO_DEMONSTRATED_EDGE",
    )
    payout_weak = evaluate_payout_economics(
        [1, 0] * 125,
        [0.56, 0.56] * 125,
        payout_rate=0.85,
        selective_threshold=0.55,
        fold_ids=[0] * 250,
    )
    dec_weak = evaluate_research_decision(weak_report, payout_weak)
    assert dec_weak.decision in (ResearchDecision.NO_DEMONSTRATED_EDGE, ResearchDecision.REJECTED)
    assert dec_weak.execution_authority == "NONE"
    assert dec_weak.genuine_execution_disabled is True

    # Insufficient sample gate
    small_report = WalkForwardEvaluationReport(
        trial_id="t_small",
        model_family="logistic_regression",
        feature_set="price_action",
        feature_count=12,
        hyperparameters={},
        calibration_method="sigmoid",
        confidence_threshold=0.55,
        target_horizon_bars=1,
        tie_policy="exclude",
        fold_count=3,
        fold_results=(),
        total_valid_opportunities=50,
        total_selected_samples=40,
        total_wins=28,
        total_losses=12,
        total_ties=0,
        pooled_decisive_accuracy=0.70,
        pooled_coverage=0.80,
        pooled_brier_score=0.20,
        pooled_log_loss=0.55,
        pooled_ece=0.01,
        worst_fold_accuracy=0.65,
        fold_accuracy_std=0.03,
        majority_baseline_accuracy_on_mask=0.50,
        baseline_improvement_pct=20.0,
        hypothetical_expectancy_85=0.25,
        payout_sensitivity={0.85: 0.25},
        wilson_ci_95=(0.55, 0.82),
        day_block_bootstrap_ci_95=None,
        two_day_block_sensitivity_ci_95=None,
        verdict="DATA_INSUFFICIENT",
        research_disposition="DATA_INSUFFICIENT",
    )
    dec_small = evaluate_research_decision(
        small_report, criteria=DecisionCriteria(min_accepted_signals=200)
    )
    assert dec_small.decision == ResearchDecision.INSUFFICIENT_EVIDENCE


def test_experiment_runner_cancellation_and_r3_protection(tmp_path: Path) -> None:
    ensure_reservation_file(tmp_path)
    base_dir = tmp_path / "data" / "datasets"
    cat = DatasetCatalog(base_dir / "catalog.db")

    # 1. R2 development snapshot -> cancellation works cleanly
    t_r2 = int(datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp())
    c_r2 = _make_synthetic_candles(t_r2, 1000)
    res_r2 = write_candles_parquet(c_r2, base_dir, source="iqoption", catalog=cat)
    p_r2 = Path(res_r2.catalog_entry.file_path)
    if not p_r2.is_absolute():
        p_r2 = base_dir / p_r2
    sha_r2 = hashlib.sha256(p_r2.read_bytes()).hexdigest()
    src_r2 = DiscoveredSource(
        source_id=res_r2.catalog_entry.dataset_id,
        source_type="CATALOG_PARQUET",
        path=p_r2,
        candle_count=len(c_r2),
        from_ts=c_r2[0].from_ts,
        to_ts=c_r2[-1].to_ts,
        from_utc=datetime.fromtimestamp(c_r2[0].from_ts, UTC).isoformat(),
        to_utc=datetime.fromtimestamp(c_r2[-1].to_ts, UTC).isoformat(),
        is_eligible=True,
        exclusion_reason=None,
        provenance_class="LEGACY_AUTHENTIC_COLLECTION",
        wallet_classification="UNKNOWN",
        sha256_checksum=sha_r2,
    )
    snap_r2 = ResearchDatasetManager(tmp_path).prepare_dataset(
        [src_r2], snapshot_id="rds_r2_cancel"
    )
    plan = build_experiment_plan_for_hypothesis("HYP_A_MOMENTUM_REVERSAL", max_trials=2)
    runner = ExperimentRunner(tmp_path)
    summary = runner.run_suite(
        snapshot_id=snap_r2.manifest.snapshot_id,
        plan=plan,
        cancel_check=lambda: True,
    )
    assert summary.completed_trials == 0
    assert summary.execution_authority == "NONE"

    # 2. R3 confirmatory snapshot -> blocked by development guard
    t_r3 = int(datetime(2026, 12, 16, 0, 0, tzinfo=UTC).timestamp())
    c_r3 = _make_synthetic_candles(t_r3, 1000)
    res_r3 = write_candles_parquet(c_r3, base_dir, source="iqoption", catalog=cat)
    p_r3 = Path(res_r3.catalog_entry.file_path)
    if not p_r3.is_absolute():
        p_r3 = base_dir / p_r3
    sha_r3 = hashlib.sha256(p_r3.read_bytes()).hexdigest()
    src_r3 = DiscoveredSource(
        source_id=res_r3.catalog_entry.dataset_id,
        source_type="CATALOG_PARQUET",
        path=p_r3,
        candle_count=len(c_r3),
        from_ts=c_r3[0].from_ts,
        to_ts=c_r3[-1].to_ts,
        from_utc=datetime.fromtimestamp(c_r3[0].from_ts, UTC).isoformat(),
        to_utc=datetime.fromtimestamp(c_r3[-1].to_ts, UTC).isoformat(),
        is_eligible=True,
        exclusion_reason=None,
        provenance_class="LEGACY_AUTHENTIC_COLLECTION",
        wallet_classification="UNKNOWN",
        sha256_checksum=sha_r3,
    )
    snap_r3 = ResearchDatasetManager(tmp_path).prepare_dataset(
        [src_r3], snapshot_id="rds_r3_blocked", purpose="CONFIRMATORY"
    )
    with pytest.raises(ReservationError):
        runner.run_suite(snapshot_id=snap_r3.manifest.snapshot_id, plan=plan)


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        with contextlib.suppress(tk.TclError):
            root.destroy()


def test_laboratory_panel_4_stage_hypothesis_workflow(tmp_path: Path, tk_root: tk.Tk) -> None:
    ensure_reservation_file(tmp_path)

    class _FakeExecutor:
        def submit(self, _fn: Any, *_args: Any, **_kwargs: Any) -> Future[Any]:
            return Future()

    nb = ttk.Notebook(tk_root)
    dash = SimpleNamespace(
        root=tmp_path,
        window=tk_root,
        executor=_FakeExecutor(),
        degraded_panels=set(),
    )
    panel = ModelLaboratoryPanel(dash, nb)  # type: ignore[arg-type]
    tab_titles = [panel.sub_notebook.tab(i, "text") for i in range(panel.sub_notebook.index("end"))]
    assert tab_titles[:4] == [
        "Research Datasets",
        "Experiment Runner",
        "Results & Comparison",
        "Candidate Review",
    ]
    plan = panel._stage_hypothesis_plan()
    assert plan is not None
    assert panel._staged_plan == plan
    assert panel.sub_notebook.index(panel.sub_notebook.select()) == 1


def test_end_to_end_stage_run_experiment_runner_to_candidate_review(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    """Deterministic E2E test: Stage -> ExperimentRunner -> WalkForward -> Payout -> Decision -> UI."""
    ensure_reservation_file(tmp_path)
    base_dir = tmp_path / "data" / "datasets"
    cat = DatasetCatalog(base_dir / "catalog.db")
    t0 = int(datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp())
    candles = _make_synthetic_candles(t0, 1500)
    res = write_candles_parquet(candles, base_dir, source="iqoption", catalog=cat)
    p = Path(res.catalog_entry.file_path)
    if not p.is_absolute():
        p = base_dir / p
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    src = DiscoveredSource(
        source_id=res.catalog_entry.dataset_id,
        source_type="CATALOG_PARQUET",
        path=p,
        candle_count=len(candles),
        from_ts=candles[0].from_ts,
        to_ts=candles[-1].to_ts,
        from_utc=datetime.fromtimestamp(candles[0].from_ts, UTC).isoformat(),
        to_utc=datetime.fromtimestamp(candles[-1].to_ts, UTC).isoformat(),
        is_eligible=True,
        exclusion_reason=None,
        provenance_class="LEGACY_AUTHENTIC_COLLECTION",
        wallet_classification="UNKNOWN",
        sha256_checksum=sha,
    )
    snap = ResearchDatasetManager(tmp_path).prepare_dataset([src], snapshot_id="rds_e2e_synth")

    class _FakeExecutor:
        def submit(self, _fn: Any, *_args: Any, **_kwargs: Any) -> Future[Any]:
            return Future()

    nb = ttk.Notebook(tk_root)
    dash = SimpleNamespace(
        root=tmp_path,
        window=tk_root,
        executor=_FakeExecutor(),
        degraded_panels=set(),
    )
    panel = ModelLaboratoryPanel(dash, nb)  # type: ignore[arg-type]
    panel.hypothesis_max_trials.delete(0, "end")
    panel.hypothesis_max_trials.insert(0, "2")
    plan = panel._stage_hypothesis_plan()
    assert plan is not None

    runner = ExperimentRunner(tmp_path)
    summary = runner.run_suite(snapshot_id=snap.manifest.snapshot_id, plan=plan)
    assert summary.completed_trials == 2
    assert summary.execution_authority == "NONE"

    panel._update_candidate_review_from_suite(summary)
    review_text = panel.candidate_review_text.get("1.0", tk.END)
    assert summary.suite_id in review_text
    assert "Authority: NONE" in review_text
    assert len(panel._last_decisions) == 2
    assert all(
        d.decision
        not in (
            ResearchDecision.DEVELOPMENT_CANDIDATE,
            ResearchDecision.READY_FOR_INDEPENDENT_CONFIRMATION,
        )
        for _, d in panel._last_decisions
    )


def test_decision_criteria_rejects_548_accuracy_at_80_percent_payout() -> None:
    """At 80% payout, break-even is 55.56%; 54.8% accuracy (>=54.5% floor) must NOT pass."""
    rep = WalkForwardEvaluationReport(
        trial_id="t_80_payout",
        model_family="logistic_regression",
        feature_set="price_action",
        feature_count=12,
        hyperparameters={},
        calibration_method="sigmoid",
        confidence_threshold=0.55,
        target_horizon_bars=1,
        tie_policy="exclude",
        fold_count=3,
        fold_results=(),
        total_valid_opportunities=1000,
        total_selected_samples=500,
        total_wins=274,
        total_losses=226,
        total_ties=0,
        pooled_decisive_accuracy=0.548,
        pooled_coverage=0.50,
        pooled_brier_score=0.248,
        pooled_log_loss=0.690,
        pooled_ece=0.015,
        worst_fold_accuracy=0.54,
        fold_accuracy_std=0.01,
        majority_baseline_accuracy_on_mask=0.50,
        baseline_improvement_pct=4.8,
        hypothetical_expectancy_85=0.0138,
        payout_sensitivity={0.80: -0.0136, 0.85: 0.0138},
        wilson_ci_95=(0.50, 0.59),
        day_block_bootstrap_ci_95=None,
        two_day_block_sensitivity_ci_95=None,
        verdict="NO_DEMONSTRATED_EDGE",
        research_disposition="NO_DEMONSTRATED_EDGE",
    )
    payout_80 = evaluate_payout_economics(
        [1] * 274 + [0] * 226,
        [0.60] * 500,
        payout_rate=0.80,
        selective_threshold=0.55,
        fold_ids=[i % 3 for i in range(500)],
    )
    dec = evaluate_research_decision(rep, payout=payout_80)
    assert dec.gate_results["min_accuracy"] is True
    assert dec.gate_results["above_payout_break_even"] is False
    assert dec.gate_results["min_ev_per_signal"] is False
    assert dec.decision != ResearchDecision.DEVELOPMENT_CANDIDATE
    assert dec.decision != ResearchDecision.READY_FOR_INDEPENDENT_CONFIRMATION
