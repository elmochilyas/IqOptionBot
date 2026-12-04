"""Consolidated Research Intelligence & Strategy Discovery Engine (Milestone 2).

Unifies:
1. Structured Hypothesis Registry (A-F) grounded in prior H1/H5/Phase 45 evidence.
2. Bounded ExperimentPlan builder reusing CausalFeaturePipelineV2 & ExperimentRunner.
3. Payout-aware strategy evaluation (strictly separated from predictive quality).
4. Dependence-aware paired baseline comparison (day-block + Holm-Bonferroni).
5. Transparent Research Decision Engine with explicit gate criteria.

Maintains NO_DEMONSTRATED_EDGE, genuine execution DISABLED, Execution Authority NONE.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Final

import numpy as np

from iqoption_research.ml.experiment_plan import ExperimentPlan, ExperimentTrialSpec
from iqoption_research.ml.targets.specs import TargetType, TiePolicy
from iqoption_research.ml.walk_forward import (
    WalkForwardEvaluationReport,
    compute_day_block_bootstrap_ci,
)

DEFAULT_HYPOTHETICAL_PAYOUT: Final[float] = 0.85


# ==============================================================================
# 1. STRUCTURED HYPOTHESIS REGISTRY (A-F)
# ==============================================================================


@dataclass(frozen=True, slots=True)
class HypothesisSpec:
    """Preregistered scientific hypothesis specification."""

    hypothesis_id: str
    category: str  # "A" .. "F"
    title: str
    market_behavior: str
    feature_preset: str
    supported_horizons: tuple[int, ...]
    model_families: tuple[str, ...]
    expected_criteria: str
    baseline_comparison: str
    prior_evidence_note: str
    new_evidence_justification: str
    limitations: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


HYPOTHESIS_REGISTRY: Final[tuple[HypothesisSpec, ...]] = (
    HypothesisSpec(
        hypothesis_id="HYP_A_MOMENTUM_REVERSAL",
        category="A",
        title="Short-Term Price Momentum & Reversal",
        market_behavior="Micro-horizon continuation vs mean-reversion in M1 candle bodies/wicks.",
        feature_preset="price_action_only",
        supported_horizons=(1, 5),
        model_families=(
            "majority_class",
            "rule_based_momentum",
            "rule_based_reversal",
            "logistic_regression",
        ),
        expected_criteria="Out-of-fold ROC AUC > 0.525, Brier improvement > 0.002 vs momentum/majority, positive EV at >=0.85 payout.",
        baseline_comparison="Matched evaluation against MajorityClass and RuleBasedMomentum on identical timestamps.",
        prior_evidence_note="Prior H1/H5 ablations on 78,386 R1 candles yielded AUC 0.490-0.508 (no edge).",
        new_evidence_justification="Requires fresh R2/out-of-sample data or strict selective thresholding to test non-stationarity.",
        limitations="Single-timeframe M1 microstructure only; high spread/noise sensitivity.",
    ),
    HypothesisSpec(
        hypothesis_id="HYP_B_VOLATILITY_CONDITIONED",
        category="B",
        title="Volatility-Conditioned Predictability",
        market_behavior="Whether ATR/rolling volatility expansion or compression modulates directional predictability.",
        feature_preset="price_action_volatility",
        supported_horizons=(1, 5),
        model_families=(
            "majority_class",
            "logistic_regression",
            "random_forest",
            "hist_gradient_boosting",
        ),
        expected_criteria="Consistent accuracy & Brier gain across >=3 chronological folds in non-low-vol regimes.",
        baseline_comparison="Matched evaluation against MajorityClass on identical volatility-filtered mask.",
        prior_evidence_note="Cumulative price_action_volatility_trend showed no pooled R1 edge.",
        new_evidence_justification="Isolates volatility conditioning without trend/temporal dilution.",
        limitations="Volatility clustering creates strong serial dependence; requires day-block uncertainty.",
    ),
    HypothesisSpec(
        hypothesis_id="HYP_C_TREND_VS_RANGING",
        category="C",
        title="Trend vs Ranging Market Behavior",
        market_behavior="Directional persistence in trending vs mean-reversion in ranging M1 regimes.",
        feature_preset="price_action_volatility_trend",
        supported_horizons=(1, 5),
        model_families=(
            "majority_class",
            "logistic_regression",
            "extra_trees",
            "hist_gradient_boosting",
        ),
        expected_criteria="Stratified regime AUC > 0.53 with positive fold stability (>= 67% folds).",
        baseline_comparison="Matched evaluation against RuleBasedMomentum and MajorityClass per regime.",
        prior_evidence_note="R1 pooled accuracy ~0.50 across all 24 cumulative features.",
        new_evidence_justification="Tests regime-stratified separation rather than pooled averages.",
        limitations="Regime boundaries are descriptive only; small sample counts in extreme regimes.",
    ),
    HypothesisSpec(
        hypothesis_id="HYP_D_TEMPORAL_SESSIONS",
        category="D",
        title="Temporal & Market-Session Effects",
        market_behavior="Intraday UTC hour and Forex session (Tokyo/London/NY/Overlap) conditional predictability.",
        feature_preset="price_action_volatility_trend_temporal",
        supported_horizons=(1, 5),
        model_families=(
            "majority_class",
            "logistic_regression",
            "random_forest",
            "hist_gradient_boosting",
        ),
        expected_criteria="Session-stratified improvement surviving Holm-Bonferroni correction across sessions.",
        baseline_comparison="Matched evaluation against MajorityClass within identical UTC sessions.",
        prior_evidence_note="Full 28-feature preset showed ~0.50 pooled accuracy in R1.",
        new_evidence_justification="Tests whether session-specific liquidity shifts create localized predictability.",
        limitations="Multiple-testing burden across 5 sessions requires strict Holm correction.",
    ),
    HypothesisSpec(
        hypothesis_id="HYP_E_CAUSAL_MULTI_TIMEFRAME",
        category="E",
        title="Causal Multi-Timeframe Context",
        market_behavior="Point-in-time M5/M15 structural context joined causally to M1 decision boundaries.",
        feature_preset="price_action_volatility_trend",
        supported_horizons=(5,),
        model_families=("majority_class", "logistic_regression", "hist_gradient_boosting"),
        expected_criteria="Must exceed M1-only baseline on identical evaluation timestamps with Holm-adjusted p < 0.05.",
        baseline_comparison="Paired comparison against M1-only logistic_regression on identical timestamps.",
        prior_evidence_note="Phase 45 native M1+M5+M15 lowered decisive accuracy (0.5205 -> 0.4756); no Holm significance.",
        new_evidence_justification="Only justified on fresh post-R1 data or new causal horizon combinations; never repeats Phase 45 on R1.",
        limitations="Higher-timeframe bars reduce effective independent sample size.",
    ),
    HypothesisSpec(
        hypothesis_id="HYP_F_SELECTIVE_REGIME_PREDICTION",
        category="F",
        title="Selective Prediction Under Market Regimes",
        market_behavior="High-confidence abstention (UP/DOWN/SKIP) conditioned on calibrated probabilities.",
        feature_preset="price_action_volatility_trend_temporal",
        supported_horizons=(1, 5),
        model_families=(
            "majority_class",
            "logistic_regression",
            "random_forest",
            "hist_gradient_boosting",
        ),
        expected_criteria="Calibrated ECE <= 0.03, accepted signals >= 200, EV > 0 at 0.85 payout across >= 67% folds.",
        baseline_comparison="Matched comparison on exact accepted-signal mask against MajorityClass.",
        prior_evidence_note="Unselective full-coverage R1 runs had ~0.50 accuracy (< 0.5405 break-even at 0.85 payout).",
        new_evidence_justification="Tests whether probability calibration + abstention isolates a positive-EV subset.",
        limitations="High thresholds shrink sample size and widen confidence intervals.",
    ),
    HypothesisSpec(
        hypothesis_id="HYP_G_MULTI_ASSET_SYNCHRONIZED_CONTEXT",
        category="G",
        title="Synchronized Multi-Asset Cross-Pair Context (Arm A vs Arm B)",
        market_behavior=(
            "Tests whether causally aligned regular-market cross-pair features "
            "(lagged USD-normalized returns, rolling correlations, relative momentum/vol, "
            "directional agreement, and triangular divergence) add incremental predictive value "
            "beyond EURUSD-only features."
        ),
        feature_preset="price_action_volatility_trend_temporal",
        supported_horizons=(1,),
        model_families=("logistic_regression", "random_forest"),
        expected_criteria=(
            "Arm B must outperform matched Arm A on identical timestamps (AUC, log loss, Brier, "
            "EV at 0.85 payout) with Holm-adjusted p < 0.05 across the predefined comparison family."
        ),
        baseline_comparison=(
            "Controlled Arm B (EURUSD + cross-asset) vs Arm A (EURUSD-only) on identical "
            "eligible timestamps, partitions, hyperparameters, calibration, and threshold."
        ),
        prior_evidence_note="Single-asset EURUSD R1 runs yielded NO_DEMONSTRATED_EDGE.",
        new_evidence_justification="Introduces genuinely new cross-pair market information.",
        limitations="Requires synchronized verified regular-market snapshots across all pairs.",
    ),
)

HYPOTHESIS_BY_ID: Final[dict[str, HypothesisSpec]] = {
    h.hypothesis_id: h for h in HYPOTHESIS_REGISTRY
}


def build_experiment_plan_for_hypothesis(
    hypothesis_id: str,
    *,
    horizon_bars: int = 1,
    model_families: Sequence[str] | None = None,
    calibration_method: str = "sigmoid",
    confidence_threshold: float = 0.55,
    max_trials: int = 6,
    seed: int = 42,
) -> ExperimentPlan:
    """Build a bounded ExperimentPlan for a preregistered hypothesis."""
    if hypothesis_id not in HYPOTHESIS_BY_ID:
        raise ValueError(f"Unknown hypothesis_id: {hypothesis_id}")
    spec = HYPOTHESIS_BY_ID[hypothesis_id]
    if horizon_bars not in (1, 5):
        raise ValueError(
            f"Canonical contract supports horizon_bars 1 (H1) or 5 (H5), got {horizon_bars}"
        )

    families = list(model_families) if model_families else list(spec.model_families)
    if "majority_class" not in families:
        families.insert(0, "majority_class")
    families = families[: max(1, max_trials)]

    target_dict = {
        "target_type": TargetType.DIRECTION_BINARY.value,
        "horizon_bars": horizon_bars,
        "flat_threshold_pips": 0.0,
        "pip_size": 1e-4,
        "tie_policy": TiePolicy.EXCLUDE.value,
    }

    trials: list[ExperimentTrialSpec] = []
    for idx, fam in enumerate(families, start=1):
        is_baseline = fam in (
            "majority_class",
            "seeded_random",
            "rule_based_momentum",
            "rule_based_reversal",
        )
        trials.append(
            ExperimentTrialSpec(
                trial_id=f"{spec.hypothesis_id}_H{horizon_bars}_{idx:02d}_{fam}",
                model_family=fam,
                feature_set=spec.feature_preset,
                hyperparameters={"random_state": seed} if not is_baseline else {},
                calibration_method="none" if is_baseline else calibration_method,
                confidence_threshold=0.50 if is_baseline else confidence_threshold,
                target_spec_dict=dict(target_dict),
                search_budget_category="baseline" if is_baseline else "default",
            )
        )

    plan_id = f"plan_{spec.hypothesis_id}_H{horizon_bars}_{seed}"
    created_utc = datetime.now(UTC).isoformat()
    draft = ExperimentPlan(
        plan_id=plan_id,
        created_at_utc=created_utc,
        description=f"{spec.title} (H{horizon_bars}): {spec.market_behavior}",
        target_horizon_bars=horizon_bars,
        tie_policy=TiePolicy.EXCLUDE.value,
        feature_ablation_groups=(spec.feature_preset,),
        model_families=tuple(families),
        calibration_methods=(calibration_method,),
        confidence_thresholds=(confidence_threshold,),
        min_selected_samples=50,
        min_coverage=0.01,
        trials=tuple(trials),
        plan_sha256="",
    )
    payload = draft.to_dict()
    payload["plan_sha256"] = ""
    plan_sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    return ExperimentPlan(
        plan_id=draft.plan_id,
        created_at_utc=draft.created_at_utc,
        description=draft.description,
        target_horizon_bars=draft.target_horizon_bars,
        tie_policy=draft.tie_policy,
        feature_ablation_groups=draft.feature_ablation_groups,
        model_families=draft.model_families,
        calibration_methods=draft.calibration_methods,
        confidence_thresholds=draft.confidence_thresholds,
        min_selected_samples=draft.min_selected_samples,
        min_coverage=draft.min_coverage,
        trials=draft.trials,
        plan_sha256=plan_sha,
    )


# ==============================================================================
# 2. PAYOUT-AWARE STRATEGY EVALUATION
# ==============================================================================


@dataclass(frozen=True, slots=True)
class PayoutScenarioReport:
    """Hypothetical payout-aware strategy evaluation (separate from predictive quality)."""

    payout_rate: float
    break_even_probability: float
    selective_threshold: float
    total_observations: int
    accepted_signals: int
    abstention_rate: float
    coverage: float
    wins: int
    losses: int
    ties: int
    decisive_win_rate: float | None
    expected_value_per_signal: float | None
    simulated_net_return: float
    max_drawdown: float
    max_consecutive_losses: int
    positive_fold_count: int
    total_folds: int
    fold_stability_ratio: float
    disclaimer: str = (
        "HYPOTHETICAL PAYOUT SIMULATION ONLY. NOT ACTUAL BROKER PAYOUTS OR PROOF OF PROFITABILITY."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_payout_economics(
    y_true: Sequence[int] | np.ndarray,
    p_up: Sequence[float] | np.ndarray,
    *,
    payout_rate: float = DEFAULT_HYPOTHETICAL_PAYOUT,
    selective_threshold: float = 0.55,
    tie_mask: Sequence[bool] | np.ndarray | None = None,
    fold_ids: Sequence[int] | np.ndarray | None = None,
) -> PayoutScenarioReport:
    """Compute hypothetical binary-option payout metrics on out-of-sample predictions.

    Ties (where close_future == close_decision) are counted as ties (0 PnL), never as wins.
    """
    if payout_rate <= 0.0 or payout_rate > 1.0:
        raise ValueError(f"payout_rate must be in (0, 1], got {payout_rate}")
    if selective_threshold < 0.5 or selective_threshold >= 1.0:
        raise ValueError(f"selective_threshold must be in [0.5, 1.0), got {selective_threshold}")

    yt = np.asarray(y_true, dtype=int)
    pu = np.asarray(p_up, dtype=float)
    total = len(yt)
    if total != len(pu):
        raise ValueError("y_true and p_up must have identical length")
    ties_arr = (
        np.asarray(tie_mask, dtype=bool) if tie_mask is not None else np.zeros(total, dtype=bool)
    )
    folds_arr = (
        np.asarray(fold_ids, dtype=int) if fold_ids is not None else np.zeros(total, dtype=int)
    )

    break_even = 1.0 / (1.0 + payout_rate)
    if total == 0:
        return PayoutScenarioReport(
            payout_rate=payout_rate,
            break_even_probability=break_even,
            selective_threshold=selective_threshold,
            total_observations=0,
            accepted_signals=0,
            abstention_rate=1.0,
            coverage=0.0,
            wins=0,
            losses=0,
            ties=0,
            decisive_win_rate=None,
            expected_value_per_signal=None,
            simulated_net_return=0.0,
            max_drawdown=0.0,
            max_consecutive_losses=0,
            positive_fold_count=0,
            total_folds=0,
            fold_stability_ratio=0.0,
        )

    up_mask = pu >= selective_threshold
    down_mask = (1.0 - pu) >= selective_threshold
    accepted_mask = up_mask | down_mask
    accepted = int(np.sum(accepted_mask))
    coverage = accepted / float(total)
    abstention_rate = 1.0 - coverage

    wins = 0
    losses = 0
    ties = 0
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    cur_consec_loss = 0
    max_consec_loss = 0
    fold_pnl: dict[int, float] = {}

    for i in range(total):
        if not accepted_mask[i]:
            continue
        fid = int(folds_arr[i])
        fold_pnl.setdefault(fid, 0.0)
        if ties_arr[i]:
            ties += 1
            cur_consec_loss = 0
            continue
        pred_up = bool(up_mask[i])
        actual_up = bool(yt[i] == 1)
        if pred_up == actual_up:
            wins += 1
            pnl = payout_rate
            cur_consec_loss = 0
        else:
            losses += 1
            pnl = -1.0
            cur_consec_loss += 1
            if cur_consec_loss > max_consec_loss:
                max_consec_loss = cur_consec_loss
        equity += pnl
        fold_pnl[fid] += pnl
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd

    decisive = wins + losses
    win_rate = (wins / float(decisive)) if decisive > 0 else None
    ev = (equity / float(accepted)) if accepted > 0 else None
    unique_folds = sorted({int(x) for x in folds_arr.tolist()})
    pos_folds = sum(1 for fid in unique_folds if fold_pnl.get(fid, 0.0) > 0.0)
    stability = (pos_folds / float(len(unique_folds))) if unique_folds else 0.0

    return PayoutScenarioReport(
        payout_rate=payout_rate,
        break_even_probability=break_even,
        selective_threshold=selective_threshold,
        total_observations=total,
        accepted_signals=accepted,
        abstention_rate=abstention_rate,
        coverage=coverage,
        wins=wins,
        losses=losses,
        ties=ties,
        decisive_win_rate=win_rate,
        expected_value_per_signal=ev,
        simulated_net_return=equity,
        max_drawdown=max_dd,
        max_consecutive_losses=max_consec_loss,
        positive_fold_count=pos_folds,
        total_folds=len(unique_folds),
        fold_stability_ratio=stability,
    )


def payout_from_walk_forward_report(
    report: WalkForwardEvaluationReport,
    *,
    payout_rate: float = DEFAULT_HYPOTHETICAL_PAYOUT,
) -> PayoutScenarioReport:
    """Build a PayoutScenarioReport from ExperimentRunner's WalkForwardEvaluationReport."""
    break_even = 1.0 / (1.0 + payout_rate)
    total_obs = int(report.total_valid_opportunities)
    accepted = int(report.total_selected_samples)
    coverage = float(report.pooled_coverage)
    abstention = max(0.0, 1.0 - coverage)
    wins = int(report.total_wins)
    losses = int(report.total_losses)
    ties = int(report.total_ties)
    net_return = wins * payout_rate - losses * 1.0
    ev = (net_return / float(accepted)) if accepted > 0 else None

    fold_results = report.fold_results
    pos_folds = 0
    for f in fold_results:
        f_pnl = f.wins * payout_rate - f.losses * 1.0
        if f_pnl > 0.0:
            pos_folds += 1
    total_folds = len(fold_results)
    stability = (pos_folds / float(total_folds)) if total_folds > 0 else 0.0

    return PayoutScenarioReport(
        payout_rate=payout_rate,
        break_even_probability=break_even,
        selective_threshold=float(report.confidence_threshold),
        total_observations=total_obs,
        accepted_signals=accepted,
        abstention_rate=abstention,
        coverage=coverage,
        wins=wins,
        losses=losses,
        ties=ties,
        decisive_win_rate=report.pooled_decisive_accuracy,
        expected_value_per_signal=ev,
        simulated_net_return=net_return,
        max_drawdown=0.0,
        max_consecutive_losses=0,
        positive_fold_count=pos_folds,
        total_folds=total_folds,
        fold_stability_ratio=stability,
    )


def sweep_development_thresholds(
    y_true: Sequence[int] | np.ndarray,
    p_up: Sequence[float] | np.ndarray,
    *,
    payout_rate: float = DEFAULT_HYPOTHETICAL_PAYOUT,
    thresholds: Sequence[float] = (0.50, 0.52, 0.55, 0.57, 0.60, 0.65),
    tie_mask: Sequence[bool] | np.ndarray | None = None,
    fold_ids: Sequence[int] | np.ndarray | None = None,
) -> list[PayoutScenarioReport]:
    """Evaluate threshold grid strictly on development predictions (never R3)."""
    return [
        evaluate_payout_economics(
            y_true,
            p_up,
            payout_rate=payout_rate,
            selective_threshold=float(thr),
            tie_mask=tie_mask,
            fold_ids=fold_ids,
        )
        for thr in thresholds
    ]


# ==============================================================================
# 3. PAIRED COMPARISON & DEPENDENCE-AWARE UNCERTAINTY
# ==============================================================================


@dataclass(frozen=True, slots=True)
class PairedComparisonResult:
    """Matched-observation paired comparison accounting for day-level serial dependence."""

    matched_observations: int
    n_day_blocks: int
    candidate_accuracy: float | None
    baseline_accuracy: float | None
    accuracy_delta: float | None
    day_block_ci_low: float | None
    day_block_ci_high: float | None
    candidate_brier: float | None
    baseline_brier: float | None
    brier_improvement: float | None
    block_t_stat: float | None
    approx_two_sided_p: float | None
    holm_adjusted_p: float | None
    statistically_significant_holm: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_baseline_comparison(
    y_true: Sequence[int] | np.ndarray,
    cand_pred: Sequence[int] | np.ndarray,
    cand_prob: Sequence[float] | np.ndarray,
    base_pred: Sequence[int] | np.ndarray,
    base_prob: Sequence[float] | np.ndarray,
    timestamps: Sequence[int] | np.ndarray,
    *,
    selected_mask: Sequence[bool] | np.ndarray | None = None,
    n_hypotheses: int = 1,
    bootstrap_replicates: int = 1000,
    seed: int = 42,
) -> PairedComparisonResult:
    """Compare candidate vs baseline on identical eligible timestamps with day-block uncertainty."""
    yt = np.asarray(y_true, dtype=int)
    cp = np.asarray(cand_pred, dtype=int)
    cp_prob = np.asarray(cand_prob, dtype=float)
    bp = np.asarray(base_pred, dtype=int)
    bp_prob = np.asarray(base_prob, dtype=float)
    ts = np.asarray(timestamps, dtype=int)
    mask = (
        np.asarray(selected_mask, dtype=bool)
        if selected_mask is not None
        else np.ones(len(yt), dtype=bool)
    )

    n = int(np.sum(mask))
    if n == 0:
        return PairedComparisonResult(
            matched_observations=0,
            n_day_blocks=0,
            candidate_accuracy=None,
            baseline_accuracy=None,
            accuracy_delta=None,
            day_block_ci_low=None,
            day_block_ci_high=None,
            candidate_brier=None,
            baseline_brier=None,
            brier_improvement=None,
            block_t_stat=None,
            approx_two_sided_p=None,
            holm_adjusted_p=None,
            statistically_significant_holm=False,
        )

    yt_s = yt[mask]
    cp_s = cp[mask]
    cp_prob_s = cp_prob[mask]
    bp_s = bp[mask]
    bp_prob_s = bp_prob[mask]
    ts_s = ts[mask]

    cand_acc = float(np.mean(cp_s == yt_s))
    base_acc = float(np.mean(bp_s == yt_s))
    acc_delta = cand_acc - base_acc

    cand_brier = float(np.mean((cp_prob_s - yt_s) ** 2))
    base_brier = float(np.mean((bp_prob_s - yt_s) ** 2))
    brier_imp = base_brier - cand_brier

    ci_low, ci_high = compute_day_block_bootstrap_ci(
        yt_s, cp_s, ts_s, replicates=bootstrap_replicates, seed=seed
    )

    # Group paired accuracy differences by UTC day to respect serial dependence.
    day_deltas: dict[str, list[float]] = {}
    for i in range(n):
        day_key = datetime.fromtimestamp(int(ts_s[i]), UTC).strftime("%Y-%m-%d")
        d = (1.0 if cp_s[i] == yt_s[i] else 0.0) - (1.0 if bp_s[i] == yt_s[i] else 0.0)
        day_deltas.setdefault(day_key, []).append(d)

    block_means = np.array([np.mean(v) for v in day_deltas.values()], dtype=float)
    k = len(block_means)
    t_stat: float | None = None
    p_val: float | None = None
    holm_p: float | None = None
    if k >= 2:
        sd = float(np.std(block_means, ddof=1))
        if sd > 0.0:
            t_stat = float(np.mean(block_means) / (sd / math.sqrt(k)))
            # Normal approximation for large-sample day blocks (conservative Holm adjustment).
            p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
            holm_p = min(1.0, p_val * max(1, n_hypotheses))

    return PairedComparisonResult(
        matched_observations=n,
        n_day_blocks=k,
        candidate_accuracy=cand_acc,
        baseline_accuracy=base_acc,
        accuracy_delta=acc_delta,
        day_block_ci_low=ci_low,
        day_block_ci_high=ci_high,
        candidate_brier=cand_brier,
        baseline_brier=base_brier,
        brier_improvement=brier_imp,
        block_t_stat=t_stat,
        approx_two_sided_p=p_val,
        holm_adjusted_p=holm_p,
        statistically_significant_holm=bool(holm_p is not None and holm_p < 0.05 and acc_delta > 0),
    )


# ==============================================================================
# 4. RESEARCH DECISION ENGINE
# ==============================================================================


class ResearchDecision(StrEnum):
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NO_DEMONSTRATED_EDGE = "NO_DEMONSTRATED_EDGE"
    REJECTED = "REJECTED"
    DEVELOPMENT_CANDIDATE = "DEVELOPMENT_CANDIDATE"
    READY_FOR_INDEPENDENT_CONFIRMATION = "READY_FOR_INDEPENDENT_CONFIRMATION"


@dataclass(frozen=True, slots=True)
class DecisionCriteria:
    """Preregistered gates required before any candidate advancement."""

    min_accepted_signals: int = 200
    min_accuracy: float = 0.545
    min_baseline_improvement_pct: float = 0.5
    max_ece: float = 0.03
    min_ev_per_signal: float = 0.01
    min_fold_stability: float = 0.67


@dataclass(frozen=True, slots=True)
class ResearchDecisionReport:
    decision: ResearchDecision
    reasons: tuple[str, ...]
    gate_results: dict[str, bool]
    execution_authority: str = "NONE"
    genuine_execution_disabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "gate_results": dict(self.gate_results),
            "execution_authority": self.execution_authority,
            "genuine_execution_disabled": self.genuine_execution_disabled,
        }


def evaluate_research_decision(
    report: WalkForwardEvaluationReport,
    payout: PayoutScenarioReport | None = None,
    paired: PairedComparisonResult | None = None,
    *,
    criteria: DecisionCriteria | None = None,
    has_independent_confirmatory_protocol: bool = False,
) -> ResearchDecisionReport:
    """Determine research decision conservatively from development evidence.

    Never promotes weak candidates and never grants broker execution authority.
    """
    crit = criteria or DecisionCriteria()
    reasons: list[str] = []

    is_baseline = report.model_family in (
        "majority_class",
        "seeded_random",
        "rule_based_momentum",
        "rule_based_reversal",
    )
    if is_baseline:
        return ResearchDecisionReport(
            decision=ResearchDecision.NO_DEMONSTRATED_EDGE,
            reasons=("Reference baseline model is never promoted as a strategy candidate.",),
            gate_results={"is_non_baseline": False},
        )

    eff_payout = payout if payout is not None else payout_from_walk_forward_report(report)

    accepted = eff_payout.accepted_signals
    if accepted < crit.min_accepted_signals:
        reasons.append(
            f"Accepted signals ({accepted}) < required minimum ({crit.min_accepted_signals})."
        )
        return ResearchDecisionReport(
            decision=ResearchDecision.INSUFFICIENT_EVIDENCE,
            reasons=tuple(reasons),
            gate_results={"min_accepted_signals": False},
        )

    acc = report.pooled_decisive_accuracy
    acc_ok = acc is not None and acc >= crit.min_accuracy
    if not acc_ok:
        reasons.append(f"Decisive accuracy ({acc}) < threshold ({crit.min_accuracy}).")

    be_prob = eff_payout.break_even_probability
    be_ok = acc is not None and acc > be_prob
    if not be_ok:
        reasons.append(
            f"Decisive accuracy ({acc}) <= break-even ({be_prob:.4f} at {eff_payout.payout_rate:.0%} payout)."
        )

    base_imp = report.baseline_improvement_pct
    imp_ok = (
        (paired.accuracy_delta is not None and paired.accuracy_delta > 0)
        if paired is not None
        else (base_imp is not None and base_imp >= crit.min_baseline_improvement_pct)
    )
    if not imp_ok:
        reasons.append(
            f"Baseline improvement ({base_imp}%) < {crit.min_baseline_improvement_pct}%."
        )

    ece_ok = report.pooled_ece <= crit.max_ece
    if not ece_ok:
        reasons.append(f"Calibration error ECE ({report.pooled_ece}) > max ({crit.max_ece}).")

    ev = eff_payout.expected_value_per_signal
    ev_ok = ev is not None and ev >= crit.min_ev_per_signal
    if not ev_ok:
        reasons.append(f"Payout-aware EV ({ev}) < min ({crit.min_ev_per_signal}).")

    stab_ok = eff_payout.fold_stability_ratio >= crit.min_fold_stability
    if not stab_ok:
        stab_val = eff_payout.fold_stability_ratio
        reasons.append(f"Fold stability ({stab_val:.2f}) < min ({crit.min_fold_stability:.2f}).")

    if paired is None:
        paired_ok = False
        reasons.append("Paired day-block statistical evidence is missing.")
    elif not paired.statistically_significant_holm:
        paired_ok = False
        reasons.append("Paired day-block comparison did not survive Holm-Bonferroni correction.")
    else:
        paired_ok = True

    gates = {
        "min_accepted_signals": True,
        "min_accuracy": acc_ok,
        "above_payout_break_even": be_ok,
        "min_baseline_improvement": imp_ok,
        "max_ece": ece_ok,
        "min_ev_per_signal": ev_ok,
        "min_fold_stability": stab_ok,
        "paired_holm_significance": paired_ok,
    }

    if all(gates.values()):
        if has_independent_confirmatory_protocol:
            return ResearchDecisionReport(
                decision=ResearchDecision.READY_FOR_INDEPENDENT_CONFIRMATION,
                reasons=(
                    "All development gates passed and an independent confirmatory protocol is attached.",
                ),
                gate_results=gates,
            )
        return ResearchDecisionReport(
            decision=ResearchDecision.DEVELOPMENT_CANDIDATE,
            reasons=(
                "All development gates passed. Remains a development candidate until frozen and "
                "evaluated on untouched R3 confirmatory data.",
            ),
            gate_results=gates,
        )

    if ev is not None and ev < -0.05:
        decision = ResearchDecision.REJECTED
    else:
        decision = ResearchDecision.NO_DEMONSTRATED_EDGE

    return ResearchDecisionReport(
        decision=decision,
        reasons=tuple(reasons),
        gate_results=gates,
    )


def evaluate_trial_from_prediction_evidence(
    report: WalkForwardEvaluationReport,
    df: Any,
    *,
    payout_rate: float = DEFAULT_HYPOTHETICAL_PAYOUT,
    n_hypotheses: int = 1,
) -> tuple[PayoutScenarioReport, PairedComparisonResult, ResearchDecisionReport]:
    """Compute payout, paired day-block comparison, and ResearchDecision from saved Parquet rows."""
    if len(df) == 0:
        payout = payout_from_walk_forward_report(report, payout_rate=payout_rate)
        dec = evaluate_research_decision(report, payout=payout, paired=None)
        empty_paired = paired_baseline_comparison([], [], [], [], [], [])
        return payout, empty_paired, dec

    y_true = df["actual_label"].to_numpy(dtype=int)
    p_cal = df["calibrated_prob_up"].to_numpy(dtype=float)
    cand_dir = df["predicted_direction"].tolist()
    cand_pred = [1 if d == "UP" else 0 for d in cand_dir]
    base_dir = df["baseline_direction"].tolist()
    base_pred = [1 if d == "UP" else 0 for d in base_dir]
    base_prob = df["baseline_prob_up"].to_numpy(dtype=float)
    ts = df["decision_ts"].to_numpy(dtype=int)
    accepted = df["accepted"].to_numpy(dtype=bool)
    folds = df["fold_index"].to_numpy(dtype=int)

    payout = evaluate_payout_economics(
        y_true,
        p_cal,
        payout_rate=payout_rate,
        selective_threshold=float(report.confidence_threshold),
        fold_ids=folds,
    )
    paired = paired_baseline_comparison(
        y_true,
        cand_pred,
        p_cal,
        base_pred,
        base_prob,
        ts,
        selected_mask=accepted,
        n_hypotheses=max(1, n_hypotheses),
    )
    decision = evaluate_research_decision(report, payout=payout, paired=paired)
    return payout, paired, decision
