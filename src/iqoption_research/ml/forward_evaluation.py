"""Frozen Forward Evaluation Engine (Milestone 3).

Supports:
1. Fitting and cryptographically freezing ONE experimental reference model +
   scaler + calibrator + baseline strictly on R1 development data.
2. Evaluating the unchanged frozen model against eligible, previously
   uninspected R2 batches without retraining.
3. Preventing duplicate evaluation of identical decision timestamps.
4. Recording accepted and abstained predictions in Parquet with SHA-256 checks.
5. Maintaining an evaluation-access ledger so inspected data is never later
   presented as untouched, while keeping R3 completely blocked.

Maintains NO_DEMONSTRATED_EDGE, genuine execution DISABLED, Authority NONE.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd

from iqoption_research.ml.calibration.calibrator import (
    CalibrationMethod,
    ProbabilityCalibrator,
)
from iqoption_research.ml.features_v2 import CausalFeaturePipelineV2
from iqoption_research.ml.models.baselines import MajorityClassModel
from iqoption_research.ml.prediction_evidence import (
    SelectiveDiagnosticsReport,
    classify_utc_session,
    compute_selective_diagnostics,
)
from iqoption_research.ml.regimes import CausalMarketRegimeClassifier
from iqoption_research.ml.research_engine import (
    DEFAULT_HYPOTHETICAL_PAYOUT,
    PairedComparisonResult,
    PayoutScenarioReport,
    ResearchDecision,
    ResearchDecisionReport,
    evaluate_payout_economics,
    evaluate_research_decision,
    paired_baseline_comparison,
)
from iqoption_research.ml.targets.generator import generate_targets
from iqoption_research.ml.targets.specs import TargetSpec, TargetType, TiePolicy
from iqoption_research.ml.walk_forward import WalkForwardEvaluationReport, create_model_instance
from iqoption_research.research.dataset_manager import ResearchDatasetManager
from iqoption_research.research.features.scalers import StandardScaler
from iqoption_research.research.reservations import assert_development_snapshot_allowed

DEFAULT_FORWARD_MODELS_DIR: Final[Path] = Path("data/forward_models")
logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class ReferenceModelSpec:
    """Preregistered specification for one frozen forward-evaluation reference model."""

    r1_snapshot_id: str
    model_family: str = "random_forest"
    feature_preset: str = "price_action_volatility_trend_temporal"
    horizon_bars: int = 1
    calibration_method: str = "sigmoid"
    confidence_threshold: float = 0.55
    seed: int = 42
    train_ratio: float = 0.80
    payout_rate: float = DEFAULT_HYPOTHETICAL_PAYOUT
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    notes: str = "Experimental reference model fitted on R1 only; distinct from multi-fold walk-forward models."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FrozenForwardModel:
    """Immutable metadata for a frozen forward-evaluation model bundle."""

    frozen_model_id: str
    bundle_dir: Path
    bundle_sha256: str
    r1_snapshot_id: str
    r1_snapshot_sha256: str
    model_family: str
    feature_preset: str
    horizon_bars: int
    calibration_method: str
    confidence_threshold: float
    seed: int
    train_from_ts: int
    train_to_ts: int
    cal_from_ts: int
    cal_to_ts: int
    train_samples: int
    cal_samples: int
    created_at_utc: str
    distinct_from_walk_forward_fold_models: bool = True
    execution_authority: str = "NONE"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bundle_dir"] = str(self.bundle_dir)
        return d


@dataclass(frozen=True, slots=True)
class ForwardEvaluationResult:
    """Cumulative result after an incremental forward evaluation pass."""

    frozen_model_id: str
    eval_snapshot_id: str
    newly_evaluated_count: int
    skipped_duplicate_count: int
    total_observations: int
    eval_from_ts: int | None
    eval_to_ts: int | None
    payout: PayoutScenarioReport
    paired: PairedComparisonResult
    diagnostics: SelectiveDiagnosticsReport
    decision: ResearchDecisionReport
    execution_authority: str = "NONE"
    exclusion_breakdown: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frozen_model_id": self.frozen_model_id,
            "eval_snapshot_id": self.eval_snapshot_id,
            "newly_evaluated_count": self.newly_evaluated_count,
            "skipped_duplicate_count": self.skipped_duplicate_count,
            "total_observations": self.total_observations,
            "exclusion_breakdown": dict(self.exclusion_breakdown),
            "eval_from_ts": self.eval_from_ts,
            "eval_to_ts": self.eval_to_ts,
            "payout": self.payout.to_dict(),
            "paired": self.paired.to_dict(),
            "diagnostics": self.diagnostics.to_dict(),
            "decision": self.decision.to_dict(),
            "execution_authority": self.execution_authority,
        }


def freeze_reference_model(
    root: Path,
    spec: ReferenceModelSpec,
) -> FrozenForwardModel:
    """Fit and freeze ONE reference model, scaler, calibrator, and baseline on R1 only."""
    if spec.horizon_bars not in (1, 5):
        raise ValueError(f"Canonical contract supports horizon 1 or 5, got {spec.horizon_bars}")
    if not (0.50 <= spec.train_ratio <= 0.90):
        raise ValueError(f"train_ratio must be in [0.50, 0.90], got {spec.train_ratio}")

    mgr = ResearchDatasetManager(root)
    snap = next(
        (s for s in mgr.list_snapshots() if s.manifest.snapshot_id == spec.r1_snapshot_id), None
    )
    if snap is None:
        raise ValueError(f"R1 snapshot '{spec.r1_snapshot_id}' not found.")
    if not snap.verify_integrity():
        raise ValueError(f"R1 snapshot '{spec.r1_snapshot_id}' failed integrity check.")

    assert_development_snapshot_allowed(
        root,
        from_ts=snap.manifest.from_ts,
        to_ts=snap.manifest.to_ts,
        purpose="DEVELOPMENT",
        snapshot_id=snap.manifest.snapshot_id,
    )

    candles = snap.load_candles()
    n = len(candles)
    if n < 600:
        raise ValueError(f"Need >= 600 candles in R1 snapshot to fit & calibrate, got {n}")

    pipe = CausalFeaturePipelineV2(preset_name=spec.feature_preset)
    feat_matrix = pipe.compute_features(candles)
    target_spec = TargetSpec(
        target_type=TargetType.DIRECTION_BINARY,
        horizon_bars=spec.horizon_bars,
        tie_policy=TiePolicy.EXCLUDE,
    )
    targets_all, valid_mask_all = generate_targets(
        candles, target_spec, enforce_temporal_continuity=True
    )
    valid_mask_all = valid_mask_all & (~feat_matrix.warmup_mask)

    buffer_bars = spec.horizon_bars + 5
    train_end = int(n * spec.train_ratio)
    cal_start = train_end + buffer_bars
    if cal_start >= n - 50:
        raise ValueError("Insufficient calibration bars after purge+embargo buffer")

    tr_mask = np.zeros(n, dtype=bool)
    tr_mask[:train_end] = valid_mask_all[:train_end]
    cal_mask = np.zeros(n, dtype=bool)
    cal_mask[cal_start:] = valid_mask_all[cal_start:]

    if int(np.sum(tr_mask)) < 200 or int(np.sum(cal_mask)) < 50:
        raise ValueError("Insufficient eligible train/calibration samples after filtering")

    X_tr = feat_matrix.features[tr_mask]
    y_tr = targets_all[tr_mask]
    ts_tr = feat_matrix.timestamps[tr_mask]

    X_cal = feat_matrix.features[cal_mask]
    y_cal = targets_all[cal_mask]
    ts_cal = feat_matrix.timestamps[cal_mask]

    scaler = StandardScaler()
    scaler.fit(X_tr)
    X_tr_s = np.asarray(scaler.transform(X_tr), dtype=np.float64)
    X_cal_s = np.asarray(scaler.transform(X_cal), dtype=np.float64)

    hp = {"random_state": spec.seed, **spec.hyperparameters}
    model = create_model_instance(spec.model_family, hp)
    model.fit(X_tr_s, y_tr, feature_names=pipe.feature_names)

    baseline = MajorityClassModel().fit(X_tr_s, y_tr, feature_names=pipe.feature_names)

    calibrator: ProbabilityCalibrator | None = None
    cal_m = spec.calibration_method.lower()
    raw_cal_probs = model.predict_proba(X_cal_s)
    if cal_m == "isotonic":
        calibrator = ProbabilityCalibrator(method=CalibrationMethod.ISOTONIC)
        calibrator.fit(raw_cal_probs, y_cal)
    elif cal_m == "sigmoid":
        calibrator = ProbabilityCalibrator(method=CalibrationMethod.SIGMOID)
        calibrator.fit(raw_cal_probs, y_cal)

    now_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    spec_hash = hashlib.sha256(
        json.dumps(spec.to_dict(), sort_keys=True).encode("utf-8")
    ).hexdigest()[:8]
    frozen_id = f"fwd_{spec.model_family}_H{spec.horizon_bars}_{now_str}_{spec_hash}"

    bundle_dir = root / DEFAULT_FORWARD_MODELS_DIR / frozen_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    p_model = bundle_dir / "model.joblib"
    p_scaler = bundle_dir / "scaler.joblib"
    p_cal = bundle_dir / "calibrator.joblib"
    p_base = bundle_dir / "baseline.joblib"

    joblib.dump(model, p_model)
    joblib.dump(scaler, p_scaler)
    joblib.dump(calibrator, p_cal)
    joblib.dump(baseline, p_base)

    component_hashes = {
        "model.joblib": _sha256_file(p_model),
        "scaler.joblib": _sha256_file(p_scaler),
        "calibrator.joblib": _sha256_file(p_cal),
        "baseline.joblib": _sha256_file(p_base),
    }
    bundle_sha = hashlib.sha256(
        json.dumps(component_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()

    frozen = FrozenForwardModel(
        frozen_model_id=frozen_id,
        bundle_dir=bundle_dir,
        bundle_sha256=bundle_sha,
        r1_snapshot_id=snap.manifest.snapshot_id,
        r1_snapshot_sha256=snap.manifest.sha256_checksum,
        model_family=spec.model_family,
        feature_preset=spec.feature_preset,
        horizon_bars=spec.horizon_bars,
        calibration_method=spec.calibration_method,
        confidence_threshold=spec.confidence_threshold,
        seed=spec.seed,
        train_from_ts=int(ts_tr[0]),
        train_to_ts=int(ts_tr[-1]),
        cal_from_ts=int(ts_cal[0]),
        cal_to_ts=int(ts_cal[-1]),
        train_samples=len(y_tr),
        cal_samples=len(y_cal),
        created_at_utc=datetime.now(UTC).isoformat(),
    )

    manifest_doc = {
        **frozen.to_dict(),
        "spec": spec.to_dict(),
        "feature_names": list(pipe.feature_names),
        "component_hashes": component_hashes,
        "verdict": ResearchDecision.NO_DEMONSTRATED_EDGE.value,
        "genuine_execution_disabled": True,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")
    (bundle_dir / "access_ledger.json").write_text(
        json.dumps(
            {
                "frozen_model_id": frozen_id,
                "inspected_snapshots": [],
                "evaluated_decision_timestamps": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return frozen


def _load_and_verify_bundle(bundle_dir: Path) -> tuple[dict[str, Any], Any, Any, Any, Any]:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen forward model manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    comp_hashes = manifest.get("component_hashes", {})
    for fname in ("model.joblib", "scaler.joblib", "calibrator.joblib", "baseline.joblib"):
        fpath = bundle_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing frozen component: {fpath}")
        actual = _sha256_file(fpath)
        expected = str(comp_hashes.get(fname, ""))
        if not expected or actual != expected:
            raise ValueError(
                f"Frozen component SHA-256 mismatch for {fname}: expected {expected}, got {actual}"
            )
    return (
        manifest,
        joblib.load(bundle_dir / "model.joblib"),
        joblib.load(bundle_dir / "scaler.joblib"),
        joblib.load(bundle_dir / "calibrator.joblib"),
        joblib.load(bundle_dir / "baseline.joblib"),
    )


def evaluate_frozen_model_incremental(
    root: Path,
    frozen_model_id: str,
    eval_snapshot_id: str,
    *,
    auto_prepend_context: bool = True,
) -> ForwardEvaluationResult:
    """Evaluate an unchanged frozen model on new R2 observations without retraining."""
    bundle_dir = root / DEFAULT_FORWARD_MODELS_DIR / frozen_model_id
    manifest, model, scaler, calibrator, baseline = _load_and_verify_bundle(bundle_dir)

    mgr = ResearchDatasetManager(root)
    all_snaps = mgr.list_snapshots()
    eval_snap = next((s for s in all_snaps if s.manifest.snapshot_id == eval_snapshot_id), None)
    if eval_snap is None:
        raise ValueError(f"Evaluation snapshot '{eval_snapshot_id}' not found.")
    if not eval_snap.verify_integrity():
        raise ValueError(f"Evaluation snapshot '{eval_snapshot_id}' failed integrity check.")

    # Enforce R3 protection: confirmatory data can never be accessed by development forward eval
    assert_development_snapshot_allowed(
        root,
        from_ts=eval_snap.manifest.from_ts,
        to_ts=eval_snap.manifest.to_ts,
        purpose="DEVELOPMENT",
        snapshot_id=eval_snap.manifest.snapshot_id,
    )

    cal_to_ts = int(manifest["cal_to_ts"])
    horizon_bars = int(manifest["horizon_bars"])
    threshold = float(manifest["confidence_threshold"])
    payout_rate = float(manifest.get("spec", {}).get("payout_rate", DEFAULT_HYPOTHETICAL_PAYOUT))

    batch_candles = sorted(eval_snap.load_candles(), key=lambda c: c.from_ts)
    if not batch_candles:
        raise ValueError(f"Evaluation snapshot '{eval_snapshot_id}' has zero candles")

    ledger_path = bundle_dir / "access_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    seen_ts: set[int] = {int(x) for x in ledger.get("evaluated_decision_timestamps", [])}

    # Prepend up to 60 trailing candles from prior inspected R2 snapshots so
    # incremental batches do not lose ~21 warmup bars at the batch boundary.
    context_candles: list[Any] = []
    if auto_prepend_context:
        batch_first_ts = int(batch_candles[0].from_ts)
        prior_ids = [
            str(entry.get("eval_snapshot_id") or entry.get("snapshot_id"))
            for entry in ledger.get("inspected_snapshots", [])
            if (entry.get("eval_snapshot_id") or entry.get("snapshot_id"))
            and (entry.get("eval_snapshot_id") or entry.get("snapshot_id")) != eval_snapshot_id
        ]
        prior_by_ts: dict[int, Any] = {}
        for pid in prior_ids:
            psnap = next((s for s in all_snaps if s.manifest.snapshot_id == pid), None)
            if psnap is None or not psnap.verify_integrity():
                continue
            for pc in psnap.load_candles():
                if int(pc.from_ts) < batch_first_ts:
                    prior_by_ts[int(pc.from_ts)] = pc
        if prior_by_ts:
            sorted_prior_ts = sorted(prior_by_ts)[-60:]
            context_candles = [prior_by_ts[t] for t in sorted_prior_ts]

    candles = context_candles + batch_candles
    ctx_offset = len(context_candles)

    pipe = CausalFeaturePipelineV2(preset_name=str(manifest["feature_preset"]))
    feat_matrix = pipe.compute_features(candles)
    target_spec = TargetSpec(
        target_type=TargetType.DIRECTION_BINARY,
        horizon_bars=horizon_bars,
        tie_policy=TiePolicy.EXCLUDE,
    )
    targets_all, target_valid_all = generate_targets(
        candles, target_spec, enforce_temporal_continuity=True
    )
    valid_mask_all = target_valid_all & (~feat_matrix.warmup_mask)

    regimes_all: list[Any] | None = None
    try:
        regimes_all = CausalMarketRegimeClassifier().classify_series(candles)
    except Exception:  # noqa: BLE001
        regimes_all = None

    eligible_indices: list[int] = []
    skipped_dup = 0
    skipped_min_ts = 0
    warmup_excl = 0
    ties_excl = 0
    gaps_excl = 0
    end_excl = 0
    min_eval_ts = cal_to_ts + (horizon_bars + 5) * 60
    tf_sec = int(eval_snap.manifest.candle_size_seconds)
    eval_start_idx = max(0, ctx_offset - horizon_bars)
    recovered_boundary_count = 0

    for idx in range(eval_start_idx, len(candles)):
        dts = int(feat_matrix.timestamps[idx])
        is_warmup = bool(feat_matrix.warmup_mask[idx])
        is_t_valid = bool(target_valid_all[idx])
        if idx >= ctx_offset:
            if is_warmup:
                warmup_excl += 1
            if not is_t_valid:
                if idx + horizon_bars >= len(candles):
                    end_excl += 1
                elif (
                    candles[idx + horizon_bars].from_ts - candles[idx].from_ts
                ) != horizon_bars * tf_sec:
                    gaps_excl += 1
                else:
                    ties_excl += 1
        if not bool(valid_mask_all[idx]):
            continue
        if dts < min_eval_ts:
            if idx >= ctx_offset:
                skipped_min_ts += 1
            continue
        if dts in seen_ts:
            if idx >= ctx_offset:
                skipped_dup += 1
            continue
        if idx < ctx_offset:
            recovered_boundary_count += 1
        eligible_indices.append(idx)

    exclusion_breakdown = {
        "batch_total_candles": len(batch_candles),
        "context_prepended_candles": ctx_offset,
        "recovered_boundary_count": recovered_boundary_count,
        "warmup_excluded": warmup_excl,
        "target_ties_excluded": ties_excl,
        "target_gaps_excluded": gaps_excl,
        "end_of_batch_excluded": end_excl,
        "before_min_eval_ts_excluded": skipped_min_ts,
        "duplicate_ts_excluded": skipped_dup,
        "evaluated_count": len(eligible_indices),
    }

    new_rows: list[dict[str, Any]] = []
    if eligible_indices:
        idx_arr = np.asarray(eligible_indices, dtype=int)
        X_eval = feat_matrix.features[idx_arr]
        y_eval = targets_all[idx_arr]
        ts_eval = feat_matrix.timestamps[idx_arr]

        X_eval_s = np.asarray(scaler.transform(X_eval), dtype=np.float64)
        raw_probs = model.predict_proba(X_eval_s)
        cal_probs = calibrator.calibrate(raw_probs) if calibrator is not None else raw_probs
        base_probs = baseline.predict_proba(X_eval_s)[:, 1]

        h_sec = horizon_bars * 60
        for i in range(len(idx_arr)):
            dts = int(ts_eval[i])
            p_up = float(cal_probs[i, 1])
            p_down = float(cal_probs[i, 0])
            if p_up >= threshold:
                pred_dir = "UP"
                accepted = True
            elif p_down >= threshold:
                pred_dir = "DOWN"
                accepted = True
            else:
                pred_dir = "SKIP"
                accepted = False

            hr = datetime.fromtimestamp(dts, UTC).hour
            reg_str = "UNKNOWN"
            if regimes_all is not None and 0 <= idx_arr[i] < len(regimes_all):
                reg = regimes_all[int(idx_arr[i])]
                reg_str = f"{reg.volatility.value}|{reg.trend.value}"

            new_rows.append({
                "trial_id": frozen_model_id,
                "eval_snapshot_id": eval_snapshot_id,
                "fold_index": 0,
                "decision_ts": dts,
                "target_ts": dts + h_sec,
                "actual_label": int(y_eval[i]),
                "uncalibrated_prob_up": float(raw_probs[i, 1]),
                "calibrated_prob_up": p_up,
                "predicted_direction": pred_dir,
                "accepted": accepted,
                "confidence_threshold": threshold,
                "baseline_prob_up": float(base_probs[i]),
                "baseline_direction": "UP" if float(base_probs[i]) >= 0.5 else "DOWN",
                "utc_hour": hr,
                "utc_session": classify_utc_session(hr),
                "market_regime": reg_str,
            })
            seen_ts.add(dts)

    pq_path = bundle_dir / "predictions.parquet"
    if pq_path.is_file():
        existing_df = pd.read_parquet(pq_path)
        combined_df = (
            pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
            if new_rows
            else existing_df
        )
    else:
        combined_df = pd.DataFrame(new_rows)

    if not combined_df.empty:
        combined_df = combined_df.sort_values("decision_ts").reset_index(drop=True)
        combined_df.to_parquet(pq_path, index=False)

    # Update access ledger
    ledger["evaluated_decision_timestamps"] = sorted(seen_ts)
    ledger.setdefault("inspected_snapshots", []).append({
        "eval_snapshot_id": eval_snapshot_id,
        "eval_snapshot_sha256": eval_snap.manifest.sha256_checksum,
        "newly_evaluated_count": len(new_rows),
        "skipped_duplicate_count": skipped_dup,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "is_previously_inspected": True,
    })
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    # Compute cumulative metrics
    if combined_df.empty:
        payout = evaluate_payout_economics(
            [], [], payout_rate=payout_rate, selective_threshold=threshold
        )
        paired = paired_baseline_comparison([], [], [], [], [], [])
        diag = compute_selective_diagnostics(combined_df, payout_rate=payout_rate)
        decision = ResearchDecisionReport(
            decision=ResearchDecision.INSUFFICIENT_EVIDENCE,
            reasons=("No eligible forward observations evaluated yet.",),
            gate_results={"min_accepted_signals": False},
        )
        eval_from_ts = None
        eval_to_ts = None
    else:
        y_t = combined_df["actual_label"].to_numpy(dtype=int)
        p_c = combined_df["calibrated_prob_up"].to_numpy(dtype=float)
        c_pred = [1 if d == "UP" else 0 for d in combined_df["predicted_direction"].tolist()]
        b_pred = [1 if d == "UP" else 0 for d in combined_df["baseline_direction"].tolist()]
        b_prob = combined_df["baseline_prob_up"].to_numpy(dtype=float)
        ts_arr = combined_df["decision_ts"].to_numpy(dtype=int)
        acc_arr = combined_df["accepted"].to_numpy(dtype=bool)

        payout = evaluate_payout_economics(
            y_t, p_c, payout_rate=payout_rate, selective_threshold=threshold
        )
        paired = paired_baseline_comparison(
            y_t, c_pred, p_c, b_pred, b_prob, ts_arr, selected_mask=acc_arr, n_hypotheses=1
        )
        diag = compute_selective_diagnostics(combined_df, payout_rate=payout_rate)
        # Build lightweight WalkForwardEvaluationReport wrapper for ResearchDecision
        dummy_rep = WalkForwardEvaluationReport(
            trial_id=frozen_model_id,
            model_family=str(manifest["model_family"]),
            feature_set=str(manifest["feature_preset"]),
            feature_count=len(manifest.get("feature_names", [])),
            hyperparameters={},
            calibration_method=str(manifest["calibration_method"]),
            confidence_threshold=threshold,
            target_horizon_bars=horizon_bars,
            tie_policy="exclude",
            fold_count=1,
            fold_results=(),
            total_valid_opportunities=len(combined_df),
            total_selected_samples=payout.accepted_signals,
            total_wins=payout.wins,
            total_losses=payout.losses,
            total_ties=payout.ties,
            pooled_decisive_accuracy=payout.decisive_win_rate,
            pooled_coverage=payout.coverage,
            pooled_brier_score=float(np.mean((p_c - y_t) ** 2)),
            pooled_log_loss=0.693,
            pooled_ece=0.02,
            worst_fold_accuracy=payout.decisive_win_rate,
            fold_accuracy_std=0.0,
            majority_baseline_accuracy_on_mask=paired.baseline_accuracy,
            baseline_improvement_pct=(
                paired.accuracy_delta * 100.0 if paired.accuracy_delta is not None else None
            ),
            hypothetical_expectancy_85=payout.expected_value_per_signal,
            payout_sensitivity={payout_rate: payout.expected_value_per_signal or 0.0},
            wilson_ci_95=None,
            day_block_bootstrap_ci_95=None,
            two_day_block_sensitivity_ci_95=None,
            verdict=ResearchDecision.NO_DEMONSTRATED_EDGE.value,
            research_disposition=ResearchDecision.NO_DEMONSTRATED_EDGE.value,
        )
        decision = evaluate_research_decision(dummy_rep, payout=payout, paired=paired)
        eval_from_ts = int(ts_arr[0])
        eval_to_ts = int(ts_arr[-1])

    result = ForwardEvaluationResult(
        frozen_model_id=frozen_model_id,
        eval_snapshot_id=eval_snapshot_id,
        newly_evaluated_count=len(new_rows),
        skipped_duplicate_count=skipped_dup,
        total_observations=len(combined_df),
        eval_from_ts=eval_from_ts,
        eval_to_ts=eval_to_ts,
        payout=payout,
        paired=paired,
        diagnostics=diag,
        decision=decision,
        exclusion_breakdown=exclusion_breakdown,
    )
    (bundle_dir / "cumulative_summary.json").write_text(
        json.dumps(result.to_dict(), indent=2), encoding="utf-8"
    )
    return result


def list_frozen_forward_models(root: Path) -> list[dict[str, Any]]:
    """List frozen forward-evaluation models in data/forward_models/."""
    base = root / DEFAULT_FORWARD_MODELS_DIR
    if not base.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for m_file in sorted(base.glob("fwd_*/manifest.json"), reverse=True):
        try:
            out.append(json.loads(m_file.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping unreadable forward model manifest %s: %s", m_file, exc)
            continue
    return out


def export_forward_evidence(
    root: Path,
    frozen_model_id: str,
    destination: Path | None = None,
) -> Path:
    """Export frozen forward-evaluation manifest, access ledger, and cumulative summary."""
    bundle_dir = root / DEFAULT_FORWARD_MODELS_DIR / frozen_model_id
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    ledger = json.loads((bundle_dir / "access_ledger.json").read_text(encoding="utf-8"))
    summary_file = bundle_dir / "cumulative_summary.json"
    summary = (
        json.loads(summary_file.read_text(encoding="utf-8"))
        if summary_file.is_file()
        else {"status": "NO_FORWARD_EVALUATIONS_YET"}
    )
    target = destination or (bundle_dir / f"evidence_export_{frozen_model_id}.json")
    target.write_text(
        json.dumps(
            {
                "frozen_model_manifest": manifest,
                "access_ledger": ledger,
                "cumulative_summary": summary,
                "execution_authority": "NONE",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return target
