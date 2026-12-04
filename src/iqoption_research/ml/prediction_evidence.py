"""Per-observation out-of-sample prediction evidence & selective diagnostics (Milestone 2).

Persists every eligible out-of-sample evaluation observation (both accepted and
abstained) to tamper-evident Parquet + JSON integrity manifests, and computes
exploratory subgroup diagnostics without retrospective optimization.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from iqoption_research.ml.research_engine import evaluate_payout_economics


def classify_utc_session(utc_hour: int) -> str:
    """Deterministic Forex session label from UTC hour."""
    if 12 <= utc_hour < 16:
        return "LONDON_NY_OVERLAP"
    if 7 <= utc_hour < 12:
        return "LONDON_EUROPEAN"
    if 16 <= utc_hour < 21:
        return "NEW_YORK_US"
    if 0 <= utc_hour < 7:
        return "TOKYO_ASIAN"
    return "OFF_HOURS"


def save_trial_predictions_parquet(
    suite_dir: Path,
    *,
    trial_id: str,
    suite_id: str,
    snapshot_id: str,
    snapshot_sha256: str = "",
    partition_manifest_id: str,
    partition_manifest_sha256: str = "",
    model_family: str,
    feature_set: str,
    horizon_bars: int,
    calibration_method: str,
    confidence_threshold: float,
    rows: list[dict[str, Any]],
    fold_boundaries: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Persist out-of-sample predictions to Parquet with a SHA-256 companion manifest."""
    pred_dir = suite_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = pred_dir / f"{trial_id}.parquet"
    manifest_path = pred_dir / f"{trial_id}.manifest.json"

    df = pd.DataFrame(rows)
    df.to_parquet(parquet_path, index=False)
    parquet_sha = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

    accepted_count = int(df["accepted"].sum()) if not df.empty and "accepted" in df.columns else 0
    total_count = len(df)
    manifest = {
        "schema_version": 2,
        "suite_id": suite_id,
        "trial_id": trial_id,
        "snapshot_id": snapshot_id,
        "snapshot_sha256": snapshot_sha256,
        "partition_manifest_id": partition_manifest_id,
        "partition_manifest_sha256": partition_manifest_sha256,
        "model_family": model_family,
        "feature_set": feature_set,
        "horizon_bars": horizon_bars,
        "calibration_method": calibration_method,
        "confidence_threshold": confidence_threshold,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "row_count": total_count,
        "accepted_count": accepted_count,
        "abstained_count": total_count - accepted_count,
        "parquet_file": parquet_path.name,
        "parquet_sha256": parquet_sha,
        "fold_boundaries": fold_boundaries,
        "execution_authority": "NONE",
        "disclaimer": (
            "OFFLINE OUT-OF-SAMPLE PREDICTION EVIDENCE. ACCEPTED AND ABSTAINED OBSERVATIONS "
            "PRESERVED. ZERO EXECUTION AUTHORITY."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return parquet_path, manifest_path


def load_trial_predictions_parquet(
    parquet_path: Path,
    manifest_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and SHA-256-verify persisted trial predictions."""
    m_path = manifest_path or parquet_path.with_suffix(".manifest.json")
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Prediction parquet not found: {parquet_path}")
    if not m_path.is_file():
        raise FileNotFoundError(f"Prediction manifest not found: {m_path}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    expected_sha = str(manifest.get("parquet_sha256", ""))
    actual_sha = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError(
            f"Prediction parquet SHA-256 mismatch for {parquet_path.name}: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    df = pd.read_parquet(parquet_path)
    return df, manifest


def save_regression_predictions_parquet(
    suite_dir: Path,
    *,
    trial_id: str,
    suite_id: str,
    snapshot_id: str,
    snapshot_sha256: str = "",
    model_family: str,
    model_config: dict[str, Any],
    objective: str,
    horizon_seconds: int,
    rows: list[dict[str, Any]],
    fold_boundaries: list[dict[str, Any]],
    reservation_classification: dict[str, Any],
) -> tuple[Path, Path]:
    """Persist out-of-sample regression predictions to Parquet with a SHA-256 companion manifest."""
    pred_dir = suite_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = pred_dir / f"{trial_id}.parquet"
    manifest_path = pred_dir / f"{trial_id}.manifest.json"

    df = pd.DataFrame(rows)
    df.to_parquet(parquet_path, index=False)
    parquet_sha = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

    manifest = {
        "schema_version": 3,
        "suite_id": suite_id,
        "trial_id": trial_id,
        "dataset_id": snapshot_id,
        "snapshot_sha256": snapshot_sha256,
        "model_family": model_family,
        "model_config": model_config,
        "objective": objective,
        "horizon_seconds": int(horizon_seconds),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "row_count": len(df),
        "parquet_file": parquet_path.name,
        "parquet_sha256": parquet_sha,
        "fold_boundaries": fold_boundaries,
        "reservation_classification": reservation_classification,
        "execution_authority": "NONE",
        "disposition": "NO_DEMONSTRATED_EDGE",
        "disclaimer": (
            "OFFLINE OUT-OF-SAMPLE REGRESSION PREDICTION EVIDENCE. "
            "NON-DIRECTIONAL DISPERSION ONLY. ZERO EXECUTION AUTHORITY."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return parquet_path, manifest_path


@dataclass(frozen=True, slots=True)
class SelectiveDiagnosticsReport:
    """Structured exploratory diagnostics over persisted out-of-sample predictions."""

    total_observations: int
    accepted_count: int
    abstained_count: int
    coverage: float
    roc_auc: float | None
    confidence_quantiles: dict[str, float]
    wins: int
    losses: int
    ties: int
    decisive_accuracy: float | None
    expected_value_at_payout: float | None
    simulated_net_return: float
    max_drawdown: float
    max_consecutive_losses: int
    matched_baseline_accuracy: float | None
    by_fold: list[dict[str, Any]]
    by_session: list[dict[str, Any]]
    by_utc_hour: list[dict[str, Any]]
    by_regime: list[dict[str, Any]]
    top_day_profit_share: float | None
    day_pnl_count: int
    disclaimer: str = (
        "EXPLORATORY SUBGROUP DIAGNOSTICS ONLY. DO NOT RETROSPECTIVELY OPTIMIZE AGAINST SUBGROUPS."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _group_stats(
    sub_df: pd.DataFrame, *, payout_rate: float, group_col: str
) -> list[dict[str, Any]]:
    if sub_df.empty or group_col not in sub_df.columns:
        return []
    out: list[dict[str, Any]] = []
    for key, grp in sub_df.groupby(group_col, sort=True):
        acc_grp = grp[grp["accepted"].astype(bool)]
        n_acc = len(acc_grp)
        wins = int(
            (
                ((acc_grp["predicted_direction"] == "UP") & (acc_grp["actual_label"] == 1))
                | ((acc_grp["predicted_direction"] == "DOWN") & (acc_grp["actual_label"] == 0))
            ).sum()
        )
        losses = n_acc - wins
        accuracy = (wins / float(n_acc)) if n_acc > 0 else None
        ev = ((wins * payout_rate - losses) / float(n_acc)) if n_acc > 0 else None
        out.append({
            "group": str(key),
            "total": len(grp),
            "accepted": n_acc,
            "wins": wins,
            "losses": losses,
            "accuracy": accuracy,
            "ev": ev,
        })
    return out


def compute_selective_diagnostics(
    df: pd.DataFrame,
    *,
    payout_rate: float = 0.85,
) -> SelectiveDiagnosticsReport:
    """Compute exploratory diagnostics from persisted per-observation predictions."""
    if df.empty:
        return SelectiveDiagnosticsReport(
            total_observations=0,
            accepted_count=0,
            abstained_count=0,
            coverage=0.0,
            roc_auc=None,
            confidence_quantiles={},
            wins=0,
            losses=0,
            ties=0,
            decisive_accuracy=None,
            expected_value_at_payout=None,
            simulated_net_return=0.0,
            max_drawdown=0.0,
            max_consecutive_losses=0,
            matched_baseline_accuracy=None,
            by_fold=[],
            by_session=[],
            by_utc_hour=[],
            by_regime=[],
            top_day_profit_share=None,
            day_pnl_count=0,
        )

    ordered = df.sort_values("decision_ts").reset_index(drop=True)
    y_true = ordered["actual_label"].to_numpy(dtype=int)
    p_cal = ordered["calibrated_prob_up"].to_numpy(dtype=float)
    accepted_mask = ordered["accepted"].to_numpy(dtype=bool)
    threshold = float(ordered["confidence_threshold"].iloc[0])
    fold_ids = ordered["fold_index"].to_numpy(dtype=int)

    payout = evaluate_payout_economics(
        y_true,
        p_cal,
        payout_rate=payout_rate,
        selective_threshold=threshold,
        fold_ids=fold_ids,
    )

    auc: float | None = None
    if len(np.unique(y_true)) >= 2:
        try:
            auc = float(roc_auc_score(y_true, p_cal))
        except ValueError:
            auc = None

    conf = np.maximum(p_cal, 1.0 - p_cal)
    quantiles = {
        "p50": float(np.quantile(conf, 0.50)),
        "p75": float(np.quantile(conf, 0.75)),
        "p90": float(np.quantile(conf, 0.90)),
        "p95": float(np.quantile(conf, 0.95)),
        "max": float(np.max(conf)),
    }

    acc_df = ordered[accepted_mask]
    matched_base_acc: float | None = None
    top_day_share: float | None = None
    day_pnl_count = 0
    if not acc_df.empty:
        base_correct = (
            ((acc_df["baseline_direction"] == "UP") & (acc_df["actual_label"] == 1))
            | ((acc_df["baseline_direction"] == "DOWN") & (acc_df["actual_label"] == 0))
        ).to_numpy(dtype=bool)
        matched_base_acc = float(np.mean(base_correct))

        # Chronological day-level PnL concentration
        day_pnl: dict[str, float] = {}
        for _, row in acc_df.iterrows():
            day = datetime.fromtimestamp(int(row["decision_ts"]), UTC).strftime("%Y-%m-%d")
            win = (row["predicted_direction"] == "UP" and int(row["actual_label"]) == 1) or (
                row["predicted_direction"] == "DOWN" and int(row["actual_label"]) == 0
            )
            day_pnl[day] = day_pnl.get(day, 0.0) + (payout_rate if win else -1.0)
        day_pnl_count = len(day_pnl)
        pos_total = sum(v for v in day_pnl.values() if v > 0.0)
        if pos_total > 0.0:
            top_day_share = max(day_pnl.values()) / pos_total

    return SelectiveDiagnosticsReport(
        total_observations=len(ordered),
        accepted_count=int(np.sum(accepted_mask)),
        abstained_count=int(len(ordered) - np.sum(accepted_mask)),
        coverage=payout.coverage,
        roc_auc=auc,
        confidence_quantiles=quantiles,
        wins=payout.wins,
        losses=payout.losses,
        ties=payout.ties,
        decisive_accuracy=payout.decisive_win_rate,
        expected_value_at_payout=payout.expected_value_per_signal,
        simulated_net_return=payout.simulated_net_return,
        max_drawdown=payout.max_drawdown,
        max_consecutive_losses=payout.max_consecutive_losses,
        matched_baseline_accuracy=matched_base_acc,
        by_fold=_group_stats(ordered, payout_rate=payout_rate, group_col="fold_index"),
        by_session=_group_stats(ordered, payout_rate=payout_rate, group_col="utc_session"),
        by_utc_hour=_group_stats(ordered, payout_rate=payout_rate, group_col="utc_hour"),
        by_regime=_group_stats(ordered, payout_rate=payout_rate, group_col="market_regime"),
        top_day_profit_share=top_day_share,
        day_pnl_count=day_pnl_count,
    )
