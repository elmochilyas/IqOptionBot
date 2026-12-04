"""Offline verification for prediction evidence persistence, diagnostics, and Results tab."""

from __future__ import annotations

import contextlib
import hashlib
import json
import tkinter as tk
from collections.abc import Iterator
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel
from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.ml.experiment_runner import DEFAULT_EXPERIMENTS_DIR, ExperimentRunner
from iqoption_research.ml.prediction_evidence import (
    compute_selective_diagnostics,
    load_trial_predictions_parquet,
)
from iqoption_research.ml.research_engine import (
    ResearchDecision,
    build_experiment_plan_for_hypothesis,
    evaluate_trial_from_prediction_evidence,
)
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import DiscoveredSource, ResearchDatasetManager
from iqoption_research.research.reservations import ensure_reservation_file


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


def _register_synth_snapshot(root: Path, snapshot_id: str, start_ts: int, count: int) -> Any:
    base_dir = root / "data" / "datasets"
    cat = DatasetCatalog(base_dir / "catalog.db")
    candles = _make_synthetic_candles(start_ts, count)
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
    return ResearchDatasetManager(root).prepare_dataset([src], snapshot_id=snapshot_id)


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        with contextlib.suppress(tk.TclError):
            root.destroy()


def test_runner_persists_oos_predictions_tamper_check_and_ui_integration(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    ensure_reservation_file(tmp_path)
    t0 = int(datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp())
    snap = _register_synth_snapshot(tmp_path, "rds_pred_ev_test", t0, 1500)

    plan = build_experiment_plan_for_hypothesis(
        "HYP_F_SELECTIVE_REGIME_PREDICTION", horizon_bars=1, max_trials=2, seed=42
    )
    runner = ExperimentRunner(tmp_path)
    summary = runner.run_suite(snapshot_id=snap.manifest.snapshot_id, plan=plan)
    assert summary.completed_trials == 2

    suite_dir = tmp_path / DEFAULT_EXPERIMENTS_DIR / summary.suite_id
    for rep in summary.reports:
        pq_path = suite_dir / "predictions" / f"{rep.trial_id}.parquet"
        df, manifest = load_trial_predictions_parquet(pq_path)
        assert not df.empty
        assert manifest["snapshot_id"] == snap.manifest.snapshot_id
        assert manifest["partition_manifest_id"] == summary.partition_manifest_id
        required_cols = {
            "trial_id",
            "fold_index",
            "decision_ts",
            "target_ts",
            "actual_label",
            "uncalibrated_prob_up",
            "calibrated_prob_up",
            "predicted_direction",
            "accepted",
            "confidence_threshold",
            "baseline_prob_up",
            "baseline_direction",
            "utc_hour",
            "utc_session",
            "market_regime",
        }
        assert required_cols <= set(df.columns)
        # Verify chronological isolation in persisted fold boundaries
        for fb in manifest["fold_boundaries"]:
            assert fb["train_to_ts"] < fb["cal_from_ts"]
            assert fb["cal_to_ts"] < fb["val_from_ts"]
        # Verify target_ts = decision_ts + 60 for H1
        assert (df["target_ts"] - df["decision_ts"] == 60).all()

        diag = compute_selective_diagnostics(df)
        assert diag.total_observations == len(df)
        assert diag.accepted_count + diag.abstained_count == diag.total_observations
        assert len(diag.by_fold) == len(manifest["fold_boundaries"])

        _, _, dec = evaluate_trial_from_prediction_evidence(rep, df, n_hypotheses=1)
        assert dec.execution_authority == "NONE"
        assert dec.decision != ResearchDecision.READY_FOR_INDEPENDENT_CONFIRMATION

    # Tamper detection: corrupting manifest expected sha raises ValueError
    first_tid = summary.reports[0].trial_id
    m_path = suite_dir / "predictions" / f"{first_tid}.manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["parquet_sha256"] = "0" * 64
    m_path.write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trial_predictions_parquet(suite_dir / "predictions" / f"{first_tid}.parquet")

    # Restore valid manifest for UI test
    pq_bytes = (suite_dir / "predictions" / f"{first_tid}.parquet").read_bytes()
    m_data["parquet_sha256"] = hashlib.sha256(pq_bytes).hexdigest()
    m_path.write_text(json.dumps(m_data), encoding="utf-8")

    # Add a historical suite WITHOUT prediction files to verify no fabrication
    hist_dir = tmp_path / DEFAULT_EXPERIMENTS_DIR / "suite_20261101_000000_legacy"
    hist_dir.mkdir(parents=True, exist_ok=True)
    (hist_dir / "summary.json").write_text(
        json.dumps({
            "suite_id": "suite_20261101_000000_legacy",
            "reports": [
                {
                    "trial_id": "legacy_rf",
                    "model_family": "random_forest",
                    "feature_set": "price_action_volatility_trend_temporal",
                    "target_horizon_bars": 1,
                    "calibration_method": "sigmoid",
                    "pooled_decisive_accuracy": 0.5614,
                    "pooled_brier_score": 0.25,
                    "total_selected_samples": 171,
                    "pooled_coverage": 0.004,
                    "hypothetical_expectancy_85": 0.0386,
                }
            ],
        }),
        encoding="utf-8",
    )

    class _FakeExecutor:
        def submit(self, _fn: Any, *_args: Any, **_kwargs: Any) -> Future[Any]:
            return Future()

    nb = ttk.Notebook(tk_root)
    dash = SimpleNamespace(
        root=tmp_path, window=tk_root, executor=_FakeExecutor(), degraded_panels=set()
    )
    panel = ModelLaboratoryPanel(dash, nb)  # type: ignore[arg-type]
    panel._update_candidate_review_from_suite(summary)

    # Latest suite populated in Results & Comparison table
    rows = panel.suite_results_table.rows()
    assert len(rows) == 2
    assert rows[0]["stats_status"] == "Paired Evidence Ready"
    review_txt = panel.candidate_review_text.get("1.0", tk.END)
    assert "paired_holm_significance" in review_txt
    assert "Authority: NONE" in review_txt

    # Historical suite without prediction file reports N/A AUC and never reconstructs
    panel._refresh_suite_list(select_suite_id="suite_20261101_000000_legacy")
    hist_rows = panel.suite_results_table.rows()
    assert hist_rows[0]["auc"] == "N/A"
    assert hist_rows[0]["stats_status"] == "No Prediction File"
    assert hist_rows[0]["decision"] == "INSUFFICIENT_EVIDENCE"
    assert "not reconstructed" in panel.eval_detail_text.get("1.0", tk.END)
