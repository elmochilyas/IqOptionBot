"""Offline verification suite for Milestone 3: Frozen Forward Evaluation & Methodology Fixes."""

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
from iqoption_research.ml.forward_evaluation import (
    DEFAULT_FORWARD_MODELS_DIR,
    ReferenceModelSpec,
    evaluate_frozen_model_incremental,
    export_forward_evidence,
    freeze_reference_model,
)
from iqoption_research.ml.research_engine import build_experiment_plan_for_hypothesis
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


def _register_synth_snapshot(
    root: Path,
    snapshot_id: str,
    start_ts: int,
    count: int,
    *,
    purpose: str = "DEVELOPMENT",
) -> Any:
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
    return ResearchDatasetManager(root).prepare_dataset(
        [src], snapshot_id=snapshot_id, purpose=purpose
    )


@pytest.fixture(scope="module")
def tk_root() -> Iterator[tk.Tk]:
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        with contextlib.suppress(tk.TclError):
            root.destroy()


def test_frozen_forward_evaluation_incremental_dedup_tamper_and_r3_block(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    ensure_reservation_file(tmp_path)

    # 1. R1 snapshot (Nov 1, 900 candles)
    t_r1 = int(datetime(2026, 11, 1, 0, 0, tzinfo=UTC).timestamp())
    snap_r1 = _register_synth_snapshot(tmp_path, "rds_r1_ref", t_r1, 900)

    # 2. Freeze ONE reference model strictly on R1
    spec = ReferenceModelSpec(
        r1_snapshot_id=snap_r1.manifest.snapshot_id,
        model_family="logistic_regression",
        feature_preset="price_action_volatility",
        horizon_bars=1,
        calibration_method="sigmoid",
        confidence_threshold=0.55,
        seed=42,
    )
    frozen = freeze_reference_model(tmp_path, spec)
    assert frozen.distinct_from_walk_forward_fold_models is True
    assert frozen.execution_authority == "NONE"
    assert frozen.train_to_ts < frozen.cal_from_ts

    manifest_before = (frozen.bundle_dir / "manifest.json").read_text(encoding="utf-8")

    # 3. R2 Batch 1 (Dec 1, 180 candles)
    t_r2_1 = int(datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp())
    snap_r2_1 = _register_synth_snapshot(tmp_path, "rds_r2_batch1", t_r2_1, 180)
    res1 = evaluate_frozen_model_incremental(
        tmp_path, frozen.frozen_model_id, snap_r2_1.manifest.snapshot_id
    )
    assert res1.newly_evaluated_count > 0
    assert res1.skipped_duplicate_count == 0
    assert res1.total_observations == res1.newly_evaluated_count
    assert res1.execution_authority == "NONE"

    # Frozen manifest & components must remain unchanged (no retraining)
    assert (frozen.bundle_dir / "manifest.json").read_text(encoding="utf-8") == manifest_before

    # 4. R2 Batch 2 overlapping Batch 1 by 60 bars + 120 new bars -> duplicates skipped
    t_r2_2 = t_r2_1 + 120 * 60
    snap_r2_2 = _register_synth_snapshot(tmp_path, "rds_r2_batch2", t_r2_2, 180)
    res2 = evaluate_frozen_model_incremental(
        tmp_path, frozen.frozen_model_id, snap_r2_2.manifest.snapshot_id
    )
    assert res2.skipped_duplicate_count > 0
    assert res2.newly_evaluated_count > 0
    assert res2.total_observations == res1.total_observations + res2.newly_evaluated_count

    # Access ledger records inspected snapshots
    ledger = json.loads((frozen.bundle_dir / "access_ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["inspected_snapshots"]) == 2
    assert all(item["is_previously_inspected"] is True for item in ledger["inspected_snapshots"])

    # 5. Export evidence
    exported = export_forward_evidence(tmp_path, frozen.frozen_model_id)
    assert exported.is_file()

    # 6. R3 confirmatory snapshot -> blocked
    t_r3 = int(datetime(2026, 12, 16, 0, 0, tzinfo=UTC).timestamp())
    snap_r3 = _register_synth_snapshot(tmp_path, "rds_r3_conf", t_r3, 700, purpose="CONFIRMATORY")
    with pytest.raises(ReservationError):
        evaluate_frozen_model_incremental(
            tmp_path, frozen.frozen_model_id, snap_r3.manifest.snapshot_id
        )
    with pytest.raises(ReservationError):
        freeze_reference_model(
            tmp_path,
            ReferenceModelSpec(r1_snapshot_id=snap_r3.manifest.snapshot_id),
        )

    # 7. UI Forward Evaluation tab integration
    class _FakeExecutor:
        def submit(self, _fn: Any, *_args: Any, **_kwargs: Any) -> Future[Any]:
            return Future()

    nb = ttk.Notebook(tk_root)
    dash = SimpleNamespace(
        root=tmp_path, window=tk_root, executor=_FakeExecutor(), degraded_panels=set()
    )
    panel = ModelLaboratoryPanel(dash, nb)  # type: ignore[arg-type]
    tab_titles = [panel.sub_notebook.tab(i, "text") for i in range(panel.sub_notebook.index("end"))]
    assert "Forward Evaluation" in tab_titles
    panel._refresh_forward_models(select_id=frozen.frozen_model_id)
    fwd_txt = panel.fwd_detail_text.get("1.0", tk.END)
    assert frozen.frozen_model_id in fwd_txt
    assert "Cumulative Forward Evaluation (R2)" in fwd_txt

    # 8. Tamper detection on model.joblib
    model_file = tmp_path / DEFAULT_FORWARD_MODELS_DIR / frozen.frozen_model_id / "model.joblib"
    model_file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_frozen_model_incremental(
            tmp_path, frozen.frozen_model_id, snap_r2_1.manifest.snapshot_id
        )


def test_methodology_fixes_fingerprints_min_train_and_statistical_comparisons(
    tmp_path: Path,
) -> None:
    ensure_reservation_file(tmp_path)
    t0 = int(datetime(2026, 11, 1, 0, 0, tzinfo=UTC).timestamp())
    # >= 2000 candles in dev partition -> min_train_bars >= 600 (30% policy)
    snap = _register_synth_snapshot(tmp_path, "rds_meth_fix", t0, 2800)
    plan = build_experiment_plan_for_hypothesis(
        "HYP_A_MOMENTUM_REVERSAL", horizon_bars=1, max_trials=2, seed=42
    )
    runner = ExperimentRunner(tmp_path)
    summary = runner.run_suite(snapshot_id=snap.manifest.snapshot_id, plan=plan)
    assert summary.completed_trials == 2

    suite_dir = tmp_path / DEFAULT_EXPERIMENTS_DIR / summary.suite_id
    # 1. Prediction manifest contains snapshot_sha256 & partition_manifest_sha256 + min_train_bars_policy
    tid = summary.reports[1].trial_id
    manifest = json.loads(
        (suite_dir / "predictions" / f"{tid}.manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["snapshot_sha256"] == snap.manifest.sha256_checksum
    assert manifest["partition_manifest_sha256"]
    assert manifest["fold_boundaries"][0]["min_train_bars_policy"] >= 600

    # 2. statistical_comparisons.json persisted with family-wide Holm adjustment
    stats_doc = json.loads((suite_dir / "statistical_comparisons.json").read_text(encoding="utf-8"))
    assert stats_doc["n_hypotheses_family"] == 1
    assert tid in stats_doc["comparisons"]
    assert "paired" in stats_doc["comparisons"][tid]
    assert "decision" in stats_doc["comparisons"][tid]
