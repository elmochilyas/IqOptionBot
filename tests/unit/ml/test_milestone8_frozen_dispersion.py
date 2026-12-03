"""Milestone 8: Frozen Dispersion Forward Evaluation unit tests."""

from __future__ import annotations

import contextlib
import json
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace

import pytest

from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel
from iqoption_research.desktop.overview_panel import OverviewPanel
from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.ml.forward_evaluation import (
    export_forward_evidence,
    list_frozen_forward_models,
)
from iqoption_research.ml.frozen_dispersion_evaluation import (
    DispersionReferenceSpec,
    amend_dispersion_prospective_cutoff,
    evaluate_dispersion_forward_incremental,
    freeze_dispersion_reference,
    resolve_effective_prospective_cutoff,
)
from iqoption_research.ml.prediction_evidence import load_trial_predictions_parquet
from iqoption_research.research.daily_research import read_research_campaign
from iqoption_research.research.dataset_manager import ResearchDatasetManager
from iqoption_research.research.high_res_dataset import prepare_s5_research_dataset
from tests.unit.ml.test_milestone6_predictive_research import (
    _register_snapshot,
    _synthetic_s5_and_m1,
)


def _build_dev_and_fresh_datasets(tmp_path: Path) -> tuple[str, str]:
    # Dev window: 2026-12-01T00:00:00Z .. +300m (strictly inside R2, before R3)
    dev_base = int(datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp())
    s5_dev, m1_dev = _synthetic_s5_and_m1(dev_base, 300)
    # Fresh window: 2026-12-10T00:00:00Z .. +240m (strictly inside R2, well after freeze cutoff)
    fresh_base = int(datetime(2026, 12, 10, 0, 0, tzinfo=UTC).timestamp())
    s5_fr, m1_fr = _synthetic_s5_and_m1(fresh_base, 240)

    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)

    dev_m1 = _register_snapshot(tmp_path, cat, mgr, m1_dev)
    dev_s5 = _register_snapshot(tmp_path, cat, mgr, s5_dev)
    dev_bundle = prepare_s5_research_dataset(
        tmp_path, target_symbol="EURUSD", m1_snapshot_id=dev_m1, s5_snapshot_ids=[dev_s5]
    )

    fr_m1 = _register_snapshot(tmp_path, cat, mgr, m1_fr)
    fr_s5 = _register_snapshot(tmp_path, cat, mgr, s5_fr)
    fr_bundle = prepare_s5_research_dataset(
        tmp_path, target_symbol="EURUSD", m1_snapshot_id=fr_m1, s5_snapshot_ids=[fr_s5]
    )
    return dev_bundle.manifest.dataset_id, fr_bundle.manifest.dataset_id


def test_frozen_dispersion_freeze_tamper_dedup_and_benchmarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev_id, fresh_id = _build_dev_and_fresh_datasets(tmp_path)

    # 1. Freeze VOLATILITY 300s & MAGNITUDE_ABS 300s
    vol_man = freeze_dispersion_reference(
        tmp_path, DispersionReferenceSpec(dataset_id=dev_id, objective="VOLATILITY")
    )
    abs_man = freeze_dispersion_reference(
        tmp_path, DispersionReferenceSpec(dataset_id=dev_id, objective="MAGNITUDE_ABS")
    )
    assert vol_man["execution_authority"] == "NONE"
    assert vol_man["declared_benchmarks"] == [
        "har_vol_300s",
        "trailing_vol_300s",
        "historical_mean",
    ]
    assert abs_man["declared_benchmarks"] == ["vol_implied_abs_ret_300s", "historical_mean"]
    assert len(list_frozen_forward_models(tmp_path)) == 2

    # 2. Pre-cutoff dev dataset yields 0 post-cutoff evaluations
    pre_res = evaluate_dispersion_forward_incremental(tmp_path, vol_man["frozen_model_id"], dev_id)
    assert pre_res["newly_evaluated_count"] == 0
    assert pre_res["excluded_before_cutoff_count"] == vol_man["train_samples"]

    # 3. Fresh post-cutoff dataset evaluates all eligible rows & persists SHA-256 Parquet
    fr_res = evaluate_dispersion_forward_incremental(tmp_path, vol_man["frozen_model_id"], fresh_id)
    assert fr_res["newly_evaluated_count"] > 100
    assert fr_res["total_observations"] == fr_res["newly_evaluated_count"]
    assert fr_res["non_overlapping_observations"] > 0
    assert set(fr_res["benchmark_comparisons"].keys()) == {
        "har_vol_300s",
        "trailing_vol_300s",
        "historical_mean",
    }
    assert fr_res["execution_authority"] == "NONE"

    # 4. Duplicate evaluation skips 100% of previously evaluated timestamps
    dup_res = evaluate_dispersion_forward_incremental(
        tmp_path, vol_man["frozen_model_id"], fresh_id
    )
    assert dup_res["newly_evaluated_count"] == 0
    assert dup_res["skipped_duplicate_count"] == fr_res["total_observations"]
    assert dup_res["total_observations"] == fr_res["total_observations"]

    # 5. Verify persisted Parquet checksum + export
    pred_dir = Path(vol_man["bundle_dir"]) / "predictions"
    df_p, man_p = load_trial_predictions_parquet(
        pred_dir / "cumulative_predictions.parquet",
        pred_dir / "cumulative_predictions.manifest.json",
    )
    assert len(df_p) == fr_res["total_observations"]
    assert man_p["execution_authority"] == "NONE"
    exported = export_forward_evidence(tmp_path, vol_man["frozen_model_id"])
    assert json.loads(exported.read_text(encoding="utf-8"))["execution_authority"] == "NONE"

    # 6. MAGNITUDE_ABS fresh evaluation
    abs_res = evaluate_dispersion_forward_incremental(
        tmp_path, abs_man["frozen_model_id"], fresh_id
    )
    assert abs_res["newly_evaluated_count"] > 100
    assert set(abs_res["benchmark_comparisons"].keys()) == {
        "vol_implied_abs_ret_300s",
        "historical_mean",
    }
    monkeypatch.setattr(
        "iqoption_research.research.daily_research.FROZEN_REFERENCES",
        (
            (vol_man["frozen_model_id"], "VOLATILITY"),
            (abs_man["frozen_model_id"], "MAGNITUDE_ABS"),
        ),
    )
    campaign = read_research_campaign(tmp_path)
    vol_dashboard = next(
        ref
        for ref in campaign["references"]
        if ref["frozen_model_id"] == vol_man["frozen_model_id"]
    )
    assert vol_dashboard["available"] is True
    assert vol_dashboard["summary"]["total_observations"] == fr_res["total_observations"]
    assert len(vol_dashboard["daily_series"]) == vol_dashboard["summary"]["distinct_eval_days"]
    dashboard_text = OverviewPanel._format_research_campaign(campaign, {})
    assert "vs har_vol_300s" in dashboard_text
    assert "non-overlap R²=" in dashboard_text

    # 7. Cutoff amendment + tamper detection on cutoff_amendment.json and artifact.joblib
    new_cutoff = int(datetime(2026, 12, 11, 0, 0, tzinfo=UTC).timestamp())
    amend = amend_dispersion_prospective_cutoff(tmp_path, vol_man["frozen_model_id"], new_cutoff)
    eff_ts, loaded_amend = resolve_effective_prospective_cutoff(
        Path(vol_man["bundle_dir"]), vol_man
    )
    assert eff_ts == new_cutoff
    assert (
        loaded_amend is not None and loaded_amend["amendment_sha256"] == amend["amendment_sha256"]
    )

    # Fresh 2026-12-03 data is now rejected by amended 2026-12-04 cutoff
    post_amend = evaluate_dispersion_forward_incremental(
        tmp_path, vol_man["frozen_model_id"], fresh_id
    )
    assert post_amend["newly_evaluated_count"] == 0
    assert post_amend["excluded_before_cutoff_count"] > 0

    amend_path = Path(vol_man["bundle_dir"]) / "cutoff_amendment.json"
    amend_path.write_text(
        amend_path.read_text(encoding="utf-8").replace("2026", "2027"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_effective_prospective_cutoff(Path(vol_man["bundle_dir"]), vol_man)
    amend_path.unlink()

    art_path = Path(vol_man["bundle_dir"]) / "artifact.joblib"
    art_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_dispersion_forward_incremental(tmp_path, vol_man["frozen_model_id"], fresh_id)


def test_desktop_forward_dispersion_controls_wired(tmp_path: Path) -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    nb = ttk.Notebook(root)
    executor = ThreadPoolExecutor(max_workers=2)
    try:
        dash = SimpleNamespace(root=tmp_path, executor=executor, window=root)
        lab = ModelLaboratoryPanel(dash, nb)
        assert hasattr(lab, "fwd_disp_obj_combo")
        assert hasattr(lab, "fwd_disp_dev_combo")
        assert hasattr(lab, "fwd_disp_eval_combo")
        assert hasattr(lab, "btn_freeze_disp")

        # Create two S5 datasets after panel initialization
        dev_id, fresh_id = _build_dev_and_fresh_datasets(tmp_path)

        # Refresh Datasets (refresh()) discovers both
        lab.refresh()
        assert dev_id in list(lab.fwd_disp_eval_combo["values"])
        assert fresh_id in list(lab.fwd_disp_eval_combo["values"])

        # Valid existing selection is preserved on generic refresh / tab switch
        lab.fwd_disp_eval_combo.set(dev_id)
        lab.sub_notebook.select(lab.forward_eval_frame)
        lab._on_sub_tab_changed()
        assert lab.fwd_disp_eval_combo.get() == dev_id

        # Explicit select_id (e.g. after Prepare S5 Dataset) selects the new dataset
        lab._refresh_s5_dataset_selectors(select_id=fresh_id)
        assert lab.fwd_disp_eval_combo.get() == fresh_id

        callbacks: list[str] = []
        overview = OverviewPanel(
            root,
            on_preview_daily=lambda: callbacks.append("preview"),
            on_run_daily=lambda: callbacks.append("run"),
            on_cancel_daily=lambda: callbacks.append("cancel"),
            on_view_evidence=lambda: callbacks.append("view"),
            on_export_evidence=lambda: callbacks.append("export"),
        )
        overview.pack(fill="both", expand=True)
        for button in overview.btn_run_daily.master.winfo_children():
            button.state(["!disabled"])
            button.invoke()
        assert callbacks == ["preview", "run", "cancel", "view", "export"]
        assert lab.fwd_disp_dev_combo.get() == fresh_id
    finally:
        executor.shutdown(wait=False)
        with contextlib.suppress(tk.TclError):
            nb.destroy()
