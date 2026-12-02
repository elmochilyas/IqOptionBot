"""Milestone 6: Accelerated Predictive Intelligence Research unit tests."""

from __future__ import annotations

import asyncio
import contextlib
import math
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from iqoption_research.desktop.collection_center_panel import CollectionCenterPanel
from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel
from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.market_data.high_res_diagnostics import (
    RETENTION_DISCOVERY_DATES,
    build_s5_incremental_acquisition_plan,
    run_s5_retention_discovery,
)
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.ml.predictive_research_matrix import (
    MatrixExperimentConfig,
    ResearchObjective,
    ResearchOutcomeTier,
    run_predictive_research_matrix_item,
)
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import ResearchDatasetManager
from iqoption_research.research.high_res_dataset import prepare_s5_research_dataset


def _synthetic_s5_and_m1(
    base_ts: int,
    n_minutes: int,
    *,
    symbol: str = "EURUSD",
    active_id: int = 1,
) -> tuple[list[Candle], list[Candle]]:
    s5: list[Candle] = []
    m1: list[Candle] = []
    price = 1.0850 if active_id == 1 else 1.0855
    for m in range(n_minutes):
        m_ts = base_ts + m * 60
        m_open = price
        m_high = price
        m_low = price
        m_vol = 0.0
        for k in range(12):
            ts = m_ts + k * 5
            step = 0.00004 * math.sin(0.25 * (m * 12 + k)) + (0.00001 if (m % 2 == 0) else -0.00001)
            op = price
            cl = max(1.0001, op + step)
            hi = max(op, cl) + 0.00003
            lo = min(op, cl) - 0.00003
            vol = 5.0 + (k % 4)
            s5.append(
                Candle(
                    active_id=active_id,
                    symbol=symbol,
                    size=CandleSize.SEC_5,
                    from_ts=ts,
                    to_ts=ts + 5,
                    at_ts=(ts + 5) * 1_000_000_000,
                    open=op,
                    high=hi,
                    low=lo,
                    close=cl,
                    volume=vol,
                    bid=cl,
                    ask=cl,
                )
            )
            m_high = max(m_high, hi)
            m_low = min(m_low, lo)
            m_vol += vol
            price = cl
        m1.append(
            Candle(
                active_id=active_id,
                symbol=symbol,
                size=CandleSize.MIN_1,
                from_ts=m_ts,
                to_ts=m_ts + 60,
                at_ts=(m_ts + 60) * 1_000_000_000,
                open=m_open,
                high=m_high,
                low=m_low,
                close=price,
                volume=m_vol,
                bid=price,
                ask=price,
            )
        )
    return s5, m1


def _register_snapshot(
    tmp_path: Path,
    cat: DatasetCatalog,
    mgr: ResearchDatasetManager,
    candles: list[Candle],
) -> str:
    cat_dir = tmp_path / "data" / "datasets"
    res = write_candles_parquet(candles, cat_dir, catalog=cat, source="iqoption_broker_collection")
    discovered = {s.source_id: s for s in mgr.discover_sources() if s.is_eligible}
    return mgr.prepare_dataset([discovered[res.dataset_id]]).manifest.snapshot_id


class _RetentionWs:
    is_authenticated = True

    async def send_and_wait(self, name: str, msg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        body = msg.get("body", {})
        to_ts = int(body["to"])
        count = int(body["count"])
        # Nov 17 & Nov 19 empty, Nov 23 error, Nov 24..27 available
        nov23_ts = int(datetime.fromisoformat("2026-11-23T12:00:00+00:00").timestamp())
        nov24_ts = int(datetime.fromisoformat("2026-11-24T12:00:00+00:00").timestamp())
        if to_ts < nov23_ts:
            return {"name": "candles", "msg": {"candles": []}}
        if to_ts == nov23_ts:
            raise TimeoutError("simulated timeout")
        assert to_ts >= nov24_ts
        candles = [
            {
                "from": to_ts - (count - i) * 5,
                "to": to_ts - (count - i) * 5 + 5,
                "open": 1.085,
                "max": 1.0852,
                "min": 1.0848,
                "close": 1.0851,
                "volume": 10,
            }
            for i in range(count)
        ]
        return {"name": "candles", "msg": {"candles": candles}}


class _RetentionClient:
    def __init__(self) -> None:
        self._ws = _RetentionWs()

    def assert_read_only(self) -> None:
        return None


def test_retention_discovery_and_incremental_plan_excludes_r3_and_reuses_existing(
    tmp_path: Path,
) -> None:
    rep = asyncio.run(run_s5_retention_discovery(_RetentionClient()))
    assert rep["probe_type"] == "5s_retention_discovery"
    assert len(rep["results"]) == len(RETENTION_DISCOVERY_DATES) * 2
    eur_sum = rep["retention_summary_by_symbol"]["EURUSD"]
    assert eur_sum["unavailable_windows"] == ["nov_17", "nov_19"]
    assert len(eur_sum["error_windows"]) == 1
    assert eur_sum["available_windows"] == ["nov_24", "nov_25", "nov_26", "nov_27"]
    assert eur_sum["earliest_available_utc"].startswith("2026-11-24")

    # Existing snapshot covers Nov 30..Dec 1
    base_ts = int(datetime.fromisoformat("2026-11-30T00:00:00+00:00").timestamp())
    s5, m1 = _synthetic_s5_and_m1(base_ts, 60)
    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    _register_snapshot(tmp_path, cat, mgr, s5)
    _register_snapshot(tmp_path, cat, mgr, m1)

    plan = build_s5_incremental_acquisition_plan(
        tmp_path,
        retention_report=rep,
        target_end_utc="2026-12-20T00:00:00+00:00",  # attempts R3 -> must clamp < R3
        now_utc=datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
    )
    assert plan["r3_excluded"] is True
    assert plan["safe_end_utc"] <= "2026-12-15T00:00:00+00:00"
    missing_s5 = plan["plans_by_symbol"]["EURUSD"]["missing_s5_intervals"]
    # Nov 24..Nov 30 00:00 and Nov 30 01:00..Dec 14/15 -> does not re-request Nov 30 00:00..01:00
    assert len(missing_s5) == 2
    assert missing_s5[0]["end_utc"] == "2026-11-30T00:00:00+00:00"
    assert missing_s5[1]["start_utc"] == "2026-11-30T01:00:00+00:00"


def test_matrix_directional_volatility_magnitude_and_event_objectives(tmp_path: Path) -> None:
    base_ts = 1796004000  # 2026-11-30T02:00:00Z (strictly inside R1)
    s5, m1 = _synthetic_s5_and_m1(base_ts, 360)
    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    m1_id = _register_snapshot(tmp_path, cat, mgr, m1)
    s5_id = _register_snapshot(tmp_path, cat, mgr, s5)

    bundle = prepare_s5_research_dataset(
        tmp_path, target_symbol="EURUSD", m1_snapshot_id=m1_id, s5_snapshot_ids=[s5_id]
    )

    # A. 30s directional
    r_dir30 = run_predictive_research_matrix_item(
        tmp_path,
        bundle,
        MatrixExperimentConfig(objective=ResearchObjective.DIRECTIONAL, horizon_seconds=30),
    )
    assert r_dir30["outcome_tier"] in {
        ResearchOutcomeTier.INSUFFICIENT_DATA.value,
        ResearchOutcomeTier.EXPLORATORY_SIGNAL.value,
    }
    assert r_dir30["stopping_rule"]["additional_data_justified"] is True
    assert Path(r_dir30["report_path"]).is_file()

    # B. Volatility 300s
    r_vol = run_predictive_research_matrix_item(
        tmp_path,
        bundle,
        MatrixExperimentConfig(objective=ResearchObjective.VOLATILITY, horizon_seconds=300),
    )
    assert "NOT directional" in r_vol["stopping_rule"]["note"]
    assert any(m["model_family"] == "trailing_vol_300s" for m in r_vol["model_results"])
    assert any(m["model_family"] == "har_vol_300s" for m in r_vol["model_results"])
    # Verify regression parquet + SHA-256 manifest persisted for every model/benchmark
    from iqoption_research.ml.prediction_evidence import load_trial_predictions_parquet

    pred_dir = Path(r_vol["report_path"]).parent / "predictions"
    for m in r_vol["model_results"]:
        pq = pred_dir / f"{r_vol['comparison_id']}_{m['model_family']}.parquet"
        mf = pred_dir / f"{r_vol['comparison_id']}_{m['model_family']}.manifest.json"
        df_p, man_p = load_trial_predictions_parquet(pq, mf)
        assert len(df_p) == r_vol["evaluation_observations"]
        assert man_p["execution_authority"] == "NONE"
        assert {"decision_ts", "target_start_ts", "target_end_ts", "y_true", "y_pred"}.issubset(
            df_p.columns
        )

    # C. Magnitude signed 60s
    r_mag = run_predictive_research_matrix_item(
        tmp_path,
        bundle,
        MatrixExperimentConfig(objective=ResearchObjective.MAGNITUDE_SIGNED, horizon_seconds=60),
    )
    assert any(m["sign_accuracy"] is not None for m in r_mag["model_results"])

    # D. Event-conditioned 60s
    r_evt = run_predictive_research_matrix_item(
        tmp_path,
        bundle,
        MatrixExperimentConfig(
            objective=ResearchObjective.EVENT_CONDITIONED,
            horizon_seconds=60,
            event_condition="STRONG_DIRECTIONAL",
        ),
    )
    assert r_evt["config"]["event_condition"] == "STRONG_DIRECTIONAL"


def test_desktop_milestone6_controls_wired(tmp_path: Path) -> None:
    assert callable(CollectionCenterPanel._probe_s5_retention_and_plan)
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
        assert hasattr(lab, "m6_objective_combo")
        assert hasattr(lab, "m6_horizon_combo")
        assert hasattr(lab, "m6_event_combo")
        assert hasattr(lab, "btn_run_m6_matrix")

        if getattr(lab, "active_future", None) is not None:
            lab.active_future.result(timeout=5)
        with (
            patch("iqoption_research.desktop.laboratory_panel.messagebox.showinfo") as info_box,
            patch("iqoption_research.desktop.laboratory_panel.messagebox.showwarning"),
        ):
            lab._run_m6_matrix_objective()
            info_box.assert_called_once()
            assert "Prepare S5 Dataset" in info_box.call_args[0][1]
    finally:
        executor.shutdown(wait=False)
        with contextlib.suppress(tk.TclError):
            nb.destroy()


def test_milestone7_reservation_non_overlap_and_magnitude_abs_benchmarks(tmp_path: Path) -> None:
    import numpy as np

    from iqoption_research.desktop.laboratory_panel import _format_m6_matrix_summary
    from iqoption_research.ml.predictive_research_matrix import (
        _is_window_reservation_eligible,
        _select_non_overlapping_indices,
    )

    # 1. Timestamp-based non-overlapping selection on irregular event timestamps
    irr_ts = np.array([1000, 1060, 1120, 1300, 1360, 1700], dtype=np.int64)
    sel = _select_non_overlapping_indices(irr_ts, 300)
    assert list(sel) == [0, 3, 5]

    # 2. Reservation boundary protection across entire [feature_start, target_end] window
    unc_start = int(datetime(2026, 11, 30, 16, 48, tzinfo=UTC).timestamp())
    r3_start = int(datetime(2026, 12, 15, 0, 0, tzinfo=UTC).timestamp())
    assert _is_window_reservation_eligible(unc_start - 600, unc_start - 60) is True
    assert _is_window_reservation_eligible(unc_start - 300, unc_start + 30) is False
    assert _is_window_reservation_eligible(r3_start - 300, r3_start + 30) is False

    # 3. MAGNITUDE_ABS 300s target-compatible benchmarks + matched timestamps + dashboard summary
    base_ts = 1796004000  # 2026-11-30T02:00:00Z (R1)
    s5, m1 = _synthetic_s5_and_m1(base_ts, 360)
    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    m1_id = _register_snapshot(tmp_path, cat, mgr, m1)
    s5_id = _register_snapshot(tmp_path, cat, mgr, s5)
    bundle = prepare_s5_research_dataset(
        tmp_path, target_symbol="EURUSD", m1_snapshot_id=m1_id, s5_snapshot_ids=[s5_id]
    )

    r_abs = run_predictive_research_matrix_item(
        tmp_path,
        bundle,
        MatrixExperimentConfig(objective=ResearchObjective.MAGNITUDE_ABS, horizon_seconds=300),
    )
    names = {m["model_family"] for m in r_abs["model_results"]}
    assert {
        "historical_mean",
        "trailing_abs_ret_300s",
        "rolling_mean_abs_ret_300s",
        "ewma_abs_ret_300s",
        "vol_implied_abs_ret_300s",
        "ridge",
        "random_forest_regressor",
        "hist_gradient_boosting_regressor",
    }.issubset(names)
    assert all(
        m["total_observations"] == r_abs["evaluation_observations"] for m in r_abs["model_results"]
    )
    summary = _format_m6_matrix_summary(r_abs)
    assert "Strongest Causal Benchmark:" in summary
    assert "Evidence Dir:" in summary
