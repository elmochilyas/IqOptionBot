"""Milestone 5C: Causal Intraminute Intelligence unit tests (offline deterministic fixtures)."""

from __future__ import annotations

import contextlib
import math
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import pytest

from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel
from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.ml.high_res_comparison import (
    HIGH_RES_MODEL_FAMILIES,
    run_controlled_high_res_comparison,
)
from iqoption_research.ml.intraminute_features import (
    S5_FEATURE_NAMES,
    compute_high_res_features,
    compute_live_quote_audit_features,
)
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import ResearchDatasetManager
from iqoption_research.research.high_res_dataset import (
    assess_s5_sufficiency,
    load_s5_research_dataset,
    prepare_s5_research_dataset,
)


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
            step = 0.00004 * math.sin(0.3 * (m * 12 + k)) + (0.00001 if (m % 3 == 0) else -0.00001)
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
    *,
    tag: str,
) -> str:
    cat_dir = tmp_path / "data" / "datasets"
    res = write_candles_parquet(candles, cat_dir, catalog=cat, source="iqoption_broker_collection")
    discovered = {s.source_id: s for s in mgr.discover_sources() if s.is_eligible}
    snap = mgr.prepare_dataset([discovered[res.dataset_id]])
    return snap.manifest.snapshot_id


def test_s5_dataset_merge_sufficiency_and_r3_protection(tmp_path: Path) -> None:
    # 2026-11-30T16:00:00Z (includes R1 and Nov 30 uncovered >= 16:48Z)
    base_ts = 1796054400
    s5_all, m1_all = _synthetic_s5_and_m1(base_ts, 60)
    s5_part1 = s5_all[:360]  # 30m
    s5_part2 = s5_all[240:]  # 10m overlap + remaining 30m

    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    m1_id = _register_snapshot(tmp_path, cat, mgr, m1_all, tag="m1")
    s5_id1 = _register_snapshot(tmp_path, cat, mgr, s5_part1, tag="s5_1")
    s5_id2 = _register_snapshot(tmp_path, cat, mgr, s5_part2, tag="s5_2")

    bundle = prepare_s5_research_dataset(
        tmp_path,
        target_symbol="EURUSD",
        m1_snapshot_id=m1_id,
        s5_snapshot_ids=[s5_id1, s5_id2],
    )
    assert bundle.manifest.s5_unique_count == 720
    assert bundle.manifest.s5_duplicate_count == 120  # overlap deduplicated
    assert bundle.manifest.s5_conflict_count == 0
    assert bundle.manifest.complete_m1_s5_groups == 60
    assert bundle.manifest.reservation_breakdown["R1"] > 0
    assert bundle.manifest.reservation_breakdown["NOV30_UNCOVERED"] > 0
    assert bundle.manifest.reservation_breakdown["R3"] == 0
    assert bundle.manifest.sufficiency["eligible_m1_decisions"] < 60
    assert bundle.manifest.sufficiency["statistical_evaluation_ready"] is False
    assert bundle.manifest.sufficiency["warnings"]

    loaded = load_s5_research_dataset(tmp_path, bundle.manifest.dataset_id)
    assert len(loaded.s5_candles) == 720

    # R3 protection rejects R3 timestamps (2026-12-16T00:00:00Z)
    r3_s5, r3_m1 = _synthetic_s5_and_m1(1797379200, 10)
    with pytest.raises(Exception, match=r"R3|reserved|DEVELOPMENT"):
        r3_m1_id = _register_snapshot(tmp_path, cat, mgr, r3_m1, tag="r3_m1")
        r3_s5_id = _register_snapshot(tmp_path, cat, mgr, r3_s5, tag="r3_s5")
        prepare_s5_research_dataset(
            tmp_path,
            target_symbol="EURUSD",
            m1_snapshot_id=r3_m1_id,
            s5_snapshot_ids=[r3_s5_id],
            purpose="DEVELOPMENT",
        )

    # Sufficiency tiers
    suff = assess_s5_sufficiency(
        eligible_m1_decisions=2880, distinct_trading_days=2, s5_candle_count=34560
    )
    assert suff.exploratory_evaluation_ready is True
    assert suff.statistical_evaluation_ready is False


def test_causal_s5_features_prefix_invariance_and_missing_component_rejection(
    tmp_path: Path,
) -> None:
    base_ts = 1796004000  # 2026-11-30T02:00:00Z (strictly inside R1)
    s5_eur, m1_eur = _synthetic_s5_and_m1(base_ts, 80, symbol="EURUSD", active_id=1)
    s5_op, _ = _synthetic_s5_and_m1(base_ts, 80, symbol="EURUSD_OP", active_id=1861)

    # Drop one S5 bar at minute 65 by splitting into two contiguous snapshots around the gap
    drop_ts = base_ts + 65 * 60 + 15
    s5_before = [c for c in s5_eur if c.from_ts < drop_ts]
    s5_after = [c for c in s5_eur if c.from_ts > drop_ts]

    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    m1_id = _register_snapshot(tmp_path, cat, mgr, m1_eur, tag="m1")
    s5_id_1 = _register_snapshot(tmp_path, cat, mgr, s5_before, tag="s5_1")
    s5_id_2 = _register_snapshot(tmp_path, cat, mgr, s5_after, tag="s5_2")
    op_id = _register_snapshot(tmp_path, cat, mgr, s5_op, tag="op_s5")

    bundle_full = prepare_s5_research_dataset(
        tmp_path,
        target_symbol="EURUSD",
        m1_snapshot_id=m1_id,
        s5_snapshot_ids=[s5_id_1, s5_id_2],
        aux_op_s5_snapshot_ids=[op_id],
    )
    fm_full = compute_high_res_features(bundle_full)
    assert len(S5_FEATURE_NAMES) == 20
    assert fm_full.arm_b_features.shape[1] == len(fm_full.arm_a_names) + 20
    assert fm_full.arm_c_features is not None
    assert fm_full.warmup_mask[65]  # missing S5 component rejected, never interpolated
    assert not fm_full.warmup_mask[60]  # complete window eligible

    # Prefix invariance: truncate future candles after minute 62 -> row 60 must be identical
    s5_pref = [c for c in s5_before if c.to_ts <= m1_eur[62].to_ts]
    op_pref = [c for c in s5_op if c.to_ts <= m1_eur[62].to_ts]
    m1_pref = m1_eur[:63]
    m1_p_id = _register_snapshot(tmp_path, cat, mgr, m1_pref, tag="m1_p")
    s5_p_id = _register_snapshot(tmp_path, cat, mgr, s5_pref, tag="s5_p")
    op_p_id = _register_snapshot(tmp_path, cat, mgr, op_pref, tag="op_p")

    bundle_pref = prepare_s5_research_dataset(
        tmp_path,
        target_symbol="EURUSD",
        m1_snapshot_id=m1_p_id,
        s5_snapshot_ids=[s5_p_id],
        aux_op_s5_snapshot_ids=[op_p_id],
    )
    fm_pref = compute_high_res_features(bundle_pref)
    assert np.allclose(fm_full.arm_b_features[60], fm_pref.arm_b_features[60], atol=1e-12)
    assert fm_pref.arm_c_features is not None
    assert np.allclose(fm_full.arm_c_features[60], fm_pref.arm_c_features[60], atol=1e-12)
    assert fm_full.feature_available_at_ts[60] == m1_eur[60].to_ts


def test_controlled_arm_abc_comparison_artifacts_and_cancellation(tmp_path: Path) -> None:
    base_ts = 1796004000  # 2026-11-30T02:00:00Z (strictly inside R1)
    s5_eur, m1_eur = _synthetic_s5_and_m1(base_ts, 420, symbol="EURUSD", active_id=1)
    s5_op, _ = _synthetic_s5_and_m1(base_ts, 420, symbol="EURUSD_OP", active_id=1861)

    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    m1_id = _register_snapshot(tmp_path, cat, mgr, m1_eur, tag="m1")
    s5_id = _register_snapshot(tmp_path, cat, mgr, s5_eur, tag="s5")
    op_id = _register_snapshot(tmp_path, cat, mgr, s5_op, tag="op")

    bundle = prepare_s5_research_dataset(
        tmp_path,
        target_symbol="EURUSD",
        m1_snapshot_id=m1_id,
        s5_snapshot_ids=[s5_id],
        aux_op_s5_snapshot_ids=[op_id],
    )

    with pytest.raises(RuntimeError, match="Cancelled"):
        run_controlled_high_res_comparison(tmp_path, bundle, cancel_check=lambda: True)

    report = run_controlled_high_res_comparison(tmp_path, bundle, n_folds=3)
    assert report.arm_c_included is True
    assert report.verdict == "NO_DEMONSTRATED_EDGE"  # insufficient-data gate enforced
    assert [r.model_family for r in report.rows] == list(HIGH_RES_MODEL_FAMILIES)
    for r in report.rows:
        assert r.arm_a.total_observations == report.evaluation_observations_per_arm
        assert r.arm_b.total_observations == report.evaluation_observations_per_arm
        assert r.arm_c is not None
        assert r.arm_c.total_observations == report.evaluation_observations_per_arm

    # Verify Parquet prediction artifacts exist with identical timestamps
    comp_dir = Path(report.report_path).parent
    pq_a_path = next(comp_dir.rglob(f"*{report.comparison_id}_logistic_regression_arm_a*.parquet"))
    pq_c_path = next(comp_dir.rglob(f"*{report.comparison_id}_logistic_regression_arm_c*.parquet"))
    pq_a = pq.read_table(pq_a_path)
    pq_c = pq.read_table(pq_c_path)
    assert pq_a["decision_ts"].to_pylist() == pq_c["decision_ts"].to_pylist()


def test_exploratory_live_quote_audit_handles_zero_spread_absent_and_outage() -> None:
    base_ns = 1_000_000_000_000
    rows = [
        {
            "broker_from_ts": 1796201100,
            "local_arrival_mono_ns": base_ns,
            "has_original_bid": True,
            "has_original_ask": True,
            "bid": 1.0860,
            "ask": 1.0860,  # authentic zero-spread
        },
        {
            "broker_from_ts": 1796201100,
            "local_arrival_mono_ns": base_ns + 2_000_000_000,
            "has_original_bid": False,
            "has_original_ask": False,
            "bid": None,
            "ask": None,  # absent quote
        },
        {
            "broker_from_ts": 1796201100,
            "local_arrival_mono_ns": base_ns + 35_000_000_000,  # 33s outage gap
            "has_original_bid": True,
            "has_original_ask": True,
            "bid": 1.0861,
            "ask": 1.0862,
        },
    ]
    audit = compute_live_quote_audit_features(rows)
    assert audit["minute_buckets"] == 1
    assert audit["outage_buckets"] == 1
    m = audit["per_minute"][0]
    assert m["authentic_zero_spread_count"] == 1
    assert m["absent_quote_count"] == 1
    assert m["contains_recording_outage"] is True


def test_desktop_laboratory_high_res_callbacks(tmp_path: Path) -> None:
    base_ts = 1796004000  # 2026-11-30T02:00:00Z (strictly inside R1)
    s5_eur, m1_eur = _synthetic_s5_and_m1(base_ts, 360, symbol="EURUSD", active_id=1)
    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    _register_snapshot(tmp_path, cat, mgr, m1_eur, tag="m1")
    _register_snapshot(tmp_path, cat, mgr, s5_eur, tag="s5")

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    nb = ttk.Notebook(root)
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        dash = SimpleNamespace(root=tmp_path, executor=executor, window=root)
        panel = ModelLaboratoryPanel(dash, nb)
        assert hasattr(panel, "btn_prepare_s5_dataset")
        assert hasattr(panel, "btn_high_res_abc")
        assert hasattr(panel, "btn_open_s5_folder")
        assert hasattr(panel, "hr_status_label")

        with patch("iqoption_research.desktop.laboratory_panel.messagebox.showinfo") as info_box:
            panel._prepare_s5_research_dataset()
            info_box.assert_called_once()
            report_txt = info_box.call_args[0][1]
            assert "Prepared Dataset ID:" in report_txt
            assert "Storage Location:" in report_txt
            assert "Aligned Eligible M1 Decisions:" in report_txt
            assert "Can Launch Exploratory Comparison: YES" in report_txt
            detail_txt = panel.dataset_detail_text.get("1.0", "end")
            assert "Prepared Dataset ID:" in detail_txt
            assert "READY" in panel.hr_status_label.cget("text")

        with (
            patch(
                "iqoption_research.desktop.laboratory_panel.messagebox.askyesno", return_value=False
            ) as confirm_box,
        ):
            panel._run_high_res_abc()
            confirm_box.assert_called_once()
            assert "Warnings:" in confirm_box.call_args[0][1]
    finally:
        executor.shutdown(wait=False)
        with contextlib.suppress(tk.TclError):
            nb.destroy()


def test_s5_sunday_reopen_gap_aware_policy_and_extended_live_exclusion(tmp_path: Path) -> None:
    from iqoption_research.research.dataset_manager import gap_aware_development_eligible

    # S5 Sunday 17:00 America/New_York reopen (2026-11-29T22:00:00Z -> 12 missing 5s bars)
    s5_sunday_report = {
        "timeframe_seconds": 5,
        "coverage_classification": "INCOMPLETE_MARKET_COVERAGE",
        "provenance_status": ["AUTHENTIC_BROKER_COLLECTION"],
        "unique_verified_candles": 43188,
        "errors": [],
        "coverage_gaps": [
            {
                "unexplained_open_bars": 12,
                "unexplained_source_gaps": [{"from_ts": 1795989600, "to_ts": 1795989660}],
                "confirmed_source_gaps": [],
            }
        ],
    }
    assert gap_aware_development_eligible(s5_sunday_report) is True

    # Arbitrary intraday 12-bar gap (Monday 12:00 UTC) must be rejected
    s5_intraday_report = {
        **s5_sunday_report,
        "coverage_gaps": [
            {
                "unexplained_open_bars": 12,
                "unexplained_source_gaps": [{"from_ts": 1796040000, "to_ts": 1796040060}],
                "confirmed_source_gaps": [],
            }
        ],
    }
    assert gap_aware_development_eligible(s5_intraday_report) is False

    # Existing M1 Sunday reopen (1 bar) remains eligible
    m1_sunday_report = {**s5_sunday_report, "timeframe_seconds": 60}
    m1_sunday_report["coverage_gaps"] = [
        {
            "unexplained_open_bars": 1,
            "unexplained_source_gaps": [{"from_ts": 1795989600, "to_ts": 1795989660}],
            "confirmed_source_gaps": [],
        }
    ]
    assert gap_aware_development_eligible(m1_sunday_report) is True

    # Mixed EXTENDED_LIVE_COLLECTION snapshot is rejected by prepare_s5_research_dataset
    base_ts = 1796004000
    s5, m1 = _synthetic_s5_and_m1(base_ts, 30)
    cat = DatasetCatalog(tmp_path / "data" / "datasets" / "catalog.db")
    mgr = ResearchDatasetManager(tmp_path)
    m1_id = _register_snapshot(tmp_path, cat, mgr, m1, tag="m1")
    s5_id = _register_snapshot(tmp_path, cat, mgr, s5, tag="s5")

    # Mark M1 snapshot manifest as having EXTENDED_LIVE_COLLECTION provenance
    from dataclasses import replace

    orig_list = ResearchDatasetManager.list_snapshots

    def _patched_list(self: ResearchDatasetManager) -> list[object]:
        snaps = orig_list(self)
        out: list[object] = []
        for s in snaps:
            if s.manifest.snapshot_id == m1_id:
                new_m = replace(
                    s.manifest,
                    provenance_breakdown={
                        "EXTENDED_LIVE_COLLECTION": 5,
                        "LEGACY_AUTHENTIC_COLLECTION": 25,
                    },
                )
                s = replace(s, manifest=new_m)
            out.append(s)
        return out

    with (
        patch.object(ResearchDatasetManager, "list_snapshots", _patched_list),
        pytest.raises(PermissionError, match="EXTENDED_LIVE_COLLECTION"),
    ):
        prepare_s5_research_dataset(
            tmp_path, target_symbol="EURUSD", m1_snapshot_id=m1_id, s5_snapshot_ids=[s5_id]
        )
