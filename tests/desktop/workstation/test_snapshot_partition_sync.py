from __future__ import annotations

import contextlib
import tkinter as tk
from concurrent.futures import Future
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel
from iqoption_research.ml.freezer import freeze_and_evaluate_candidate
from iqoption_research.ml.partitions import create_partition_manifest
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import ResearchDatasetManifest
from iqoption_research.research.reservations import ensure_reservation_file


class _FakeExecutor:
    def submit(self, _fn: Any, *_args: Any, **_kwargs: Any) -> Future[Any]:
        fut: Future[Any] = Future()
        return fut


def _fake_snapshot(manifest: ResearchDatasetManifest) -> Any:
    return SimpleNamespace(manifest=manifest, verify_integrity=lambda: True)


def _make_panel(tk_root: tk.Tk, tmp_path: Path) -> ModelLaboratoryPanel:
    ensure_reservation_file(tmp_path)
    nb = ttk.Notebook(tk_root)
    dash = SimpleNamespace(
        root=tmp_path,
        window=tk_root,
        executor=_FakeExecutor(),
        degraded_panels=set(),
    )
    return ModelLaboratoryPanel(dash, nb)  # type: ignore[arg-type]


def _make_candles(start_ts: int, count: int) -> list[Candle]:
    candles: list[Candle] = []
    for i in range(count):
        ts = start_ts + i * 60
        price = 1.1000 + (i % 10) * 0.0001
        candles.append(
            Candle(
                active_id=1,
                symbol="EURUSD",
                size=CandleSize.MIN_1,
                from_ts=ts,
                to_ts=ts + 60,
                at_ts=ts * 1_000_000_000,
                open=price,
                high=price + 0.0001,
                low=price - 0.0001,
                close=price + 0.00005,
                volume=100.0,
                bid=price,
                ask=price + 0.0001,
            )
        )
    return candles


def _make_manifest(
    snapshot_id: str,
    sha256_checksum: str,
    candle_count: int,
    from_ts: int,
    to_ts: int,
) -> ResearchDatasetManifest:
    return ResearchDatasetManifest(
        snapshot_id=snapshot_id,
        created_at_utc="2026-12-01T18:00:00+00:00",
        dataset_version="1.0",
        symbol="EURUSD",
        candle_size_seconds=60,
        from_ts=from_ts,
        to_ts=to_ts,
        from_utc="2026-11-01T00:00:00+00:00",
        to_utc="2026-12-01T00:00:00+00:00",
        total_candles_discovered=candle_count,
        total_candles_retained=candle_count,
        duplicate_boundaries_deduplicated=0,
        conflicts_quarantined_count=0,
        conflicts_quarantined=[],
        unscheduled_gaps_count=0,
        unscheduled_gaps=[],
        scheduled_closures_count=0,
        scheduled_closures=[],
        provenance_breakdown={"LEGACY_AUTHENTIC_COLLECTION": candle_count},
        source_files=[],
        eligibility_rules=["OFFLINE_TEST_FIXTURE"],
        sha256_checksum=sha256_checksum,
    )


@pytest.fixture
def tk_root() -> tk.Tk:
    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter display unavailable: {exc}")
    yield root
    with contextlib.suppress(tk.TclError):
        root.destroy()


def test_switching_snapshots_displays_matching_or_missing_partition(
    tk_root: tk.Tk,
    tmp_path: Path,
) -> None:
    candles_a = _make_candles(1_700_000_000, 1000)
    candles_b = _make_candles(1_710_000_000, 1100)

    snap_a_id = "rds_eurusd_m1_20261101_000000_aaaaaaaaaaaa"
    snap_a_sha = "a" * 64
    snap_b_id = "rds_eurusd_m1_20261115_000000_bbbbbbbbbbbb"
    snap_b_sha = "b" * 64
    snap_c_id = "rds_eurusd_m1_20261201_180526_ec59e69ac848"
    snap_c_sha = "c" * 64

    part_a = create_partition_manifest(candles_a, snap_a_id, snap_a_sha, is_synthetic=True)
    part_b = create_partition_manifest(candles_b, snap_b_id, snap_b_sha, is_synthetic=True)
    part_a.save(tmp_path / "data" / "partitions" / f"{part_a.manifest_id}.json")
    part_b.save(tmp_path / "data" / "partitions" / f"{part_b.manifest_id}.json")

    manifest_a = _make_manifest(
        snap_a_id, snap_a_sha, 1000, candles_a[0].from_ts, candles_a[-1].to_ts
    )
    manifest_b = _make_manifest(
        snap_b_id, snap_b_sha, 1100, candles_b[0].from_ts, candles_b[-1].to_ts
    )
    manifest_c = _make_manifest(snap_c_id, snap_c_sha, 1020, 1_720_000_000, 1_720_061_200)

    panel = _make_panel(tk_root, tmp_path)
    panel._apply_snapshot_list([
        _fake_snapshot(manifest_a),
        _fake_snapshot(manifest_b),
        _fake_snapshot(manifest_c),
    ])

    # Select snapshot A -> shows partition A only
    panel.snapshot_combo.current(0)
    panel._on_snapshot_selected()
    text_a = panel.dataset_detail_text.get("1.0", tk.END)
    assert part_a.manifest_id in text_a
    assert part_b.manifest_id not in text_a
    assert "No partition registered for this dataset." not in text_a

    # Switch to snapshot B -> shows partition B only
    panel.snapshot_combo.current(1)
    panel._on_snapshot_selected()
    text_b = panel.dataset_detail_text.get("1.0", tk.END)
    assert part_b.manifest_id in text_b
    assert part_a.manifest_id not in text_b
    assert "No partition registered for this dataset." not in text_b

    # Switch to snapshot C (no partition) -> never falls back to A or B
    panel.snapshot_combo.current(2)
    panel._on_snapshot_selected()
    text_c = panel.dataset_detail_text.get("1.0", tk.END)
    assert "No partition registered for this dataset." in text_c
    assert part_a.manifest_id not in text_c
    assert part_b.manifest_id not in text_c


def test_matching_snapshot_id_with_mismatched_sha256_is_not_displayed(
    tk_root: tk.Tk,
    tmp_path: Path,
) -> None:
    candles = _make_candles(1_700_000_000, 1000)
    snap_id = "rds_eurusd_m1_20261101_000000_aaaaaaaaaaaa"
    part = create_partition_manifest(candles, snap_id, "1" * 64, is_synthetic=True)
    part.save(tmp_path / "data" / "partitions" / f"{part.manifest_id}.json")

    manifest = _make_manifest(snap_id, "2" * 64, 1000, candles[0].from_ts, candles[-1].to_ts)
    panel = _make_panel(tk_root, tmp_path)
    panel._apply_snapshot_list([_fake_snapshot(manifest)])
    panel.snapshot_combo.current(0)
    panel._on_snapshot_selected()

    text = panel.dataset_detail_text.get("1.0", tk.END)
    assert "No partition registered for this dataset." in text
    assert part.manifest_id not in text


def test_freeze_and_evaluate_candidate_rejects_mismatched_snapshot_and_partition(
    tmp_path: Path,
) -> None:
    candles = _make_candles(1_700_000_000, 1000)
    part = create_partition_manifest(
        candles,
        "rds_eurusd_m1_20261101_000000_aaaaaaaaaaaa",
        "a" * 64,
        is_synthetic=True,
    )

    wrong_id_snap = SimpleNamespace(
        manifest=SimpleNamespace(
            snapshot_id="rds_eurusd_m1_20261201_180526_ec59e69ac848",
            parquet_sha256="a" * 64,
            sha256_checksum="a" * 64,
        ),
        load_candles=lambda: candles,
    )
    with pytest.raises(ValueError, match="belongs to snapshot"):
        freeze_and_evaluate_candidate(
            repo_root=tmp_path,
            model_family="logistic_regression",
            feature_set="basic",
            hyperparameters={},
            calibration_method="none",
            confidence_threshold=0.55,
            snapshot=wrong_id_snap,  # type: ignore[arg-type]
            partition_manifest=part,
            is_synthetic=True,
        )

    wrong_sha_snap = SimpleNamespace(
        manifest=SimpleNamespace(
            snapshot_id="rds_eurusd_m1_20261101_000000_aaaaaaaaaaaa",
            parquet_sha256="f" * 64,
            sha256_checksum="f" * 64,
        ),
        load_candles=lambda: candles,
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        freeze_and_evaluate_candidate(
            repo_root=tmp_path,
            model_family="logistic_regression",
            feature_set="basic",
            hyperparameters={},
            calibration_method="none",
            confidence_threshold=0.55,
            snapshot=wrong_sha_snap,  # type: ignore[arg-type]
            partition_manifest=part,
            is_synthetic=True,
        )
