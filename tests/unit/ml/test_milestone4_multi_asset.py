"""Milestone 4 verification suite: multi-asset backfill, alignment, features, Arm A/B, and forward batch exclusions."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from iqoption_research.market_data import instruments as inst_mod
from iqoption_research.market_data.catalog import DatasetCatalog
from iqoption_research.market_data.collection_engine import HistoricalCollectionCoordinator
from iqoption_research.market_data.instruments import Instrument, InstrumentRegistry
from iqoption_research.market_data.multi_asset_backfill import MultiAssetBackfillCoordinator
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.ml.cross_asset_features import (
    compute_cross_asset_features,
    usd_orientation_sign,
)
from iqoption_research.ml.forward_evaluation import (
    ReferenceModelSpec,
    evaluate_frozen_model_incremental,
    freeze_reference_model,
)
from iqoption_research.ml.multi_asset_comparison import run_controlled_multi_asset_comparison
from iqoption_research.ml.research_engine import HYPOTHESIS_BY_ID
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.dataset_manager import DiscoveredSource, ResearchDatasetManager
from iqoption_research.research.multi_asset_dataset import (
    build_synchronized_multi_asset_dataset,
    load_synchronized_multi_asset_dataset,
)
from iqoption_research.research.reservations import DEFAULT_RESERVATION_PATH, ReservationError


def _make_candles(
    symbol: str,
    active_id: int,
    start_ts: int,
    count: int,
    *,
    base_price: float = 1.1000,
    step_sec: int = 60,
    seed: int = 7,
    skip_indices: set[int] | None = None,
    trend_sign: float = 1.0,
) -> list[Candle]:
    rng = np.random.default_rng(seed)
    candles: list[Candle] = []
    price = base_price
    skip = skip_indices or set()
    for i in range(count):
        if i in skip:
            continue
        ts = start_ts + i * step_sec
        delta = trend_sign * (0.0002 * math.sin(i * 0.17) + float(rng.normal(0.0, 0.0003)))
        op = price
        cl = max(0.1, op + delta)
        hi = max(op, cl) + 0.00015
        lo = min(op, cl) - 0.00015
        candles.append(
            Candle(
                active_id=active_id,
                symbol=symbol,
                size=CandleSize.MIN_1,
                from_ts=ts,
                to_ts=ts + step_sec,
                at_ts=(ts + step_sec) * 1_000_000_000,
                open=op,
                high=hi,
                low=lo,
                close=cl,
                volume=10 + (i % 5),
                bid=cl,
                ask=cl,
                is_complete=True,
                provenance="historical",
            )
        )
        price = cl
    return candles


@pytest.fixture()
def synthetic_multi_asset_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register synthetic GBPUSD/USDJPY/EURGBP only inside alignment/feature/comparison tests."""
    synth_specs = {
        "GBPUSD": Instrument(
            symbol="GBPUSD", active_id=9002, display_name="GBP/USD", pip_size=0.0001, digits=5
        ),
        "USDJPY": Instrument(
            symbol="USDJPY", active_id=9003, display_name="USD/JPY", pip_size=0.01, digits=3
        ),
        "EURGBP": Instrument(
            symbol="EURGBP", active_id=9004, display_name="EUR/GBP", pip_size=0.0001, digits=5
        ),
    }
    patched_supported = {**inst_mod.SUPPORTED_INSTRUMENTS, **synth_specs}
    patched_by_id = {
        **inst_mod.ACTIVES_TO_INSTRUMENTS,
        **{v.active_id: v for v in synth_specs.values()},
    }
    monkeypatch.setattr(inst_mod, "SUPPORTED_INSTRUMENTS", patched_supported)
    monkeypatch.setattr(inst_mod, "ACTIVES_TO_INSTRUMENTS", patched_by_id)
    orig_norm = InstrumentRegistry.normalize_symbol.__func__

    @classmethod  # type: ignore[misc]
    def _norm(cls: type[InstrumentRegistry], symbol: str) -> str:
        cleaned = str(symbol).strip().upper().replace("/", "").replace("_", "")
        if cleaned in synth_specs:
            return cleaned
        return orig_norm(cls, symbol)

    monkeypatch.setattr(InstrumentRegistry, "normalize_symbol", _norm)


def _register_snapshot(
    root: Path,
    snapshot_id: str,
    candles: list[Candle],
) -> str:
    base_dir = root / "data" / "datasets"
    cat = DatasetCatalog(base_dir / "catalog.db")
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
    snap = ResearchDatasetManager(root).prepare_dataset(
        [src], snapshot_id=snapshot_id, purpose="DEVELOPMENT"
    )
    return snap.manifest.snapshot_id


def test_multi_asset_backfill_isolates_unverified_and_reuses_session(tmp_path: Path) -> None:
    coord = HistoricalCollectionCoordinator(repo_root=tmp_path)
    ma = MultiAssetBackfillCoordinator(coord)

    verified, blocked = ma.validate_requested_symbols([
        "EURUSD",
        "GBPUSD",
        "USDJPY",
        "EURGBP",
        "EURUSD-OTC",
    ])
    assert verified == ["EURUSD"]
    blocked_syms = {b.symbol: b.status for b in blocked}
    assert blocked_syms["GBPUSD"] == "BLOCKED_UNVERIFIED"
    assert blocked_syms["USDJPY"] == "BLOCKED_UNVERIFIED"
    assert blocked_syms["EURGBP"] == "BLOCKED_UNVERIFIED"
    assert blocked_syms["EURUSD_OTC"] == "BLOCKED_UNVERIFIED"

    # Synthetic single-session backfill for verified EURUSD
    start_dt = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
    start_ts = int(start_dt.timestamp())
    candles = _make_candles("EURUSD", 1, start_ts, 20)

    client = SimpleNamespace()
    client.assert_read_only = lambda: None
    client.get_candles = AsyncMock(return_value=candles)

    res = asyncio.run(
        ma.run_backfill(
            symbols=["EURUSD", "GBPUSD"],
            start_utc=start_dt.isoformat(),
            end_utc=datetime(2026, 11, 2, 10, 20, tzinfo=UTC).isoformat(),
            client=client,
            is_synthetic=True,
            operator_authorized=True,
            register_snapshots=False,
        )
    )
    assert res.blocked_count == 1
    assert any(r.symbol == "EURUSD" and r.job_id is not None for r in res.asset_reports)
    assert client.get_candles.await_count >= 1


def test_synchronized_alignment_closures_integrity_and_reservation(
    tmp_path: Path, synthetic_multi_asset_registry: None
) -> None:
    start_ts = int(datetime(2026, 11, 2, 0, 0, tzinfo=UTC).timestamp())
    eur_candles = _make_candles("EURUSD", 1, start_ts, 80, seed=1)
    # Contiguous GBPUSD covering [start+10m .. start+75m) -> missing 15 target boundary bars
    gbp_candles = _make_candles("GBPUSD", 9002, start_ts + 10 * 60, 65, base_price=1.27, seed=2)

    s_eur = _register_snapshot(tmp_path, "rds_snap_eur", eur_candles)
    s_gbp = _register_snapshot(tmp_path, "rds_snap_gbp", gbp_candles)

    bundle = build_synchronized_multi_asset_dataset(
        tmp_path, s_eur, [s_gbp], purpose="DEVELOPMENT", save=True
    )
    assert bundle.manifest.target_candle_count == 80
    assert bundle.manifest.common_eligible_count == 65
    assert bundle.manifest.missing_boundary_count == 15
    assert not bool(bundle.common_mask[0])
    assert not bool(bundle.common_mask[79])
    assert s_eur in bundle.manifest.source_snapshots["EURUSD"]["snapshot_id"]

    reloaded = load_synchronized_multi_asset_dataset(
        tmp_path, bundle.manifest.aligned_dataset_id, purpose="DEVELOPMENT"
    )
    assert reloaded.manifest.common_eligible_count == 65

    # Tamper detection on auxiliary snapshot (list_snapshots rejects corrupted checksum)
    gbp_pq = tmp_path / "data" / "research_datasets" / s_gbp / "candles.parquet"
    gbp_pq.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match=r"not found"):
        load_synchronized_multi_asset_dataset(
            tmp_path, bundle.manifest.aligned_dataset_id, purpose="DEVELOPMENT"
        )

    # Reservation protection: R3 blocked for DEVELOPMENT
    res_file = tmp_path / DEFAULT_RESERVATION_PATH
    res_file.parent.mkdir(parents=True, exist_ok=True)
    res_file.write_text(
        json.dumps({
            "reservations": [
                {
                    "id": "R3_CONFIRMATORY",
                    "purpose": "CONFIRMATORY",
                    "start_utc": datetime.fromtimestamp(start_ts, UTC).isoformat(),
                    "end_utc": datetime.fromtimestamp(start_ts + 80 * 60, UTC).isoformat(),
                }
            ]
        }),
        encoding="utf-8",
    )
    with pytest.raises(ReservationError):
        build_synchronized_multi_asset_dataset(
            tmp_path, s_eur, [s_gbp], purpose="DEVELOPMENT", save=False
        )


def test_cross_asset_quote_orientation_and_prefix_invariance(
    tmp_path: Path, synthetic_multi_asset_registry: None
) -> None:
    assert usd_orientation_sign("EURUSD") == 1.0
    assert usd_orientation_sign("GBPUSD") == 1.0
    assert usd_orientation_sign("USDJPY") == -1.0

    start_ts = int(datetime(2026, 11, 2, 0, 0, tzinfo=UTC).timestamp())
    n = 120
    eur_c = _make_candles("EURUSD", 1, start_ts, n, base_price=1.10, seed=10)
    gbp_c = _make_candles("GBPUSD", 9002, start_ts, n, base_price=1.27, seed=11)
    jpy_c = _make_candles("USDJPY", 9003, start_ts, n, base_price=150.0, seed=12, trend_sign=-1.0)
    eg_c = _make_candles("EURGBP", 9004, start_ts, n, base_price=0.86, seed=13)

    s_eur = _register_snapshot(tmp_path, "rds_s_eur", eur_c)
    s_gbp = _register_snapshot(tmp_path, "rds_s_gbp", gbp_c)
    s_jpy = _register_snapshot(tmp_path, "rds_s_jpy", jpy_c)
    s_eg = _register_snapshot(tmp_path, "rds_s_eg", eg_c)

    bundle_full = build_synchronized_multi_asset_dataset(
        tmp_path, s_eur, [s_gbp, s_jpy, s_eg], save=False
    )
    fm_full = compute_cross_asset_features(bundle_full)
    assert "x_usdjpy_ret_1" in fm_full.cross_feature_names
    assert "x_agg_triangular_div_1" in fm_full.cross_feature_names

    # Future perturbation test: mutate candles strictly after index 79 -> features <= 79 must be identical
    eur_pert = list(eur_c)
    for k in range(80, n):
        c = eur_pert[k]
        eur_pert[k] = Candle(
            active_id=c.active_id,
            symbol=c.symbol,
            size=c.size,
            from_ts=c.from_ts,
            to_ts=c.to_ts,
            at_ts=c.at_ts,
            open=c.open * 1.5,
            high=c.high * 1.5,
            low=c.low * 1.5,
            close=c.close * 1.5,
            volume=c.volume,
            bid=c.close * 1.5,
            ask=c.close * 1.5,
            is_complete=True,
            provenance="historical",
        )
    pert_root = tmp_path / "pert"
    s_eur_pert = _register_snapshot(pert_root, "rds_s_eur_pert", eur_pert)
    s_gbp_pert = _register_snapshot(pert_root, "rds_s_gbp_pert", gbp_c)
    s_jpy_pert = _register_snapshot(pert_root, "rds_s_jpy_pert", jpy_c)
    s_eg_pert = _register_snapshot(pert_root, "rds_s_eg_pert", eg_c)
    bundle_pert = build_synchronized_multi_asset_dataset(
        pert_root, s_eur_pert, [s_gbp_pert, s_jpy_pert, s_eg_pert], save=False
    )
    fm_pert = compute_cross_asset_features(bundle_pert)

    np.testing.assert_allclose(fm_full.arm_b_features[:80], fm_pert.arm_b_features[:80], atol=1e-12)
    assert np.array_equal(fm_full.warmup_mask[:80], fm_pert.warmup_mask[:80])


def test_controlled_arm_a_vs_b_comparison(
    tmp_path: Path, synthetic_multi_asset_registry: None
) -> None:
    assert "HYP_G_MULTI_ASSET_SYNCHRONIZED_CONTEXT" in HYPOTHESIS_BY_ID
    start_ts = int(datetime(2026, 11, 2, 0, 0, tzinfo=UTC).timestamp())
    n = 900
    eur_c = _make_candles("EURUSD", 1, start_ts, n, base_price=1.10, seed=21)
    gbp_c = _make_candles("GBPUSD", 9002, start_ts, n, base_price=1.27, seed=22)
    jpy_c = _make_candles("USDJPY", 9003, start_ts, n, base_price=150.0, seed=23)

    s_eur = _register_snapshot(tmp_path, "rds_comp_eur", eur_c)
    s_gbp = _register_snapshot(tmp_path, "rds_comp_gbp", gbp_c)
    s_jpy = _register_snapshot(tmp_path, "rds_comp_jpy", jpy_c)

    bundle = build_synchronized_multi_asset_dataset(tmp_path, s_eur, [s_gbp, s_jpy], save=True)
    report = run_controlled_multi_asset_comparison(
        tmp_path,
        bundle,
        model_families=("logistic_regression", "random_forest"),
        n_folds=3,
    )
    assert report.hypothesis_id == "HYP_G_MULTI_ASSET_SYNCHRONIZED_CONTEXT"
    assert report.genuine_execution_disabled is True
    assert len(report.rows) == 2
    for row in report.rows:
        assert row.arm_a.total_observations == row.arm_b.total_observations
        assert row.arm_a.total_observations > 0
    assert (Path(report.output_dir) / "comparison_summary.json").is_file()


def test_forward_eval_exclusion_breakdown_and_context_continuity(tmp_path: Path) -> None:
    start_ts = int(datetime(2026, 11, 1, 0, 0, tzinfo=UTC).timestamp())
    r1_c = _make_candles("EURUSD", 1, start_ts, 600, seed=31)
    r2_b1 = _make_candles("EURUSD", 1, start_ts + 600 * 60, 100, seed=32)
    r2_b2 = _make_candles("EURUSD", 1, start_ts + 700 * 60, 80, seed=33)

    s_r1 = _register_snapshot(tmp_path, "rds_r1_snap", r1_c)
    s_b1 = _register_snapshot(tmp_path, "rds_r2_b1", r2_b1)
    s_b2 = _register_snapshot(tmp_path, "rds_r2_b2", r2_b2)

    frozen = freeze_reference_model(
        tmp_path,
        ReferenceModelSpec(
            r1_snapshot_id=s_r1,
            model_family="logistic_regression",
            confidence_threshold=0.55,
        ),
    )
    res1 = evaluate_frozen_model_incremental(tmp_path, frozen.frozen_model_id, s_b1)
    assert res1.exclusion_breakdown["batch_total_candles"] == 100
    assert res1.exclusion_breakdown["warmup_excluded"] >= 20

    # Second contiguous batch uses prior R2 context so warmup_excluded == 0
    # AND recovers the previously unevaluable final candle of batch 1!
    res2 = evaluate_frozen_model_incremental(tmp_path, frozen.frozen_model_id, s_b2)
    assert res2.exclusion_breakdown["context_prepended_candles"] == 60
    assert res2.exclusion_breakdown["warmup_excluded"] == 0
    assert res2.exclusion_breakdown["recovered_boundary_count"] == 1
    assert res2.skipped_duplicate_count == 0
    assert res2.total_observations == res1.total_observations + res2.newly_evaluated_count


def test_instrument_discovery_protocol_sanitization_and_probe_allowlist(tmp_path: Path) -> None:
    from iqoption_research.connectors.iqoption.protocol import (
        validate_spot_market_data_frame,
    )
    from iqoption_research.market_data.instrument_discovery import (
        DiscoveryStatus,
        analyze_initialization_data_response,
        parse_initialization_data_actives,
        save_discovery_evidence,
    )

    valid_frame = {
        "name": "sendMessage",
        "msg": {"name": "get-initialization-data", "version": "4.0", "body": {}},
        "request_id": "init-1",
    }
    validate_spot_market_data_frame(valid_frame, authenticated=True)

    # 1. Realistic IQ Option prefixes ("front.EURUSD", "fx.USDJPY") & dynamic category discovery
    fake_resp = {
        "name": "initialization-data",
        "request_id": "init-1",
        "msg": {
            "forex": {
                "actives": {
                    "1": {
                        "name": "front.EURUSD",
                        "enabled": True,
                        "precision": 5,
                        "pip_size": 0.0001,
                    },
                    "5": {"name": "front.GBP/USD", "enabled": True, "precision": 5},
                    "6": {"name": "fx.USDJPY", "enabled": True, "precision": 3},
                    "2": {"name": "EUR/GBP", "enabled": True, "precision": 5},
                    "76": {"name": "front.EUR/USD-OTC", "enabled": True, "precision": 5},
                }
            }
        },
    }
    items, status, diag = analyze_initialization_data_response(fake_resp)
    assert status == DiscoveryStatus.DISCOVERY_VERIFIED
    assert diag["total_actives_scanned"] == 5
    by_sym = {(i.symbol, i.is_otc): i for i in items}
    assert by_sym["EURUSD", False].active_id == 1
    assert by_sym["GBPUSD", False].active_id == 5
    assert by_sym["USDJPY", False].active_id == 6
    assert by_sym["EURGBP", False].active_id == 2
    assert by_sym["EURUSD_OTC", True].active_id == 76
    assert all(not i.candle_availability_verified for i in items)

    # 2. Explicit failure/empty/schema classifications
    _, st_empty, _ = analyze_initialization_data_response({
        "name": "initialization-data",
        "msg": {},
    })
    assert st_empty == DiscoveryStatus.EMPTY_RESPONSE

    _, st_schema, _ = analyze_initialization_data_response({
        "name": "unexpected",
        "msg": {"foo": 1},
    })
    assert st_schema == DiscoveryStatus.UNSUPPORTED_RESPONSE_SCHEMA

    _, st_nomatch, d_nomatch = analyze_initialization_data_response({
        "name": "initialization-data",
        "msg": {"binary": {"actives": {"99": {"name": "BTCUSD"}}}},
    })
    assert st_nomatch == DiscoveryStatus.NO_MATCHING_INSTRUMENTS
    assert d_nomatch["rejection_reasons"]["filtered_by_target_symbols"] == 1
    assert "BTCUSD" in d_nomatch["sample_raw_names"]

    _, st_fail, d_fail = analyze_initialization_data_response({
        "name": "result",
        "msg": {"isSuccessful": False, "message": "not authorized"},
    })
    assert st_fail == DiscoveryStatus.REQUEST_FAILED
    assert "not authorized" in (d_fail["broker_error"] or "")

    assert len(parse_initialization_data_actives(fake_resp)) == 5

    saved = save_discovery_evidence(
        tmp_path,
        {
            "ssid": "secret-ssid",
            "token": "secret",
            "balances": [{"amount": 1000}],
            "instruments": [i.to_dict() for i in items],
        },
    )
    saved_doc = json.loads(saved.read_text(encoding="utf-8"))
    assert "ssid" not in saved_doc
    assert "token" not in saved_doc
    assert "balances" not in saved_doc
    assert len(saved_doc["instruments"]) == 5


def test_bounded_diagnostic_probe_allowlist_and_comparison() -> None:
    from iqoption_research.connectors.iqoption.exceptions import TradingNotAllowedError
    from iqoption_research.connectors.iqoption.protocol import (
        SPOT_ALLOWED_ACTIVE_IDS,
        validate_diagnostic_candle_probe_frame,
        validate_spot_market_data_frame,
    )
    from iqoption_research.market_data.instrument_discovery import (
        compare_probe_candle_series,
        summarize_probe_candles,
    )
    from iqoption_research.market_data.instruments import SUPPORTED_INSTRUMENTS

    # Spot allowlist and Spot registry remain untouched
    assert SPOT_ALLOWED_ACTIVE_IDS == (1,)
    assert set(SUPPORTED_INSTRUMENTS.keys()) == {
        "EURUSD",
        "EURUSD_OTC",
        "EURUSD_OP",
        "EURGBP_OP",
        "USDJPY_OP",
        "GBPUSD_OP",
    }

    for aid in (1, 1861, 1862, 1865, 1867):
        frame = {
            "name": "sendMessage",
            "msg": {
                "name": "get-candles",
                "version": "2.0",
                "body": {"active_id": aid, "size": 60, "count": 20, "to": 1790000000},
            },
            "request_id": f"probe-{aid}",
        }
        validate_diagnostic_candle_probe_frame(frame, authenticated=True)
        if aid != 1:
            with pytest.raises(TradingNotAllowedError):
                validate_spot_market_data_frame(frame, authenticated=True)

    # Reject count > 20, size != 60, or OTC/unapproved IDs
    with pytest.raises(TradingNotAllowedError):
        validate_diagnostic_candle_probe_frame(
            {
                "name": "sendMessage",
                "msg": {
                    "name": "get-candles",
                    "version": "2.0",
                    "body": {"active_id": 1861, "size": 60, "count": 21, "to": 1790000000},
                },
            },
            authenticated=True,
        )
    with pytest.raises(TradingNotAllowedError):
        validate_diagnostic_candle_probe_frame(
            {
                "name": "sendMessage",
                "msg": {
                    "name": "get-candles",
                    "version": "2.0",
                    "body": {"active_id": 76, "size": 60, "count": 10, "to": 1790000000},
                },
            },
            authenticated=True,
        )

    c_ref = [
        {
            "from": 1790000000,
            "to": 1790000060,
            "open": 1.10001,
            "max": 1.10025,
            "min": 1.09995,
            "close": 1.10015,
            "volume": 12,
        },
        {
            "from": 1790000060,
            "to": 1790000120,
            "open": 1.10015,
            "max": 1.10030,
            "min": 1.10005,
            "close": 1.10020,
            "volume": 14,
        },
    ]
    c_op_diff = [
        {
            "from": 1790000000,
            "to": 1790000060,
            "open": 1.100015,
            "max": 1.100255,
            "min": 1.099955,
            "close": 1.100155,
            "volume": 12,
        },
        {
            "from": 1790000060,
            "to": 1790000120,
            "open": 1.100155,
            "max": 1.100305,
            "min": 1.100055,
            "close": 1.100205,
            "volume": 14,
        },
    ]
    summ = summarize_probe_candles(c_op_diff, requested_active_id=1861, envelope_active_id=1861)
    assert summ["observed_price_precision"] == 6
    assert summ["volume_present_count"] == 2
    comp = compare_probe_candle_series(c_ref, c_op_diff)
    assert comp["overlapping_timestamps"] == 2
    assert comp["streams_identical_on_overlap"] is False
    assert comp["max_ohlc_abs_diff"] == pytest.approx(5e-6, abs=1e-9)


def test_options_product_namespaces_pilot_and_cross_asset_compatibility(tmp_path: Path) -> None:
    from iqoption_research.connectors.iqoption.exceptions import (
        TradingNotAllowedError,
        UnsupportedInstrumentError,
    )
    from iqoption_research.connectors.iqoption.protocol import (
        MULTI_ASSET_RESEARCH_ACTIVE_IDS,
        OPTIONS_PRODUCT_RESEARCH_ACTIVE_IDS,
        SPOT_ALLOWED_ACTIVE_IDS,
        validate_spot_market_data_frame,
    )
    from iqoption_research.market_data.instruments import InstrumentRegistry
    from iqoption_research.market_data.multi_asset_backfill import (
        IDENTITY_ENVELOPE_LIMITATION,
        OPTIONS_PRODUCT_RESEARCH_SYMBOLS,
        PILOT_END_UTC,
        PILOT_START_UTC,
    )

    # 1. Spot allowlist unchanged; options-product IDs explicitly scoped
    assert SPOT_ALLOWED_ACTIVE_IDS == (1,)
    assert OPTIONS_PRODUCT_RESEARCH_ACTIVE_IDS == (1861, 1862, 1865, 1867)
    assert MULTI_ASSET_RESEARCH_ACTIVE_IDS == (1, 1861, 1862, 1865, 1867)

    # 2. Spot vs options-product separation and unverified Spot rejection
    eur_spot = InstrumentRegistry.get("EURUSD")
    eur_op = InstrumentRegistry.get("EURUSD_OP")
    assert eur_spot.active_id == 1 and eur_spot.product_classification == "SPOT"
    assert eur_op.active_id == 1861 and eur_op.product_classification == "OPTIONS_PRODUCT"
    assert eur_op.pip_size is None
    assert InstrumentRegistry.get("USDJPY_OP").active_id == 1865
    assert usd_orientation_sign("USDJPY_OP") == -1.0
    for unverified_spot in ("GBPUSD", "USDJPY", "EURGBP"):
        with pytest.raises(UnsupportedInstrumentError):
            InstrumentRegistry.get(unverified_spot)

    # OTC IDs (76, 77, 81, 85) rejected even under multi-asset research scope
    for otc_id in (76, 77, 81, 85):
        with pytest.raises(TradingNotAllowedError):
            validate_spot_market_data_frame(
                {
                    "name": "sendMessage",
                    "msg": {
                        "name": "get-candles",
                        "version": "2.0",
                        "body": {"active_id": otc_id, "size": 60, "count": 10, "to": 1792065660},
                    },
                },
                authenticated=True,
                allowed_active_ids=MULTI_ASSET_RESEARCH_ACTIVE_IDS,
                allowed_timeframes=(60,),
            )

    # 3. Synthetic 2-hour Pilot run over all 4 *_OP streams
    coord = HistoricalCollectionCoordinator(repo_root=tmp_path)
    ma = MultiAssetBackfillCoordinator(coord)
    pilot_start = int(datetime.fromisoformat(PILOT_START_UTC).timestamp())
    pilot_end = int(datetime.fromisoformat(PILOT_END_UTC).timestamp())
    count = (pilot_end - pilot_start) // 60

    async def _pilot_get_candles(
        symbol: str, size: int, count: int, *, endtime: int | None = None
    ) -> list[Candle]:
        inst = InstrumentRegistry.get(symbol)
        return _make_candles(inst.symbol, inst.active_id, pilot_start, count, seed=inst.active_id)

    client = SimpleNamespace()
    client.assert_read_only = lambda: None
    client.get_candles = AsyncMock(side_effect=_pilot_get_candles)

    res = asyncio.run(
        ma.run_backfill(
            symbols=OPTIONS_PRODUCT_RESEARCH_SYMBOLS,
            start_utc=PILOT_START_UTC,
            end_utc=PILOT_END_UTC,
            client=client,
            is_synthetic=True,
            operator_authorized=True,
            register_snapshots=False,
        )
    )
    assert len(res.asset_reports) == 4
    for rep in res.asset_reports:
        assert rep.product_classification == "OPTIONS_PRODUCT"
        assert rep.identity_limitation == IDENTITY_ENVELOPE_LIMITATION
        assert rep.job_id is not None

    # 4. Alignment & cross-asset feature compatibility (EURUSD Spot target + *_OP aux)
    eur_c = _make_candles("EURUSD", 1, pilot_start, count, base_price=1.10, seed=1)
    gbp_op_c = _make_candles("GBPUSD_OP", 1867, pilot_start, count, base_price=1.27, seed=2)
    jpy_op_c = _make_candles("USDJPY_OP", 1865, pilot_start, count, base_price=150.0, seed=3)
    eg_op_c = _make_candles("EURGBP_OP", 1862, pilot_start, count, base_price=0.86, seed=4)

    s_eur = _register_snapshot(tmp_path, "rds_pilot_eur", eur_c)
    s_gbp = _register_snapshot(tmp_path, "rds_pilot_gbp_op", gbp_op_c)
    s_jpy = _register_snapshot(tmp_path, "rds_pilot_jpy_op", jpy_op_c)
    s_eg = _register_snapshot(tmp_path, "rds_pilot_eg_op", eg_op_c)

    bundle = build_synchronized_multi_asset_dataset(
        tmp_path, s_eur, [s_gbp, s_jpy, s_eg], save=False
    )
    assert bundle.manifest.target_symbol == "EURUSD"
    assert bundle.manifest.common_eligible_count == count
    fm = compute_cross_asset_features(bundle)
    assert "x_usdjpy_op_ret_1" in fm.cross_feature_names
    assert "x_agg_triangular_div_1" in fm.cross_feature_names


def test_end_to_end_options_product_snapshot_registration_and_failure_report(
    tmp_path: Path,
) -> None:
    """Verify full non-synthetic _OP pipeline: collection -> integrity -> discover_sources -> snapshot."""
    from iqoption_research.market_data.instruments import InstrumentRegistry
    from iqoption_research.market_data.multi_asset_backfill import (
        OPTIONS_PRODUCT_RESEARCH_SYMBOLS,
        PILOT_END_UTC,
        PILOT_START_UTC,
    )

    coord = HistoricalCollectionCoordinator(repo_root=tmp_path)
    ma = MultiAssetBackfillCoordinator(coord)
    pilot_start = int(datetime.fromisoformat(PILOT_START_UTC).timestamp())
    pilot_end = int(datetime.fromisoformat(PILOT_END_UTC).timestamp())

    async def _fake_get_candles(
        symbol: str, size: int, count: int, *, endtime: int | None = None
    ) -> SimpleNamespace:
        inst = InstrumentRegistry.get(symbol)
        end_bound = endtime if endtime is not None else pilot_end
        start_bound = max(pilot_start, end_bound - count * 60)
        n_bars = (end_bound - start_bound) // 60
        candles = _make_candles(
            inst.symbol, inst.active_id, start_bound, n_bars, seed=inst.active_id
        )
        return SimpleNamespace(candle_list=candles, response_evidence={})

    client = SimpleNamespace()
    client.assert_read_only = lambda: None
    client.get_candles = AsyncMock(side_effect=_fake_get_candles)

    res = asyncio.run(
        ma.run_backfill(
            symbols=OPTIONS_PRODUCT_RESEARCH_SYMBOLS,
            start_utc=PILOT_START_UTC,
            end_utc=PILOT_END_UTC,
            client=client,
            is_synthetic=False,
            operator_authorized=True,
            register_snapshots=True,
        )
    )
    assert res.completed_count == 4
    assert res.failed_count == 0
    assert res.report_path is not None and Path(res.report_path).is_file()
    for rep in res.asset_reports:
        assert rep.status == "COMPLETED_VERIFIED"
        assert rep.retained_candles == 120
        assert rep.gap_count == 0
        assert rep.verified is True
        assert rep.snapshot_id is not None
        assert rep.snapshot_id.startswith(f"rds_{rep.symbol.lower()}_")

    # Failure visibility: pre-verification failure must NOT report gap_count=0
    failure_root = tmp_path / "failure_case"
    failure_root.mkdir()
    failure_coord = HistoricalCollectionCoordinator(repo_root=failure_root)
    failure_ma = MultiAssetBackfillCoordinator(failure_coord)
    bad_client = SimpleNamespace()
    bad_client.assert_read_only = lambda: None
    bad_client.get_candles = AsyncMock(side_effect=RuntimeError("simulated_broker_disconnect"))
    fail_res = asyncio.run(
        failure_ma.run_backfill(
            symbols=["EURUSD_OP"],
            start_utc=PILOT_START_UTC,
            end_utc=PILOT_END_UTC,
            client=bad_client,
            is_synthetic=False,
            operator_authorized=True,
            register_snapshots=True,
        )
    )
    assert fail_res.failed_count == 1
    frep = fail_res.asset_reports[0]
    assert frep.status == "FAILED"
    assert frep.failed_stage == "INTEGRITY_VERIFICATION"
    assert "simulated_broker_disconnect" in (frep.error or "") or "Zero receipts" in (
        frep.error or ""
    )
    assert frep.gap_count is None


def test_gap_aware_sunday_reopen_policy_rejects_intraday_unexplained_gaps() -> None:
    from iqoption_research.research.dataset_manager import (
        GAP_AWARE_MIN_VERIFIED_CANDLES,
        gap_aware_development_eligible,
    )

    # Sunday 17:00 America/New_York (EDT=21:00 UTC, EST=22:00 UTC) single-bar gap is eligible
    sun_edt_ts = int(datetime(2026, 10, 18, 21, 0, tzinfo=UTC).timestamp())
    sun_est_ts = int(datetime(2026, 11, 1, 22, 0, tzinfo=UTC).timestamp())
    rep_sunday = {
        "errors": [],
        "coverage_classification": "INCOMPLETE_MARKET_COVERAGE",
        "provenance_status": ["AUTHENTIC_BROKER_COLLECTION"],
        "unique_verified_candles": GAP_AWARE_MIN_VERIFIED_CANDLES,
        "coverage_gaps": [
            {
                "unexplained_open_bars": 2,
                "unexplained_source_gaps": [
                    {"from_ts": sun_edt_ts, "to_ts": sun_edt_ts + 60},
                    {"from_ts": sun_est_ts, "to_ts": sun_est_ts + 60},
                ],
                "confirmed_source_gaps": [],
            }
        ],
    }
    assert gap_aware_development_eligible(rep_sunday) is True

    # Any intraday or multi-bar unexplained gap MUST be rejected (no blanket exemption)
    tue_ts = int(datetime(2026, 10, 20, 14, 0, tzinfo=UTC).timestamp())
    rep_intraday = {
        **rep_sunday,
        "coverage_gaps": [
            {
                "unexplained_open_bars": 1,
                "unexplained_source_gaps": [{"from_ts": tue_ts, "to_ts": tue_ts + 60}],
                "confirmed_source_gaps": [],
            }
        ],
    }
    assert gap_aware_development_eligible(rep_intraday) is False


def test_desktop_run_multi_asset_ab_button_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real ModelLaboratoryPanel.btn_multi_asset_ab callback end-to-end."""
    import time
    import tkinter as tk
    from concurrent.futures import ThreadPoolExecutor
    from tkinter import ttk

    from iqoption_research.desktop.laboratory_panel import ModelLaboratoryPanel, messagebox

    start_ts = int(datetime(2026, 11, 2, 0, 0, tzinfo=UTC).timestamp())
    n = 900
    eur_c = _make_candles("EURUSD", 1, start_ts, n, base_price=1.10, seed=41)
    gbp_c = _make_candles("GBPUSD_OP", 1867, start_ts, n, base_price=1.27, seed=42)
    jpy_c = _make_candles("USDJPY_OP", 1865, start_ts, n, base_price=150.0, seed=43)

    s_eur = _register_snapshot(tmp_path, "rds_ui_eur", eur_c)
    s_gbp = _register_snapshot(tmp_path, "rds_ui_gbp_op", gbp_c)
    s_jpy = _register_snapshot(tmp_path, "rds_ui_jpy_op", jpy_c)
    bundle = build_synchronized_multi_asset_dataset(tmp_path, s_eur, [s_gbp, s_jpy], save=True)

    root = tk.Tk()
    root.withdraw()
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        nb = ttk.Notebook(root)
        dash = SimpleNamespace(root=tmp_path, executor=executor, window=root)

        info_calls: list[tuple[str, str]] = []
        err_calls: list[tuple[str, str]] = []
        warn_calls: list[tuple[str, str]] = []
        monkeypatch.setattr(messagebox, "askyesno", lambda _t, _m: True)
        monkeypatch.setattr(messagebox, "showinfo", lambda t, m: info_calls.append((t, m)))
        monkeypatch.setattr(messagebox, "showerror", lambda t, m: err_calls.append((t, m)))
        monkeypatch.setattr(messagebox, "showwarning", lambda t, m: warn_calls.append((t, m)))

        panel = ModelLaboratoryPanel(dash, nb)
        # Drain initial _read_offline_data future from __init__
        init_deadline = time.monotonic() + 10.0
        while panel.busy() and time.monotonic() < init_deadline:
            root.update()
            panel.tick()
            time.sleep(0.02)

        panel.btn_multi_asset_ab.invoke()
        assert not warn_calls, f"Unexpected busy/warning dialog: {warn_calls}"
        assert panel.sub_notebook.index(panel.sub_notebook.select()) == 1
        assert panel.active_future is not None

        deadline = time.monotonic() + 30.0
        while panel.active_future is not None and time.monotonic() < deadline:
            root.update()
            panel.tick()
            time.sleep(0.05)

        assert not err_calls, f"Unexpected errors: {err_calls}"
        assert panel.active_future is None
        assert float(panel.train_progress["value"]) == 100.0
        assert len(info_calls) == 1
        assert bundle.manifest.aligned_dataset_id in info_calls[0][1]
        assert "logistic_regression" in info_calls[0][1]
        assert "random_forest" in info_calls[0][1]

        comp_dirs = list((tmp_path / "data" / "multi_asset_comparisons").glob("macomp_*"))
        assert len(comp_dirs) == 1
        assert (comp_dirs[0] / "comparison_summary.json").is_file()
    finally:
        executor.shutdown(wait=False)
        with contextlib.suppress(tk.TclError):
            nb.destroy()
