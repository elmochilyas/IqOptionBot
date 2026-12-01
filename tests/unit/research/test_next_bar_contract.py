"""Deterministic tests for the canonical next-bar candle-boundary contract."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from iqoption_research.execution.engine import PaperTradingConfig, PaperTradingEngine
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.aligned_contract import FEATURES
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.research.next_bar import (
    CONTRACT,
    NextBarContract,
    NextBarDataset,
    assert_contract_compatible,
    build_next_bar_dataset,
    chronological_split_plan,
)
from iqoption_research.streaming.buffer import BufferStatus

START = 1_796_000_000 // 60 * 60


def _candle(to_ts: int, close: float, *, open_price: float | None = None) -> Candle:
    open_price = close if open_price is None else open_price
    return Candle(
        active_id=1,
        symbol="EURUSD",
        size=CandleSize.MIN_1,
        from_ts=to_ts - 60,
        to_ts=to_ts,
        at_ts=to_ts * 1_000_000_000,
        open=open_price,
        high=max(open_price, close) + 0.00002,
        low=min(open_price, close) - 0.00002,
        close=close,
        volume=100.0 + (to_ts % 7),
        bid=close,
        ask=close,
        is_complete=True,
        provenance="historical",
    )


def _segment(start: int, count: int, *, seed: int = 7, step: float = 0.00005) -> list[Candle]:
    rng = np.random.default_rng(seed)
    price = 1.09
    out: list[Candle] = []
    for index in range(count):
        price = round(price + float(rng.normal(0.0, step)), 6)
        close = price
        open_price = round(close - float(rng.normal(0.0, step / 3)), 6)
        out.append(_candle(start + (index + 1) * 60, close, open_price=open_price))
    return out


def test_labels_and_boundaries_are_exact() -> None:
    candles = _segment(START, 40)
    dataset = build_next_bar_dataset(candles)

    assert dataset.contract == CONTRACT
    assert dataset.feature_names == FEATURES
    assert len(dataset.y) == 40 - 21
    assert np.isfinite(dataset.X).all()
    assert set(np.unique(dataset.y)) <= {-1, 0, 1}

    by_ts = {c.to_ts: c for c in candles}
    for row in range(len(dataset.y)):
        feature_close = int(dataset.feature_close[row])
        entry_ts = CONTRACT.entry_ts(feature_close)
        exit_ts = CONTRACT.exit_ts(feature_close)
        assert entry_ts == feature_close
        assert exit_ts == feature_close + 60
        assert dataset.expiry[row] == exit_ts
        # 21 context candles: the feature candle plus 20 preceding bars.
        assert dataset.feature_start[row] == feature_close - 21 * 60
        delta = by_ts[exit_ts].close - by_ts[entry_ts].close
        expected = 1 if delta > 0 else 0 if delta < 0 else -1
        assert dataset.y[row] == expected


def test_tie_is_label_minus_one() -> None:
    candles = _segment(START, 30)
    for index in range(25, len(candles)):
        previous = candles[index - 1]
        candles[index] = _candle(
            candles[index].to_ts,
            previous.close,
            open_price=previous.close,
        )
    dataset = build_next_bar_dataset(candles)
    assert dataset.y[-1] == -1


def test_engine_entry_and_settlement_match_contract_boundaries() -> None:
    candles = _segment(START, 30)
    engine = PaperTradingEngine(
        PaperTradingConfig(is_replay=True, payout_rate=0.85, candle_size_seconds=60),
        signal_generator=lambda _row: (SignalDirection.CALL, 0.62),
    )

    def _fake_update(candle: object, *, now_ts: float) -> SimpleNamespace:
        del candle, now_ts
        return SimpleNamespace(
            success=True,
            status=BufferStatus.READY,
            validation=None,
            feature_row=object(),
            warmup_remaining=0,
            message="fixture",
        )

    engine.feature_buffer.update = _fake_update  # type: ignore[method-assign]

    opened = engine.process_candle(candles[0], now_ts=float(candles[0].to_ts) + 0.1)
    order = opened.new_order
    assert order is not None
    entry_ts = int(order.entry_ts)
    assert entry_ts == candles[0].to_ts == CONTRACT.entry_ts(entry_ts)
    assert order.metadata["target_candle_to_ts"] == CONTRACT.exit_ts(entry_ts)
    assert order.metadata["target_candle_to_ts"] == candles[1].to_ts

    settled = engine.process_candle(candles[1], now_ts=float(candles[1].to_ts) + 0.1)
    assert len(settled.settled_orders) == 1
    assert settled.settled_orders[0].order_id == order.order_id


def test_future_candles_cannot_change_past_features() -> None:
    candles = _segment(START, 45)
    before = build_next_bar_dataset(candles)

    mutated = list(candles)
    tail = mutated[-1]
    mutated[-1] = _candle(tail.to_ts, tail.close + 0.01, open_price=tail.open + 0.01)

    after = build_next_bar_dataset(mutated)
    shared = len(after.y)
    assert shared == len(before.y)
    compare = before.feature_close < mutated[-1].from_ts
    indices = np.flatnonzero(compare)
    assert len(indices) >= 20
    np.testing.assert_array_equal(before.X[indices], after.X[indices])


def test_gap_never_produces_a_crossing_label() -> None:
    left = _segment(START, 30, seed=11)
    right = _segment(left[-1].to_ts + 600, 30, seed=12)
    dataset = build_next_bar_dataset([*left, *right])

    gap_start = left[-1].to_ts
    assert not np.any(dataset.feature_close == gap_start)
    assert dataset.expiry.max() >= right[0].from_ts
    for row in range(len(dataset.y)):
        assert int(dataset.expiry[row]) - int(dataset.feature_close[row]) == 60


def test_market_closure_is_a_segment_boundary() -> None:
    session_one = _segment(START, 30, seed=21)
    weekend_start = session_one[-1].to_ts + 2 * 86400
    session_two = _segment(weekend_start, 30, seed=22)
    dataset = build_next_bar_dataset([*session_one, *session_two])
    assert len(dataset.y) == (30 - 20 - 1) * 2
    assert not np.any(
        (dataset.feature_close < weekend_start) & (dataset.expiry > session_one[-1].to_ts)
    )


def test_split_plan_is_purged_and_chronological() -> None:
    dataset = build_next_bar_dataset(_segment(START, 800, seed=31))
    splits = chronological_split_plan(dataset)
    names = ("train", "calibration", "selection", "test")
    assert all(len(splits[name]) >= 30 for name in names)
    assert (
        dataset.feature_close[splits["train"]].max()
        < dataset.feature_close[splits["calibration"]].min()
    )
    for left, right in itertools.pairwise(names):
        assert dataset.expiry[splits[left]].max() < dataset.feature_start[splits[right]].min()
        assert len(np.intersect1d(splits[left], splits[right])) == 0


def test_split_plan_rejects_overlapping_labels() -> None:
    dataset = build_next_bar_dataset(_segment(START, 300, seed=41))
    leaked = NextBarDataset(
        X=dataset.X,
        y=dataset.y,
        feature_close=dataset.feature_close,
        feature_start=dataset.feature_start,
        expiry=dataset.expiry + 10_000,
        exclusions=dataset.exclusions,
        fingerprint=dataset.fingerprint,
    )
    with pytest.raises(ValueError, match=r"overlap|Insufficient"):
        chronological_split_plan(leaked)


def test_contract_metadata_validation() -> None:
    valid = {
        "target_contract": {
            "version": CONTRACT.version,
            "timeframe": 60,
            "holding_seconds": 60,
            "features": list(FEATURES),
        }
    }
    assert_contract_compatible(valid)
    assert_contract_compatible({"metadata": valid})

    for invalid in (
        {"target_contract": {**valid["target_contract"], "version": "OTHER"}},
        {"target_contract": {**valid["target_contract"], "holding_seconds": 120}},
        {"target_contract": {**valid["target_contract"], "features": ["only_one"]}},
        {},
    ):
        with pytest.raises(ValueError):
            assert_contract_compatible(invalid)


def test_legacy_phase30_contract_is_rejected() -> None:
    legacy = {
        "target_contract": {
            "version": "EURUSD_DELAYED_CONDITIONAL_DIRECTION_V1",
            "timeframe": 60,
            "holding_seconds": 60,
            "entry_delay_from_feature_close": 120,
        }
    }
    with pytest.raises(ValueError, match="CONTRACT_MISMATCH"):
        assert_contract_compatible(legacy)


def test_dataset_rejects_empty_or_nonfinite_input() -> None:
    with pytest.raises(ValueError):
        build_next_bar_dataset([])
    with pytest.raises(ValueError):
        build_next_bar_dataset(_segment(START, 5))
    assert NextBarContract().signature() == CONTRACT.signature()
