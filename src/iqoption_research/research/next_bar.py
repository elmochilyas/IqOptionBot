"""Canonical next-bar candle-boundary research contract (EURUSD M1).

This module is additive: it does not change the frozen Phase 30 contract
(``aligned_contract``, deferred entry F+120 -> close F+180) or any artifact.
It defines the contract for the next generation of models so training labels,
inference, PAPER entry and settlement all refer to the same boundaries.

Timeline for a feature candle F (completed bar with ``from_ts = F - 60`` and
``to_ts = F``):

    observation / feature cutoff : F close (only candles <= F are used)
    decision boundary            : F close
    simulated entry boundary     : F close, at the candle close price
    target boundary              : F + 60 close, exact next completed bar
    label                        : sign(close[F+60] - close[F])
    tie                          : close[F+60] == close[F] -> TIE (-1), refunded
                                   and excluded from directional fitting

A missing or non-contiguous next candle rejects the row. Gaps never bridge:
each contiguous segment is processed independently. This contract assumes zero
processing latency and is a local research convention; it does not reproduce
official IQ Option Demo execution.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from iqoption_research.models.market import Candle
from iqoption_research.research.aligned_contract import FEATURES, outcome_label
from iqoption_research.research.features.pipeline import CausalFeaturePipeline
from iqoption_research.research.prospective import digest


@dataclass(frozen=True)
class NextBarContract:
    """Explicit boundaries for next-bar EURUSD M1 directional research."""

    version: str = "EURUSD_M1_NEXT_BAR_V1"
    timeframe_seconds: int = 60
    context_bars: int = 21
    feature_cutoff: str = "CLOSE_OF_FEATURE_CANDLE_F"
    decision_boundary: str = "F_CLOSE"
    entry_boundary: str = "F_CLOSE"
    target_boundary: str = "F_PLUS_60_CLOSE"
    entry_price: str = "COMPLETED_CANDLE_CLOSE_AT_F"
    target_price: str = "COMPLETED_CANDLE_CLOSE_AT_F_PLUS_60"
    assumed_processing_latency_seconds: float = 0.0
    tie_policy: str = "REFUND_AND_EXCLUDED_FROM_DIRECTIONAL_FIT"
    gap_policy: str = "REJECT_NONCONTIGUOUS_CONTEXT_OR_TARGET"
    feature_names: tuple[str, ...] = field(default=FEATURES)

    def entry_ts(self, feature_close: int) -> int:
        if feature_close % self.timeframe_seconds:
            raise ValueError("Feature close must align to the timeframe boundary")
        return feature_close

    def exit_ts(self, feature_close: int) -> int:
        return self.entry_ts(feature_close) + self.timeframe_seconds

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["feature_names"] = list(self.feature_names)
        data["observations_are_independent"] = False
        return data

    def signature(self) -> str:
        return digest(self.to_dict())


CONTRACT = NextBarContract()


@dataclass(frozen=True)
class NextBarDataset:
    X: np.ndarray
    y: np.ndarray
    feature_close: np.ndarray
    feature_start: np.ndarray
    expiry: np.ndarray
    exclusions: dict[str, int]
    fingerprint: str
    contract: NextBarContract = CONTRACT

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.contract.feature_names


def _segments(candles: list[Candle]) -> list[list[Candle]]:
    segments: list[list[Candle]] = []
    for candle in candles:
        if not segments or candle.from_ts != segments[-1][-1].to_ts:
            segments.append([])
        segments[-1].append(candle)
    return segments


def build_next_bar_dataset(
    candles: list[Candle],
    *,
    contract: NextBarContract = CONTRACT,
) -> NextBarDataset:
    """Build aligned features and next-bar labels; never bridge a gap."""
    ordered = sorted(candles, key=lambda c: c.from_ts)
    if any(b.from_ts <= a.from_ts for a, b in itertools.pairwise(ordered)):
        raise ValueError("Require unique chronological candles")
    X: list[list[float]] = []
    labels: list[int] = []
    closes: list[int] = []
    starts: list[int] = []
    expiries: list[int] = []
    counts: Counter[str] = Counter()
    for segment in _segments(ordered):
        rows = (
            CausalFeaturePipeline(include_volume=False, include_quotes=False)
            .transform(segment)
            .rows
        )
        for row in rows:
            index = row.index
            if row.is_warmup:
                counts["insufficient_context"] += 1
                continue
            if index + 1 >= len(segment):
                counts["missing_next_candle"] += 1
                continue
            feature_candle = segment[index]
            target = segment[index + 1]
            entry_ts = contract.entry_ts(feature_candle.to_ts)
            exit_ts = contract.exit_ts(feature_candle.to_ts)
            if (
                feature_candle.from_ts != feature_candle.to_ts - contract.timeframe_seconds
                or target.from_ts != entry_ts
                or target.to_ts != exit_ts
            ):
                counts["noncontiguous_target"] += 1
                continue
            X.append([row.features[name] for name in contract.feature_names])
            labels.append(outcome_label(feature_candle.close, target.close))
            closes.append(feature_candle.to_ts)
            starts.append(segment[index - (contract.context_bars - 1)].from_ts)
            expiries.append(exit_ts)
    matrix = np.asarray(X, dtype=float)
    if not len(X) or not np.isfinite(matrix).all():
        raise ValueError("No valid aligned next-bar rows")
    return NextBarDataset(
        matrix,
        np.asarray(labels),
        np.asarray(closes),
        np.asarray(starts),
        np.asarray(expiries),
        dict(counts),
        digest([_candle_signature(c) for c in ordered]),
        contract,
    )


def _candle_signature(candle: Candle) -> list[Any]:
    return [
        candle.symbol,
        int(candle.size),
        candle.from_ts,
        candle.to_ts,
        candle.open,
        candle.high,
        candle.low,
        candle.close,
        candle.volume,
    ]


def chronological_split_plan(
    dataset: NextBarDataset,
    *,
    edges: tuple[float, float, float, float] = (0.60, 0.75, 0.85, 1.0),
    embargo_bars: int = 1,
    minimum_rows: int = 30,
) -> dict[str, np.ndarray]:
    """Purged chronological split; labels never overlap the next partition."""
    if len(edges) != 4 or not math.isclose(edges[-1], 1.0) or list(edges) != sorted(edges):
        raise ValueError("Split edges must be four increasing values ending at 1.0")
    if embargo_bars < 0:
        raise ValueError("Embargo must be non-negative")
    n = len(dataset.y)
    cuts = [0, *(int(n * edge) for edge in edges)]
    names = ("train", "calibration", "selection", "test")
    splits: dict[str, np.ndarray] = {}
    previous_last_expiry: int | None = None
    for position, name in enumerate(names):
        indices = np.arange(cuts[position], cuts[position + 1])
        if not len(indices):
            raise ValueError(f"Empty {name} partition")
        lower = int(dataset.feature_start[indices[0]])
        if previous_last_expiry is not None:
            lower = max(
                lower,
                previous_last_expiry + embargo_bars * dataset.contract.timeframe_seconds,
            )
        upper = (
            int(dataset.expiry[-1]) + 1
            if name == "test"
            else int(dataset.feature_close[indices[-1]])
        )
        kept = indices[
            (dataset.feature_start[indices] >= lower) & (dataset.expiry[indices] < upper)
        ]
        if len(kept) < minimum_rows:
            raise ValueError(f"Insufficient purged rows in {name}")
        splits[name] = kept
        previous_last_expiry = int(dataset.expiry[kept].max())
    for left, right in itertools.pairwise(names):
        if dataset.expiry[splits[left]].max() >= dataset.feature_start[splits[right]].min():
            raise ValueError("Labels/context overlap chronological partitions")
    return splits


def assert_contract_compatible(
    metadata: Mapping[str, Any],
    *,
    contract: NextBarContract = CONTRACT,
) -> None:
    """Fail closed when an artifact declares a different research contract."""
    target = metadata.get("target_contract")
    if not isinstance(target, Mapping):
        nested = metadata.get("metadata")
        target = nested.get("target_contract") if isinstance(nested, Mapping) else None
    if not isinstance(target, Mapping):
        raise ValueError("ARTIFACT_CONTRACT_MISSING: no target_contract metadata")
    if str(target.get("version")) != contract.version:
        raise ValueError(
            f"ARTIFACT_CONTRACT_MISMATCH: {target.get('version')!r} != {contract.version!r}"
        )
    if int(target.get("timeframe", -1)) != contract.timeframe_seconds:
        raise ValueError("ARTIFACT_CONTRACT_MISMATCH: timeframe")
    if int(target.get("holding_seconds", -1)) != contract.timeframe_seconds:
        raise ValueError("ARTIFACT_CONTRACT_MISMATCH: holding horizon")
    features = target.get("features")
    if features is not None and tuple(features) != contract.feature_names:
        raise ValueError("ARTIFACT_FEATURE_SCHEMA_MISMATCH")
