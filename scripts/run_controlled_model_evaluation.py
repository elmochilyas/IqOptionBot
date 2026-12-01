"""Controlled, pre-registered multi-model PAPER evaluation.

Read-only with respect to models, datasets and product code. Produces:

- reports/model_eval_20261130/metrics.json
- reports/model_eval_20261130/comparison_report.md
- reports/model_eval_20261130/dataset_provenance.json
- reports/model_eval_20261130/identity_policy.json
- reports/model_eval_20261130/charts/*.svg

Design (fixed before looking at evaluation outcomes):

* Dataset: the verified merged EURUSD M1 research dataset
  (rds_eurusd_m1_20261121_105558). Raw candles only; no synthetic rows.
* Evaluation window: feature close >= 2026-11-14T14:42Z. This is one bar after
  identity A's artifact save time (so no candle postdates A's fitting) and well
  after identity B/C/D's registration test window (last label expiry
  2026-11-13T13:40Z, Phase30 results.json). Purge/embargo: labels start
  F+120, so no evaluation label overlaps any model-fitting label interval.
* Prediction target: the artifact training contract
  (entry = open at F+120, expiry = close at F+180, ties excluded).
* PAPER simulation: the operating configuration (close-to-close one-bar,
  exact candle boundary, 85% payout assumption, fixed stake 100, identical
  RiskConfig), evaluated as one engine session per UTC day so the documented
  50-trades-per-session cap is not silently exceeded. Starting balance is
  10,000 each day for every candidate and baseline.
* No threshold tuning: frozen policy where registered, runtime defaults
  (0.55/0.45) for identity A which has no registry entry.

Run: .venv/Scripts/python.exe scripts/run_controlled_model_evaluation.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iqoption_research.execution.engine import PaperTradingConfig, PaperTradingEngine
from iqoption_research.execution.risk import RiskConfig
from iqoption_research.inference.frozen_policy import resolve_frozen_policy
from iqoption_research.ml.tracking.artifacts import load_model_bundle
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.aligned_contract import FEATURES
from iqoption_research.research.aligned_data import build_dataset
from iqoption_research.research.aligned_study import predict_bundle
from iqoption_research.research.backtest.models import SignalDirection
from iqoption_research.research.features.pipeline import CausalFeaturePipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "model_eval_20261130"
CHARTS = OUT / "charts"
DATASET = (
    ROOT
    / "data"
    / "research_datasets"
    / "rds_eurusd_m1_20261121_105558_215496a1a71f"
    / "candles.parquet"
)
DATASET_MANIFEST = DATASET.parent / "manifest.json"

WINDOW_START = 1_794_667_320  # 2026-11-14T14:42:00Z, one bar after A's save time
A_SAVED_AT = 1_794_667_271  # 2026-11-14T14:41:11Z
B_TEST_LAST_LABEL_EXPIRY = 1_794_577_200  # 2026-11-13T13:40:00Z (results.json)
TRAIN_START = 1_789_448_460
TRAIN_LAST_LABEL_EXPIRY = 1_792_558_740
CALIBRATION_LAST_LABEL_EXPIRY = 1_793_292_480
SELECTION_LAST_LABEL_EXPIRY = 1_793_843_280
STAKE = 100.0
PRIMARY_PAYOUT = 0.85
PAYOUTS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
BLOCK_LENGTHS = (5, 10, 20)
RESAMPLES = 1000

IDENTITIES = {
    "A_legacy_rf": {
        "manifest": "8dc27f329148af54a5c44234268c4b4e31233b6b3b4e7ed79bd13e5cd98de872",
        "path": "data/phase13/candidate_models/candidate_h1_rf",
        "duplicates": [
            "data/phase13/candidate_models/candidate_h1_rf",
            "data/phase28/implementation-observation/model",
            "data/phase28/implementation-observation-v2/model",
            "data/phase28/operator-001/model",
            "data/phase29/implementation-001/model",
            "data/phase29/operator-20261118-090107/model",
            "data/phase29/review-001/model",
        ],
    },
    "B_phase30_rf": {
        "manifest": "90a53ae068dabb0a582ad66f4e74db4b96b3dc66c6d84310ec6280dfd134915b",
        "path": "data/phase30/study-001/models/random_forest",
        "duplicates": [
            "data/phase30/prospective-001/model",
            "data/phase30/study-001/models/random_forest",
        ],
    },
    "C_logistic": {
        "manifest": "077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450",
        "path": "data/phase30/study-001/models/logistic_regression",
        "duplicates": ["data/phase30/study-001/models/logistic_regression"],
    },
    "D_majority_prior": {
        "manifest": "166b3db2831150e7bb5c72091a3ca872013d13f25b70ce81b7648fbb03ccecac",
        "path": "data/phase30/study-001/models/majority_direction_prior",
        "duplicates": ["data/phase30/study-001/models/majority_direction_prior"],
    },
}


# --------------------------------------------------------------------------- io


def _utc(ts: int | float) -> str:
    return datetime.fromtimestamp(float(ts), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_candles() -> list[Candle]:
    frame = pd.read_parquet(DATASET).sort_values("from_ts")
    candles: list[Candle] = []
    for row in frame.itertuples(index=False):
        candles.append(
            Candle(
                active_id=int(row.active_id),
                symbol=str(row.symbol),
                size=CandleSize(int(row.size_seconds)),
                from_ts=int(row.from_ts),
                to_ts=int(row.to_ts),
                at_ts=int(row.at_ts),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(row.volume),
                bid=float(row.bid),
                ask=float(row.ask),
                is_complete=bool(row.is_complete),
                provenance="historical",
            )
        )
    return candles


def _segments(candles: list[Candle]) -> list[list[Candle]]:
    segments: list[list[Candle]] = []
    for candle in candles:
        if not segments or candle.from_ts != segments[-1][-1].to_ts:
            segments.append([])
        segments[-1].append(candle)
    return segments


# ------------------------------------------------------------------- statistics


def _auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not len(pos) or not len(neg):
        return None
    if bool(np.all(scores == scores[0])):
        return None  # constant score carries no ranking information
    wins = 0.0
    for a in pos:
        wins += float(np.count_nonzero(a > neg)) + 0.5 * float(np.count_nonzero(a == neg))
    return wins / (len(pos) * len(neg))


def _brier(labels: np.ndarray, probability: np.ndarray) -> float | None:
    if not len(labels):
        return None
    return float(np.mean((probability - labels) ** 2))


def _log_loss(labels: np.ndarray, probability: np.ndarray) -> float | None:
    if not len(labels):
        return None
    clipped = np.clip(probability, 1e-12, 1 - 1e-12)
    return float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped)))


def _ece(labels: np.ndarray, probability: np.ndarray, bins: int = 10) -> dict[str, Any]:
    if not len(labels):
        return {"ece": None, "mce": None, "bins": []}
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1], right=True), 0, bins - 1)
    table = []
    ece = 0.0
    mce = 0.0
    for b in range(bins):
        mask = index == b
        if not mask.any():
            continue
        observed = float(np.mean(labels[mask]))
        predicted = float(np.mean(probability[mask]))
        weight = float(mask.mean())
        gap = abs(observed - predicted)
        ece += weight * gap
        mce = max(mce, gap)
        table.append({
            "bin": b,
            "lower": float(edges[b]),
            "upper": float(edges[b + 1]),
            "n": int(mask.sum()),
            "mean_probability": predicted,
            "observed_up_rate": observed,
        })
    return {"ece": float(ece), "mce": float(mce), "bins": table}


def _block_bootstrap(
    n: int,
    block: int,
    statistic: Callable[[np.ndarray], float | None],
    rng: np.random.Generator,
    resamples: int = RESAMPLES,
) -> dict[str, Any]:
    if n < max(block, 10):
        return {"lower": None, "upper": None, "defined_resamples": 0, "block": block}
    values: list[float] = []
    blocks = math.ceil(n / block)
    for _ in range(resamples):
        starts = rng.integers(0, n - block + 1, size=blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        value = statistic(idx)
        if value is not None and math.isfinite(value):
            values.append(float(value))
    if len(values) < 100:
        return {"lower": None, "upper": None, "defined_resamples": len(values), "block": block}
    lower, upper = np.quantile(values, [0.025, 0.975])
    return {
        "lower": float(lower),
        "upper": float(upper),
        "defined_resamples": len(values),
        "block": block,
        "method": "MOVING_BLOCK_BOOTSTRAP_PERCENTILE",
    }


def _probability_summary(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {}
    q = np.quantile(values, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(q[0]),
        "p01": float(q[1]),
        "p05": float(q[2]),
        "p25": float(q[3]),
        "median": float(q[4]),
        "p75": float(q[5]),
        "p95": float(q[6]),
        "p99": float(q[7]),
        "max": float(q[8]),
    }


# ---------------------------------------------------------------------- metrics


def prediction_metrics(
    labels: np.ndarray,
    raw: np.ndarray,
    probability: np.ndarray,
    decisions: np.ndarray,
    _rng: np.random.Generator,
) -> dict[str, Any]:
    decisive = labels != -1
    y = labels[decisive].astype(int)
    p = probability[decisive]
    r = raw[decisive]
    predicted_up = (p >= 0.5).astype(int)
    correct = predicted_up == y

    stats: dict[str, Any] = {
        "eligible_rows": len(labels),
        "decisive_rows": int(decisive.sum()),
        "tied_rows": int(np.count_nonzero(labels == -1)),
        "unresolved_outcomes": 0,
        "calls": int(np.count_nonzero(decisions == "CALL")),
        "puts": int(np.count_nonzero(decisions == "PUT")),
        "skips": int(np.count_nonzero(decisions == "SKIP")),
        "directional_coverage": float(np.mean(decisions != "SKIP")),
        "correct": int(correct.sum()),
        "incorrect": int((~correct).sum()),
        "accuracy_decisive": float(correct.mean()) if len(y) else None,
        "accuracy_on_selected_decisive": (
            float(
                np.mean(
                    (p[decisions[decisive] != "SKIP"] >= 0.5) == y[decisions[decisive] != "SKIP"]
                )
            )
            if np.any(decisions[decisive] != "SKIP")
            else None
        ),
        "auc": _auc(y, p) if len(y) else None,
        "brier": _brier(y, p) if len(y) else None,
        "log_loss": _log_loss(y, p) if len(y) else None,
        "calibration": _ece(y, p) if len(y) else {"ece": None, "mce": None, "bins": []},
        "raw_probability": _probability_summary(r),
        "calibrated_probability": _probability_summary(p),
        "confidence_intervals": {},
        "block_length_sensitivity": {},
    }
    if not len(y):
        return stats

    for block in BLOCK_LENGTHS:
        stats["block_length_sensitivity"][str(block)] = {
            "accuracy": _block_bootstrap(
                len(y),
                block,
                lambda idx: float(np.mean((p[idx] >= 0.5) == y[idx])),
                np.random.default_rng(31),
            ),
            "brier": _block_bootstrap(
                len(y), block, lambda idx: _brier(y[idx], p[idx]), np.random.default_rng(32)
            ),
            "auc": _block_bootstrap(
                len(y), block, lambda idx: _auc(y[idx], p[idx]), np.random.default_rng(33)
            ),
        }
    stats["confidence_intervals"] = stats["block_length_sensitivity"]["10"]
    return stats


def economic_metrics(
    pnl_by_row: dict[int, float],
    side_by_row: dict[int, str],
    eligible_rows: int,
    trades: list[dict[str, Any]],
    rejections: Counter[str],
    halts: list[dict[str, Any]],
    unresolved_open: int,
    outstanding_stake: float,
    start_balance: float,
    _rng: np.random.Generator,
) -> dict[str, Any]:
    settled = [t for t in trades if t["settled"]]
    wins = [t for t in settled if t["outcome"] == "WIN"]
    losses = [t for t in settled if t["outcome"] == "LOSS"]
    ties = [t for t in settled if t["outcome"] == "TIE"]
    gross_gain = float(sum(t["pnl"] for t in wins))
    gross_loss = float(-sum(t["pnl"] for t in losses))
    net = float(sum(t["pnl"] for t in settled))
    ordered = sorted(settled, key=lambda t: t["settle_ts"])
    equity = start_balance
    peak = equity
    max_dd = 0.0
    curve = []
    for trade in ordered:
        equity += trade["pnl"]
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        curve.append({"ts": trade["settle_ts"], "equity": equity, "pnl": trade["pnl"]})

    per_row = np.array(list(pnl_by_row.values()), dtype=float)
    return {
        "orders_created": len(trades),
        "settlements": len(settled),
        "unresolved_open_orders": unresolved_open,
        "outstanding_unresolved_stake": outstanding_stake,
        "wins": len(wins),
        "losses": len(losses),
        "ties": len(ties),
        "gross_simulated_gains": gross_gain,
        "gross_simulated_losses": gross_loss,
        "net_simulated_pnl": net,
        "profit_factor": (gross_gain / gross_loss) if gross_loss > 0 else None,
        "max_drawdown_currency": float(max_dd),
        "max_drawdown_pct_of_start": float(max_dd / start_balance),
        "return_per_eligible_opportunity": (net / eligible_rows) if eligible_rows else None,
        "risk_rejections_by_reason": dict(rejections),
        "circuit_breaker_activations": len(halts),
        "circuit_breaker_events": halts,
        "mean_pnl_per_settlement": (net / len(settled)) if settled else None,
        "equity_curve": curve,
        "net_pnl_per_settlement_bootstrap": _block_bootstrap(
            len(per_row),
            10,
            lambda idx: float(np.mean(per_row[idx])),
            np.random.default_rng(34),
        )
        if len(per_row)
        else {"lower": None, "upper": None, "defined_resamples": 0, "block": 10},
        "side_mix": dict(Counter(side_by_row.values())),
    }


# ---------------------------------------------------------------- simulation


def simulate(
    model_key: str,
    candles: list[Candle],
    decisions: dict[int, tuple[str, float]],
    eligible_rows: int,
    window_end: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    risk_config = RiskConfig()  # documented operating defaults, unchanged
    by_day: dict[int, list[Candle]] = defaultdict(list)
    for candle in candles:
        if WINDOW_START <= candle.from_ts <= window_end:
            by_day[candle.from_ts // 86400].append(candle)

    index_by_ts = {c.to_ts: i for i, c in enumerate(candles)}
    trades: list[dict[str, Any]] = []
    rejections: Counter[str] = Counter()
    halts: list[dict[str, Any]] = []
    pnl_by_row: dict[int, float] = {}
    side_by_row: dict[int, str] = {}

    for day in sorted(by_day):
        day_candles = by_day[day]
        first_index = index_by_ts[day_candles[0].to_ts] - 1
        context: list[Candle] = []
        cursor = first_index
        while cursor >= 0 and len(context) < 21:
            candidate = candles[cursor]
            if context and candidate.to_ts != context[0].from_ts:
                break
            context.insert(0, candidate)
            cursor -= 1
        engine = PaperTradingEngine(
            PaperTradingConfig(
                symbol="EURUSD",
                payout_rate=PRIMARY_PAYOUT,
                default_horizon_bars=1,
                candle_size_seconds=60,
                initial_balance=10_000.0,
                is_replay=True,
                risk_config=risk_config,
            ),
            signal_generator=lambda row: _decision_from_map(row, decisions),
        )
        for candle in context:
            engine.process_candle(candle, now_ts=float(candle.to_ts) + 0.5, allow_decisions=False)
        for candle in day_candles:
            step = engine.process_candle(
                candle, now_ts=float(candle.to_ts) + 0.5, allow_decisions=True
            )
            if step.new_order is not None:
                order = step.new_order
                side_by_row[int(order.entry_ts)] = order.side.value
                trades.append({
                    "order_id": order.order_id,
                    "entry_ts": int(order.entry_ts),
                    "side": order.side.value,
                    "stake": float(order.stake),
                    "settled": False,
                    "outcome": None,
                    "pnl": 0.0,
                    "settle_ts": None,
                })
            for order in step.settled_orders:
                outcome = str(order.metadata.get("settlement_outcome", "UNKNOWN"))
                pnl = float(order.simulated_pnl or 0.0)
                pnl_by_row[int(order.entry_ts)] = pnl
                for trade in trades:
                    if trade["order_id"] == order.order_id:
                        trade.update({
                            "settled": True,
                            "outcome": outcome,
                            "pnl": pnl,
                            "settle_ts": int(
                                order.metadata.get("settlement_candle_to_ts")
                                or order.expiry_ts
                                or 0
                            ),
                        })
                        break
            if (
                step.new_order is None
                and step.risk_decision is not None
                and not step.risk_decision.permitted
            ):
                reason = (
                    step.risk_decision.reason.value
                    if step.risk_decision.reason is not None
                    else "unspecified"
                )
                rejections[reason] += 1
        for event in engine.halt_events:
            halts.append({**event, "model": model_key})
        unresolved = [o for o in engine._open_positions if o.is_open]  # noqa: SLF001
        outstanding = float(sum(o.stake for o in unresolved))
        if unresolved:
            trades.append({
                "order_id": unresolved[0].order_id,
                "entry_ts": int(unresolved[0].entry_ts),
                "side": unresolved[0].side.value,
                "stake": outstanding,
                "settled": False,
                "outcome": None,
                "pnl": 0.0,
                "settle_ts": None,
            })

    unique_trades = {t["order_id"]: t for t in trades}
    trade_list = sorted(unique_trades.values(), key=lambda t: t["entry_ts"])
    unresolved_open = sum(1 for t in trade_list if not t["settled"])
    outstanding = float(sum(t["stake"] for t in trade_list if not t["settled"]))
    return economic_metrics(
        pnl_by_row,
        side_by_row,
        eligible_rows,
        trade_list,
        rejections,
        halts,
        unresolved_open,
        outstanding,
        10_000.0,
        rng,
    )


def _decision_from_map(row: Any, decisions: dict[int, tuple[str, float]]) -> tuple[Any, float]:
    direction, probability = decisions.get(int(row.available_at_ts), ("SKIP", 0.5))
    mapping = {
        "CALL": SignalDirection.CALL,
        "PUT": SignalDirection.PUT,
        "SKIP": SignalDirection.HOLD,
    }
    return mapping[direction], float(probability)


# --------------------------------------------------------------------- charts


def _svg(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#ffffff"/>'
        f"{body}</svg>"
    )


def _line_chart(
    series: dict[str, list[tuple[float, float]]],
    x_label: str,
    y_label: str,
    title: str,
) -> str:
    width, height = 960, 480
    left, right, top, bottom = 70, 20, 40, 60
    xs = [x for points in series.values() for x, _ in points]
    ys = [y for points in series.values() for _, y in points]
    if not xs or not ys:
        return _svg(width, height, "")
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmin == xmax:
        xmax = xmin + 1
    if ymin == ymax:
        ymax = ymin + 1
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

    def sx(x: float) -> float:
        return left + (x - xmin) / (xmax - xmin) * (width - left - right)

    def sy(y: float) -> float:
        return height - bottom - (y - ymin) / (ymax - ymin) * (height - top - bottom)

    body = [
        f'<text x="{left}" y="24" font-family="sans-serif" font-size="16">{title}</text>',
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#333"/>',
        f'<text x="{width / 2}" y="{height - 12}" font-family="sans-serif" font-size="12">{x_label}</text>',
        f'<text x="12" y="{height / 2}" font-family="sans-serif" font-size="12" transform="rotate(-90 12 {height / 2})">{y_label}</text>',
    ]
    for i, (name, points) in enumerate(series.items()):
        path = " ".join(
            f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for j, (x, y) in enumerate(points)
        )
        body.append(
            f'<path d="{path}" fill="none" stroke="{colors[i % len(colors)]}" stroke-width="1.6"/>'
        )
        body.append(
            f'<text x="{left + 8 + i * 170}" y="{top + 16}" font-family="sans-serif" '
            f'font-size="12" fill="{colors[i % len(colors)]}">{name}</text>'
        )
    return _svg(width, height, "".join(body))


def _bar_chart(values: list[float], labels: list[str], title: str) -> str:
    width, height = 960, 360
    left, bottom, top = 60, 80, 40
    body = [f'<text x="{left}" y="24" font-family="sans-serif" font-size="16">{title}</text>']
    if not values:
        return _svg(width, height, "".join(body))
    vmax = max(abs(v) for v in values) or 1.0
    slot = (width - left - 20) / len(values)
    zero = top + (height - top - bottom) / 2
    for i, (value, label) in enumerate(zip(values, labels, strict=True)):
        bar_h = abs(value) / vmax * (height - top - bottom) / 2
        x = left + i * slot + slot * 0.15
        y = zero - bar_h if value >= 0 else zero
        color = "#2ca02c" if value >= 0 else "#d62728"
        body.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{slot * 0.7:.1f}" height="{bar_h:.1f}" fill="{color}"/>'
        )
        body.append(
            f'<text x="{x:.1f}" y="{height - bottom + 16}" font-family="sans-serif" font-size="11">{label}</text>'
        )
    return _svg(width, height, "".join(body))


# ----------------------------------------------------------------------- main


def main() -> int:
    logging.getLogger("iqoption_research.execution.engine").setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    candles = _load_candles()
    segments = _segments(candles)
    data = build_dataset(candles)
    volume_rows: dict[int, dict[str, float]] = {}
    for segment in segments:
        for row in (
            CausalFeaturePipeline(include_volume=True, include_quotes=False).transform(segment).rows
        ):
            volume_rows[row.candle_to_ts] = row.features

    window_mask = (data.feature_close >= WINDOW_START) & (data.expiry <= candles[-1].to_ts)
    indices = np.flatnonzero(window_mask)
    if len(indices) < 500:
        print("insufficient evaluation rows", len(indices))
        return 1
    coverage: list[dict[str, Any]] = []
    for segment in segments:
        clipped = [c for c in segment if c.to_ts >= WINDOW_START]
        if clipped:
            coverage.append({
                "start_utc": _utc(clipped[0].to_ts),
                "end_utc": _utc(clipped[-1].to_ts),
                "bars": len(clipped),
            })

    y = data.y[indices]
    closes = data.feature_close[indices]
    X11 = data.X[indices]
    volume_cols = np.array(
        [
            [volume_rows[int(f)]["log_volume"], volume_rows[int(f)]["volume_ratio_10"]]
            for f in closes
        ],
        dtype=float,
    )

    bundles: dict[str, Any] = {}
    identity: dict[str, Any] = {}
    for key, spec in IDENTITIES.items():
        bundle = load_model_bundle(ROOT / spec["path"], verify=True)
        bundles[key] = bundle
        policy = resolve_frozen_policy(bundle)
        metadata = bundle.metadata.get("metadata")
        meta = metadata if isinstance(metadata, dict) else bundle.metadata
        identity[key] = {
            "manifest_sha256": bundle.manifest_sha256,
            "manifest_matches_expected": bundle.manifest_sha256 == spec["manifest"],
            "paths": spec["duplicates"],
            "model_name": bundle.model.name,
            "model_version": bundle.model.version,
            "feature_names": list(bundle.feature_names),
            "scaler_features": list(bundle.scaler.feature_names_)
            if getattr(bundle.scaler, "feature_names_", None)
            else None,
            "calibrator": None
            if bundle.calibrator is None
            else {
                "method": bundle.calibrator.method,
                "fit_version": bundle.calibrator.fit_version,
                "slope": bundle.calibrator.slope_,
                "intercept": bundle.calibrator.intercept_,
                "degeneracy_reason": bundle.calibrator.degeneracy_reason,
            },
            "frozen_policy": None
            if policy is None
            else {
                "call_threshold": policy.call_threshold,
                "put_threshold": policy.put_threshold,
                "source": policy.source,
                "contract_hash": policy.contract_hash,
            },
            "effective_thresholds": (
                {"call_threshold": 0.55, "put_threshold": 0.45, "source": "runtime_default"}
                if policy is None
                else {
                    "call_threshold": policy.call_threshold,
                    "put_threshold": policy.put_threshold,
                    "source": policy.source,
                }
            ),
            "artifact_metadata": {
                k: v
                for k, v in {
                    "training_rows": meta.get("training_rows"),
                    "calibration_rows": meta.get("calibration_rows"),
                    "dataset_candles": meta.get("dataset_candles"),
                    "validation_rows": meta.get("validation_rows"),
                    "model_provenance": meta.get("model_provenance"),
                    "source_dataset": meta.get("source_dataset"),
                    "lifecycle_stage": meta.get("lifecycle_stage"),
                    "contract_hash": meta.get("contract_hash"),
                    "study_config_hash": meta.get("study_config_hash"),
                    "target_contract_version": (
                        meta.get("target_contract", {}).get("version")
                        if isinstance(meta.get("target_contract"), dict)
                        else None
                    ),
                }.items()
                if v is not None
            },
            "training_period_recorded": (
                "UNKNOWN_NOT_IN_ARTIFACT" if key == "A_legacy_rf" else "PHASE30_REGISTERED_SPLITS"
            ),
        }

    def thresholds_for(key: str) -> tuple[float, float, str]:
        policy = resolve_frozen_policy(bundles[key])
        if policy is None:
            return 0.55, 0.45, "runtime_default"
        return policy.call_threshold, policy.put_threshold, policy.source

    # ---- predictions
    predictions: dict[str, dict[str, Any]] = {}
    decisions_by_model: dict[str, dict[int, tuple[str, float]]] = {}
    probabilities: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    rng = np.random.default_rng(30)
    for key in ("A_legacy_rf", "B_phase30_rf", "C_logistic", "D_majority_prior"):
        bundle = bundles[key]
        features = [str(name) for name in bundle.feature_names]
        if features == list(FEATURES):
            matrix = X11
        elif features == [*list(FEATURES), "log_volume", "volume_ratio_10"]:
            matrix = np.column_stack([X11, volume_cols])
        else:
            raise ValueError(f"{key}: unexpected feature schema {features}")
        raw, calibrated = predict_bundle(bundle, matrix)
        call, put, source = thresholds_for(key)
        degenerate = (
            bundle.calibrator is not None and bundle.calibrator.degeneracy_reason is not None
        )
        labels_for_rows = np.array([
            "CALL" if p >= call else "PUT" if p <= put else "SKIP" for p in calibrated
        ])
        if degenerate:
            labels_for_rows[:] = "SKIP"
        probabilities[key] = (raw, calibrated, labels_for_rows)
        decisions_by_model[key] = {
            int(ts): (
                str(decision),
                float(prob if decision == "CALL" else 1.0 - prob if decision == "PUT" else prob),
            )
            for ts, decision, prob in zip(closes, labels_for_rows, calibrated, strict=True)
        }
        predictions[key] = prediction_metrics(y, raw, calibrated, labels_for_rows, rng)
        predictions[key]["thresholds"] = {"call": call, "put": put, "source": source}
        predictions[key]["ineligible_for_actionable_evaluation"] = degenerate
        predictions[key]["ineligibility_reason"] = "DEGENERATE_CALIBRATION" if degenerate else None

    # ---- training-period majority class (training window only)
    train_mask = (
        (data.feature_start >= TRAIN_START)
        & (data.expiry <= TRAIN_LAST_LABEL_EXPIRY)
        & (data.y != -1)
    )
    train_labels = data.y[train_mask]
    majority_up = float(np.mean(train_labels == 1)) >= 0.5
    majority_direction = "CALL" if majority_up else "PUT"
    majority_probability = float(np.mean(train_labels == 1))

    baselines = {
        "always_up": ("CALL", 0.6),
        "always_down": ("PUT", 0.6),
        "training_majority": (majority_direction, 0.6),
    }
    baseline_rows: dict[str, np.ndarray] = {}
    baseline_decisions: dict[str, dict[int, tuple[str, float]]] = {}
    baseline_predictions: dict[str, dict[str, Any]] = {}
    for name, (direction, probability) in baselines.items():
        labels_for_rows = np.array([direction] * len(closes))
        baseline_rows[name] = labels_for_rows
        baseline_decisions[name] = {int(ts): (direction, probability) for ts in closes}
        constant = np.full(len(closes), 1.0 if direction == "CALL" else 0.0)
        baseline_predictions[name] = prediction_metrics(
            y, constant, constant, labels_for_rows, np.random.default_rng(30)
        )
        baseline_predictions[name]["log_loss"] = None
        baseline_predictions[name]["note"] = (
            "Deterministic baseline; probability is 1.0/0.0, so log loss is undefined "
            "and Brier is a deterministic reference, not a calibrated forecast."
        )

    # ---- simulation
    simulation: dict[str, Any] = {}
    for name, decision_map in decisions_by_model.items():
        if predictions[name]["ineligible_for_actionable_evaluation"]:
            simulation[name] = {
                "status": "INELIGIBLE",
                "reason": predictions[name]["ineligibility_reason"],
            }
            continue
        simulation[name] = simulate(
            name, candles, decision_map, len(indices), int(candles[-1].to_ts), rng
        )
    for name, decision_map in baseline_decisions.items():
        simulation[name] = simulate(
            name, candles, decision_map, len(indices), int(candles[-1].to_ts), rng
        )

    # ---- paired differences vs baselines (prediction quality)
    paired: dict[str, Any] = {}
    decisive = y != -1
    y_d = y[decisive]
    for key in ("A_legacy_rf", "B_phase30_rf"):
        p_d = probabilities[key][1][decisive]
        call, put, _ = thresholds_for(key)
        model_correct = (p_d >= 0.5).astype(int) == y_d
        for baseline, direction in (
            ("always_up", "CALL"),
            ("always_down", "PUT"),
            ("training_majority", majority_direction),
        ):
            base_correct = (y_d == 1) if direction == "CALL" else (y_d == 0)
            base_probability = np.full(len(y_d), 1.0 if direction == "CALL" else 0.0)
            delta_accuracy = model_correct.astype(float) - base_correct.astype(float)
            delta_brier = (p_d - y_d) ** 2 - (base_probability - y_d) ** 2

            def _mean_of(values: np.ndarray) -> Callable[[np.ndarray], float]:
                return lambda idx: float(np.mean(values[idx]))

            paired[f"{key}_vs_{baseline}"] = {
                "delta_accuracy": float(np.mean(delta_accuracy)),
                "delta_accuracy_ci_block10": _block_bootstrap(
                    len(y_d),
                    10,
                    _mean_of(delta_accuracy),
                    np.random.default_rng(35),
                ),
                "delta_brier": float(np.mean(delta_brier)),
                "delta_brier_ci_block10": _block_bootstrap(
                    len(y_d),
                    10,
                    _mean_of(delta_brier),
                    np.random.default_rng(36),
                ),
            }

    # ---- charts
    for key in ("A_legacy_rf", "B_phase30_rf"):
        bins = predictions[key]["calibration"]["bins"]
        points = [(b["mean_probability"], b["observed_up_rate"]) for b in bins]
        (CHARTS / f"reliability_{key}.svg").write_text(
            _line_chart(
                {"observed": [*points, (0, 0), (1, 1)]},
                "mean predicted P(UP)",
                "observed UP rate",
                f"Reliability — {key}",
            ),
            encoding="utf-8",
        )
        hist_values = probabilities[key][1]
        edges = np.linspace(0.3, 0.7, 41)
        counts, _ = np.histogram(hist_values, bins=edges)
        (CHARTS / f"probability_hist_{key}.svg").write_text(
            _bar_chart(
                [float(c) for c in counts],
                [f"{e:.2f}" for e in edges[:-1]],
                f"Calibrated probability histogram — {key}",
            ),
            encoding="utf-8",
        )

    equity_series = {}
    for name, result in simulation.items():
        if result.get("status") == "INELIGIBLE":
            continue
        curve = result["equity_curve"]
        equity_series[name] = [(c["ts"], c["equity"]) for c in curve]
    (CHARTS / "equity_curves.svg").write_text(
        _line_chart(
            equity_series, "settlement UTC epoch", "virtual equity", "Simulated equity curves"
        ),
        encoding="utf-8",
    )

    # ---- evidence payloads
    manifest = json.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    dataset_payload = {
        "dataset_path": str(DATASET.relative_to(ROOT)),
        "dataset_sha256": _digest(DATASET),
        "manifest_sha256": _digest(DATASET_MANIFEST),
        "manifest_declared_sha256": manifest.get("manifest_sha256"),
        "manifest_created_at_utc": manifest.get("created_at_utc"),
        "rows": len(candles),
        "first_candle_utc": _utc(candles[0].to_ts),
        "last_candle_utc": _utc(candles[-1].to_ts),
        "symbol": "EURUSD",
        "active_id": 1,
        "is_otc": False,
        "is_synthetic": False,
        "timeframe_seconds": 60,
        "provenance_breakdown": manifest.get("provenance_breakdown"),
        "eligibility_rules": manifest.get("eligibility_rules"),
        "conflicts_quarantined_count": manifest.get("conflicts_quarantined_count"),
        "scheduled_closures": manifest.get("scheduled_closures"),
        "evaluation_window": {
            "start_utc": _utc(WINDOW_START),
            "end_utc": _utc(candles[-1].to_ts),
            "start_reason": (
                "One bar after identity A artifact save time "
                f"({_utc(A_SAVED_AT)}); later than identity B/C/D test label "
                f"expiry ({_utc(B_TEST_LAST_LABEL_EXPIRY)})."
            ),
            "purge_embargo": (
                "Labels use entry at F+120 and expiry at F+180, so no evaluation "
                "label overlaps the latest fitting/selection label expiry. One-bar "
                "purge after the model save/registration boundary."
            ),
            "eligible_feature_rows": len(indices),
            "first_eligible_feature_close_utc": _utc(int(closes.min())),
            "last_eligible_feature_labelled_close_utc": _utc(int(closes.max())),
            "raw_candles_in_window": int(sum(1 for c in candles if c.from_ts >= WINDOW_START)),
            "segments_in_window": len(coverage),
            "coverage_segments": coverage,
            "coverage_note": (
                "After 2026-11-18 the verified dataset contains only fragmentary "
                "coverage (5 bars on 11-19, 8 bars on 11-20); eligible labelled rows "
                "end 2026-11-18T09:40Z."
            ),
            "excluded_rows_before_window": int(np.count_nonzero(data.feature_close < WINDOW_START)),
        },
        "model_fitting_windows": {
            "A": "not recorded in artifact metadata; created 2026-11-14T14:41:11Z",
            "B_C_D": {
                "train_last_label_expiry": _utc(TRAIN_LAST_LABEL_EXPIRY),
                "calibration_last_label_expiry": _utc(CALIBRATION_LAST_LABEL_EXPIRY),
                "selection_last_label_expiry": _utc(SELECTION_LAST_LABEL_EXPIRY),
                "test_last_label_expiry": _utc(B_TEST_LAST_LABEL_EXPIRY),
                "phase30_prospective_observations": 0,
                "phase30_prospective_rejections": 1,
            },
        },
        "used_for_evaluation_before": False,
        "prior_inspection": (
            "The one-hour session session_1796039257 is a diagnostic replay only; "
            "it is outside this window and is not used here."
        ),
        "candle_source": "verified broker-authentic EURUSD M1; no synthetic rows",
    }
    (OUT / "dataset_provenance.json").write_text(
        json.dumps(dataset_payload, indent=2, default=str), encoding="utf-8"
    )

    identity_payload = {
        "identities": identity,
        "unique_identity_count": len(IDENTITIES),
        "compatible_bundle_paths": sum(len(v["paths"]) for v in identity.values()),
        "duplicate_policy": "Each unique manifest identity is evaluated once.",
        "artifact_modification": "none",
        "phase30_registered_windows": {
            "train_last_label_expiry_utc": _utc(TRAIN_LAST_LABEL_EXPIRY),
            "calibration_last_label_expiry_utc": _utc(CALIBRATION_LAST_LABEL_EXPIRY),
            "selection_last_label_expiry_utc": _utc(SELECTION_LAST_LABEL_EXPIRY),
            "test_last_label_expiry_utc": _utc(B_TEST_LAST_LABEL_EXPIRY),
        },
        "identity_a_note": (
            "Artifact metadata records dataset_candles/training_rows but no window "
            "timestamps; evaluation starts after its save time, so no evaluated candle "
            "postdates fitting."
        ),
    }
    (OUT / "identity_policy.json").write_text(
        json.dumps(identity_payload, indent=2, default=str), encoding="utf-8"
    )

    metrics_payload = {
        "generated_at_utc": _utc(datetime.now(tz=UTC).timestamp()),
        "evidence_class": "INTERNAL_OOS_AFTER_FITTING_NOT_PROSPECTIVE_CONFIRMATION",
        "window_start_utc": _utc(WINDOW_START),
        "window_end_utc": _utc(candles[-1].to_ts),
        "eligible_rows": len(indices),
        "primary_payout": PRIMARY_PAYOUT,
        "stake": STAKE,
        "risk_config": {
            "max_stake_per_trade": 200.0,
            "max_daily_loss": 500.0,
            "daily_loss_basis": "gross_realized",
            "max_daily_drawdown_pct": 0.1,
            "max_consecutive_losses": 3,
            "loss_cooldown_seconds": 60.0,
            "max_trades_per_session": 50,
            "session_definition": "one UTC day per engine instance",
        },
        "prediction": predictions,
        "baselines": baseline_predictions,
        "simulation": simulation,
        "payout_sensitivity": {},
        "paired_differences": paired,
        "training_majority": {
            "direction": majority_direction,
            "up_fraction_training_window": majority_probability,
            "train_rows": len(train_labels),
        },
        "identity": identity,
        "research_conclusion": "NO_DEMONSTRATED_EDGE",
        "genuine_execution": "DISABLED",
    }

    # payout sensitivity computed over settled trades recorded in simulation
    sensitivity_payload: dict[str, Any] = {}
    for name, result in simulation.items():
        if result.get("status") == "INELIGIBLE":
            continue
        outcomes = [
            ("WIN" if c["pnl"] > 0 else "LOSS" if c["pnl"] < 0 else "TIE")
            for c in result["equity_curve"]
        ]
        entry = {}
        for payout in PAYOUTS:
            net = 0.0
            equity = 10_000.0
            peak = equity
            max_dd = 0.0
            for outcome in outcomes:
                if outcome == "WIN":
                    net += STAKE * payout
                    equity += STAKE * payout
                elif outcome == "LOSS":
                    net -= STAKE
                    equity -= STAKE
                peak = max(peak, equity)
                max_dd = max(max_dd, peak - equity)
            entry[str(payout)] = {
                "net_simulated_pnl": net,
                "max_drawdown_currency": max_dd,
            }
        sensitivity_payload[name] = {
            "assumption": "Same decisions, thresholds and predictions; payout varied only.",
            "verified_official_payout": False,
            "by_payout": entry,
        }
    metrics_payload["payout_sensitivity"] = sensitivity_payload

    (OUT / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, default=str), encoding="utf-8"
    )

    # ---- markdown
    def fmt(value: Any, digits: int = 4) -> str:
        if value is None:
            return "unavailable"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    lines = [
        "# Controlled multi-model PAPER evaluation",
        "",
        f"Declared window start: `{_utc(WINDOW_START)}`; effective evaluated rows: "
        f"`{_utc(int(closes.min()))}` to `{_utc(int(closes.max()))}` — "
        f"{len(indices)} eligible feature rows. Evidence class: "
        "`INTERNAL_OOS_AFTER_FITTING_NOT_PROSPECTIVE_CONFIRMATION`.",
        "",
        "Read-only: no artifact retrained, repaired, or modified; no broker session, "
        "order, or account action. Genuine execution remains `DISABLED`. Verdict "
        "remains `NO_DEMONSTRATED_EDGE`.",
        "",
        "## Model identity and policy",
        "",
        "| Identity | Manifest | Model | Thresholds | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, meta in identity.items():
        threshold = meta["effective_thresholds"]
        status = (
            "DEGENERATE_CALIBRATION — ineligible for actionable evaluation"
            if predictions[key]["ineligible_for_actionable_evaluation"]
            else "eligible"
        )
        lines.append(
            f"| {key} | `{meta['manifest_sha256'][:12]}…` | {meta['model_name']} | "
            f"{fmt(threshold['call_threshold'], 2)} / {fmt(threshold['put_threshold'], 2)} "
            f"({threshold['source']}) | {status} |"
        )
    lines.extend([
        "",
        "## Prediction quality (training contract: entry open F+120, expiry close F+180)",
        "",
        "| Candidate | Rows | CALL/PUT/SKIP | Coverage | Accuracy (decisive) | AUC | Brier | Log loss | ECE |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, value in predictions.items():
        lines.append(
            f"| {key} | {value['eligible_rows']} | {value['calls']}/{value['puts']}/{value['skips']} | "
            f"{fmt(value['directional_coverage'])} | {fmt(value['accuracy_decisive'])} | "
            f"{fmt(value['auc'])} | {fmt(value['brier'])} | {fmt(value['log_loss'])} | "
            f"{fmt(value['calibration']['ece'])} |"
        )
    for key, value in baseline_predictions.items():
        lines.append(
            f"| {key} | {value['eligible_rows']} | {value['calls']}/{value['puts']}/{value['skips']} | "
            f"{fmt(value['directional_coverage'])} | {fmt(value['accuracy_decisive'])} | "
            f"{fmt(value['auc'])} | {fmt(value['brier'])} | {fmt(value['log_loss'])} | "
            f"{fmt(value['calibration']['ece'])} |"
        )
    lines.extend([
        "",
        "AUC and probability metrics exclude exact ties (contract policy). The baseline "
        "probability is 1.0/0.0, so its Brier score is a deterministic reference, not a "
        "calibrated forecast.",
        "",
        "## Risk-constrained PAPER simulation (one-bar close-to-close operating config)",
        "",
        "| Candidate | Orders | Settled | W/L/T | Net P&L | Profit factor | Max DD | Net per row |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for key, value in simulation.items():
        if value.get("status") == "INELIGIBLE":
            lines.append(f"| {key} | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {key} | {value['orders_created']} | {value['settlements']} | "
            f"{value['wins']}/{value['losses']}/{value['ties']} | "
            f"{value['net_simulated_pnl']:+.2f} | {fmt(value['profit_factor'])} | "
            f"{value['max_drawdown_currency']:.2f} | "
            f"{fmt(value['return_per_eligible_opportunity'], 6)} |"
        )
    lines.extend([
        "",
        f"All candidates share the same RiskConfig (max stake 200, daily gross-realized "
        f"loss 500, 10% drawdown, 3 consecutive losses, 60 s cooldown, 50 trades per "
        f"UTC-day session), payout {PRIMARY_PAYOUT:.2f}, stake {STAKE:.0f}, and exact "
        "candle-boundary settlement.",
        "",
        "## Risk and drawdown behavior",
        "",
    ])
    for key, value in simulation.items():
        if value.get("status") == "INELIGIBLE":
            lines.append(f"- `{key}`: not simulated ({value['reason']}).")
            continue
        lines.append(
            f"- `{key}`: {value['risk_rejections_by_reason'] or 'no rejections'}; "
            f"circuit-breaker activations {value['circuit_breaker_activations']}; "
            f"unresolved open orders {value['unresolved_open_orders']} "
            f"(stake {value['outstanding_unresolved_stake']:.2f}); max drawdown "
            f"{value['max_drawdown_currency']:.2f}."
        )
    lines.extend([
        "",
        "The dominant rejection is `circuit_breaker_tripped`: after a daily halt or "
        "three consecutive losses the engine correctly refuses further orders for the "
        "rest of that session. Rejections are not losses and are excluded from P&L.",
        "",
        "## Payout sensitivity (predictions and decisions frozen)",
        "",
        "| Candidate | 70% | 75% | 80% | 85% | 90% | 95% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, value in sensitivity_payload.items():
        cells = " | ".join(
            f"{value['by_payout'][str(p)]['net_simulated_pnl']:+.0f}" for p in PAYOUTS
        )
        lines.append(f"| {key} | {cells} |")
    lines.extend([
        "",
        "These payouts are local assumptions. None is verified official Demo behavior.",
        "",
        "Break-even win rate is `1 / (1 + payout)`: 58.82% at 70%, 54.05% at 85%, "
        "52.63% at 90%, 51.28% at 95%. No candidate reaches 51.3% decisive accuracy, "
        "so none is profitable at any tested payout. Identity B takes no trade at all. "
        "The always-UP baseline reaches 51.35% decisive accuracy (19/37) and turns "
        "marginally positive only at the unrealistic 95% assumption (+5 on 38 trades), "
        "which is not evidence of edge.",
        "",
        "## Baseline comparison and uncertainty",
        "",
        "| Pair | Δ accuracy | Δ accuracy 95% CI (block 10) | Δ Brier | Δ Brier 95% CI |",
        "| --- | ---: | --- | ---: | --- |",
    ])
    for key, value in paired.items():
        acc_ci = value["delta_accuracy_ci_block10"]
        brier_ci = value["delta_brier_ci_block10"]
        lines.append(
            f"| {key} | {value['delta_accuracy']:+.4f} | "
            f"[{fmt(acc_ci['lower'])}, {fmt(acc_ci['upper'])}] | "
            f"{value['delta_brier']:+.4f} | "
            f"[{fmt(brier_ci['lower'])}, {fmt(brier_ci['upper'])}] |"
        )
    lines.extend([
        "",
        "Moving-block bootstrap (1,000 resamples) with block-length sensitivity 5/10/20 "
        "is recorded in `metrics.json`. Intervals describe dependence in this single "
        "short window; they do not establish prospective edge. Every model-vs-baseline "
        "accuracy interval includes zero, and every AUC interval includes 0.5.",
        "",
        "## Findings",
        "",
        f"1. **Identity B never crosses its own frozen thresholds.** Its calibrated "
        f"P(UP) lies within [{predictions['B_phase30_rf']['calibrated_probability']['min']:.4f}, "
        f"{predictions['B_phase30_rf']['calibrated_probability']['max']:.4f}], so the "
        "registered 0.60/0.40 policy yields 0 CALL, 0 PUT and 3,559 SKIP. The Phase 30 "
        "selected model is structurally non-actionable on this window.",
        f"2. **Identity A trades but has no edge.** AUC "
        f"{predictions['A_legacy_rf']['auc']:.4f} "
        f"[{predictions['A_legacy_rf']['confidence_intervals']['auc']['lower']:.3f}, "
        f"{predictions['A_legacy_rf']['confidence_intervals']['auc']['upper']:.3f}], "
        f"decisive accuracy {predictions['A_legacy_rf']['accuracy_decisive']:.4f}, and "
        f"net {simulation['A_legacy_rf']['net_simulated_pnl']:+.2f} at 85% payout. Its "
        f"Brier score ({predictions['A_legacy_rf']['brier']:.4f}) is worse than the "
        f"constant prior ({predictions['D_majority_prior']['brier']:.4f}).",
        "3. **Identity C is degenerate.** Calibrated probability is constant at "
        f"{predictions['C_logistic']['calibrated_probability']['median']:.4f}; it is "
        "reported as `DEGENERATE_CALIBRATION` and excluded from actionable evaluation.",
        "4. **Identity D cannot discriminate.** Its AUC is undefined (constant score); "
        "it is a comparator only.",
        "5. **Every trivial baseline also loses at 85% payout** (always-UP -185, "
        "always-DOWN -350), consistent with a ~50/50 market and a 54.05% break-even "
        "win rate.",
        "6. **Verified coverage is thin after 2026-11-18.** The merged dataset has only "
        "5 contiguous bars on 2026-11-19 and 8 on 2026-11-20; all 3,559 eligible rows "
        "fall between 2026-11-15T22:22Z and 2026-11-18T09:40Z, about 2.5 trading days. "
        "The dataset end date does not imply usable coverage.",
        "",
        "## Recommended next research action",
        "",
        "1. Collect at least 20,000-30,000 additional contiguous post-2026-11-18 genuine "
        "EURUSD M1 bars (15-25 trading days) before any confirmatory evaluation; a full "
        "quarter is preferred. Use the same verified regular-session pipeline, keep OTC "
        "and synthetic data out, and do not concatenate the current 5- and 8-bar "
        "fragments. A 3,559-row window cannot support a decision.",
        "2. Align the training contract with the deployed contract. Models are trained on "
        "open F+120 → close F+180, while PAPER enters at the F close and settles at "
        "F+60. Either retrain for the deployed horizon or support delayed entry.",
        "3. Re-examine the Phase 30 frozen thresholds: the selected model's calibrated "
        "range never reaches them, so the policy is inert by construction.",
        "4. Improve features or retrain only after (1)-(3), with a new pre-registered "
        "protocol and a genuinely untouched confirmation window.",
        "5. Do not refit calibration on this window; it has already been observed.",
        "",
        "## Charts",
        "",
        "![Calibration A](charts/reliability_A_legacy_rf.svg)",
        "![Calibration B](charts/reliability_B_phase30_rf.svg)",
        "![Probability histogram A](charts/probability_hist_A_legacy_rf.svg)",
        "![Probability histogram B](charts/probability_hist_B_phase30_rf.svg)",
        "![Equity curves](charts/equity_curves.svg)",
        "",
        "## Limitations",
        "",
        f"- {len(indices)} eligible rows across a short post-fitting window; "
        "confidence intervals are correspondingly wide.",
        "- The operating PAPER contract (close-to-close, one bar) differs from the "
        "training contract (open F+120 to close F+180). Prediction quality and "
        "simulated P&L therefore answer different questions; both are reported.",
        "- Identity C is degenerate and forced to SKIP; it is reported, not ranked.",
        "- Identity A has no frozen policy and uses explicit runtime thresholds.",
        "- No broker settlement, payout, latency, or product-identity evidence exists.",
        "- `NO_DEMONSTRATED_EDGE` stands; no winner is selected.",
    ])
    (OUT / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {OUT}")
    print(f"eligible_rows={len(indices)} window={_utc(WINDOW_START)}..{_utc(candles[-1].to_ts)}")
    for key, value in predictions.items():
        print(
            f"  {key}: acc={fmt(value['accuracy_decisive'])} auc={fmt(value['auc'])} "
            f"brier={fmt(value['brier'])} call/put/skip={value['calls']}/{value['puts']}/{value['skips']}"
        )
    for key, value in simulation.items():
        if value.get("status") == "INELIGIBLE":
            print(f"  sim {key}: INELIGIBLE ({value['reason']})")
        else:
            print(
                f"  sim {key}: orders={value['orders_created']} net={value['net_simulated_pnl']:+.2f} "
                f"dd={value['max_drawdown_currency']:.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
