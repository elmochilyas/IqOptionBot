"""Milestone 5C Task 2 & 5: Causal intraminute S5 features and exploratory live-quote audit."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from iqoption_research.ml.features_v2 import CausalFeaturePipelineV2
from iqoption_research.models.market import Candle
from iqoption_research.research.high_res_dataset import HighResResearchBundle

S5_LOOKBACK_SECONDS: Final[int] = 300  # 5 minutes = 60 five-second bars
S5_BARS_PER_MINUTE: Final[int] = 12
S5_LOOKBACK_BARS: Final[int] = 60

S5_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "s5_ret_15s",
    "s5_ret_30s",
    "s5_ret_60s",
    "s5_ret_180s",
    "s5_intraminute_dir_agreement",
    "s5_pos_ret_ratio",
    "s5_neg_ret_ratio",
    "s5_realized_vol_60s",
    "s5_realized_vol_300s",
    "s5_path_efficiency_60s",
    "s5_mfe_60s",
    "s5_mae_60s",
    "s5_reversal_freq_60s",
    "s5_mom_accel_60s",
    "s5_early_30s_ret",
    "s5_late_30s_ret",
    "s5_range_expansion_ratio",
    "s5_close_pos_in_range",
    "s5_vol_concentration_hhi",
    "s5_late_vol_share",
)


@dataclass(frozen=True, slots=True)
class HighResFeatureMatrix:
    """Matched Arm A (M1), Arm B (M1+S5), and optional Arm C (Arm B+OP S5) matrices."""

    timestamps: np.ndarray
    feature_available_at_ts: np.ndarray
    arm_a_features: np.ndarray
    arm_a_names: list[str]
    arm_b_features: np.ndarray
    arm_b_names: list[str]
    arm_c_features: np.ndarray | None
    arm_c_names: list[str] | None
    warmup_mask: np.ndarray
    arm_c_warmup_mask: np.ndarray | None


def _compute_single_s5_window_vector(bars_60: Sequence[Candle]) -> list[float] | None:
    """Compute the 20 causal S5 features from 60 contiguous 5s bars ending at F."""
    if len(bars_60) != S5_LOOKBACK_BARS:
        return None
    for k in range(1, S5_LOOKBACK_BARS):
        if bars_60[k].from_ts - bars_60[k - 1].from_ts != 5:
            return None

    closes = [float(b.close) for b in bars_60]
    opens = [float(b.open) for b in bars_60]
    highs = [float(b.high) for b in bars_60]
    lows = [float(b.low) for b in bars_60]
    vols = [max(0.0, float(b.volume)) for b in bars_60]
    if min(closes) <= 0 or min(opens) <= 0:
        return None

    def _log_ret(c_end: float, c_start: float) -> float:
        return math.log(c_end / c_start) if c_end > 0 and c_start > 0 else 0.0

    # 1. S5 returns over predefined windows (15s=3 bars, 30s=6, 60s=12, 180s=36)
    ret_15s = _log_ret(closes[-1], closes[-4])
    ret_30s = _log_ret(closes[-1], closes[-7])
    ret_60s = _log_ret(closes[-1], closes[-13])
    ret_180s = _log_ret(closes[-1], closes[-37])

    # Current minute = last 12 S5 bars
    cur_bars = bars_60[-S5_BARS_PER_MINUTE:]
    cur_rets = [_log_ret(float(b.close), float(b.open)) for b in cur_bars]
    m1_sign = 1 if ret_60s > 1e-12 else (-1 if ret_60s < -1e-12 else 0)

    # 2. Intraminute directional agreement
    if m1_sign == 0:
        dir_agree = 0.0
    else:
        dir_agree = sum(
            1 for r in cur_rets if (1 if r > 1e-12 else (-1 if r < -1e-12 else 0)) == m1_sign
        ) / float(S5_BARS_PER_MINUTE)

    # 3. Positive and negative return proportions
    pos_ratio = sum(1 for r in cur_rets if r > 1e-12) / float(S5_BARS_PER_MINUTE)
    neg_ratio = sum(1 for r in cur_rets if r < -1e-12) / float(S5_BARS_PER_MINUTE)

    # 4. Realized volatility (60s and 300s)
    all_5s_rets = [_log_ret(closes[k], closes[k - 1]) for k in range(1, S5_LOOKBACK_BARS)]
    rv_60s = float(np.std(all_5s_rets[-11:], ddof=0))
    rv_300s = float(np.std(all_5s_rets, ddof=0))

    # 5. Price-path efficiency over current minute
    path_sum = sum(abs(float(b.close) - float(b.open)) for b in cur_bars)
    net_move = abs(float(cur_bars[-1].close) - float(cur_bars[0].open))
    path_eff = (net_move / path_sum) if path_sum > 1e-12 else 0.0

    # 6. Maximum favorable and adverse movement relative to minute open
    m_open = float(cur_bars[0].open)
    m_high = max(float(b.high) for b in cur_bars)
    m_low = min(float(b.low) for b in cur_bars)
    mfe_60s = max(0.0, (m_high - m_open) / m_open)
    mae_60s = max(0.0, (m_open - m_low) / m_open)

    # 7. Reversal frequency across consecutive 5s bars in current minute
    signs = [1 if r > 1e-12 else (-1 if r < -1e-12 else 0) for r in cur_rets]
    flips = sum(
        1
        for i in range(1, len(signs))
        if signs[i] != 0 and signs[i - 1] != 0 and signs[i] != signs[i - 1]
    )
    rev_freq = flips / float(S5_BARS_PER_MINUTE - 1)

    # 8 & 9. Early-minute (first 30s) vs late-minute (last 30s) return & acceleration
    early_30s = _log_ret(float(cur_bars[5].close), float(cur_bars[0].open))
    late_30s = _log_ret(float(cur_bars[11].close), float(cur_bars[6].open))
    mom_accel = late_30s - early_30s

    # 10. Intraminute range expansion vs prior 4 minutes
    cur_range = m_high - m_low
    prior_ranges = [
        max(highs[m * 12 : (m + 1) * 12]) - min(lows[m * 12 : (m + 1) * 12]) for m in range(4)
    ]
    mean_prior_range = sum(prior_ranges) / 4.0
    range_exp = (cur_range / mean_prior_range) if mean_prior_range > 1e-12 else 1.0

    # 11. Close position within minute range
    close_pos = ((float(cur_bars[-1].close) - m_low) / cur_range) if cur_range > 1e-12 else 0.5

    # 12. Tick-volume concentration (HHI) and late-20s volume share
    cur_vols = vols[-S5_BARS_PER_MINUTE:]
    tot_vol = sum(cur_vols)
    if tot_vol > 1e-12:
        shares = [v / tot_vol for v in cur_vols]
        vol_hhi = sum(s * s for s in shares)
        late_vol_share = sum(shares[-4:])
    else:
        vol_hhi = 1.0 / S5_BARS_PER_MINUTE
        late_vol_share = 4.0 / S5_BARS_PER_MINUTE

    return [
        ret_15s,
        ret_30s,
        ret_60s,
        ret_180s,
        dir_agree,
        pos_ratio,
        neg_ratio,
        rv_60s,
        rv_300s,
        path_eff,
        mfe_60s,
        mae_60s,
        rev_freq,
        mom_accel,
        early_30s,
        late_30s,
        range_exp,
        close_pos,
        vol_hhi,
        late_vol_share,
    ]


def _extract_s5_matrix(
    m1_candles: Sequence[Candle],
    s5_candles: Sequence[Candle],
) -> tuple[np.ndarray, np.ndarray]:
    """Build (N_m1, 20) causal S5 matrix and invalid/warmup mask aligned to M1 boundaries."""
    s5_by_ts = {int(c.from_ts): c for c in s5_candles if c.is_complete}
    n = len(m1_candles)
    mat = np.zeros((n, len(S5_FEATURE_NAMES)), dtype=np.float64)
    invalid = np.ones(n, dtype=bool)

    for i, m1 in enumerate(m1_candles):
        decision_f = int(m1.to_ts)
        start_ts = decision_f - S5_LOOKBACK_SECONDS
        bars: list[Candle] = []
        complete = True
        for k in range(S5_LOOKBACK_BARS):
            t_k = start_ts + k * 5
            bar = s5_by_ts.get(t_k)
            if bar is None or int(bar.to_ts) > decision_f:
                complete = False
                break
            bars.append(bar)
        if not complete:
            continue
        vec = _compute_single_s5_window_vector(bars)
        if vec is not None:
            mat[i, :] = vec
            invalid[i] = False
    return mat, invalid


def compute_high_res_features(
    bundle: HighResResearchBundle,
    *,
    base_preset: str = "price_action_volatility_trend_temporal",
) -> HighResFeatureMatrix:
    """Compute matched Arm A (M1), Arm B (M1 + S5), and optional Arm C (Arm B + EURUSD_OP S5)."""
    m1_candles = bundle.m1_candles
    timestamps = np.array([int(c.from_ts) for c in m1_candles], dtype=np.int64)
    available_at = np.array([int(c.to_ts) for c in m1_candles], dtype=np.int64)

    pipe = CausalFeaturePipelineV2(preset_name=base_preset)
    arm_a = pipe.compute_features(m1_candles)
    arm_a_mat = np.asarray(arm_a.features, dtype=np.float64)
    arm_a_names = list(arm_a.feature_names)
    arm_a_warmup = np.asarray(arm_a.warmup_mask, dtype=bool)

    s5_mat, s5_invalid = _extract_s5_matrix(m1_candles, bundle.s5_candles)
    arm_b_mat = np.hstack([arm_a_mat, s5_mat])
    arm_b_names = arm_a_names + list(S5_FEATURE_NAMES)
    warmup_ab = arm_a_warmup | s5_invalid

    arm_c_mat: np.ndarray | None = None
    arm_c_names: list[str] | None = None
    warmup_c: np.ndarray | None = None
    if bundle.aux_op_s5_candles:
        op_mat, op_invalid = _extract_s5_matrix(m1_candles, bundle.aux_op_s5_candles)
        # Include cross-stream 60s return divergence (op_s5_ret_60s - target_s5_ret_60s)
        ret60_idx = S5_FEATURE_NAMES.index("s5_ret_60s")
        div_col = (op_mat[:, ret60_idx] - s5_mat[:, ret60_idx]).reshape(-1, 1)
        arm_c_mat = np.hstack([arm_b_mat, op_mat, div_col])
        arm_c_names = (
            arm_b_names + [f"op_{name}" for name in S5_FEATURE_NAMES] + ["op_s5_spot_ret_diff_60s"]
        )
        warmup_c = warmup_ab | op_invalid

    return HighResFeatureMatrix(
        timestamps=timestamps,
        feature_available_at_ts=available_at,
        arm_a_features=arm_a_mat,
        arm_a_names=arm_a_names,
        arm_b_features=arm_b_mat,
        arm_b_names=arm_b_names,
        arm_c_features=arm_c_mat,
        arm_c_names=arm_c_names,
        warmup_mask=warmup_ab,
        arm_c_warmup_mask=warmup_c,
    )


def compute_live_quote_audit_features(
    live_rows: Sequence[Mapping[str, Any]],
    *,
    max_inter_arrival_gap_seconds: float = 15.0,
) -> dict[str, Any]:
    """Compute causal exploratory quote-audit metrics per M1 bucket without bridging outages.

    Distinguishes authentic zero-spread quotes (has_original_bid & has_original_ask with ask==bid)
    from absent/fallback fields. Never claims complete tick coverage or execution-price parity.
    """
    buckets: dict[int, list[Mapping[str, Any]]] = {}
    for row in live_rows:
        f_ts = int(row["broker_from_ts"])
        buckets.setdefault(f_ts, []).append(row)

    per_minute: list[dict[str, Any]] = []
    for f_ts in sorted(buckets):
        rows = sorted(buckets[f_ts], key=lambda r: int(r["local_arrival_mono_ns"]))
        spreads: list[float] = []
        mids: list[float] = []
        zero_spreads = 0
        absent_quotes = 0
        quote_changes = 0
        price_updates = 0
        outage_gaps = 0
        max_gap_s = 0.0
        prev_ba: tuple[float, float] | None = None
        prev_mid: float | None = None
        prev_mono_ns: int | None = None

        for r in rows:
            mono_ns = int(r["local_arrival_mono_ns"])
            if prev_mono_ns is not None:
                gap_s = (mono_ns - prev_mono_ns) / 1e9
                max_gap_s = max(max_gap_s, gap_s)
                if gap_s >= max_inter_arrival_gap_seconds:
                    outage_gaps += 1
            prev_mono_ns = mono_ns

            has_b = bool(r.get("has_original_bid")) and r.get("bid") is not None
            has_a = bool(r.get("has_original_ask")) and r.get("ask") is not None
            if has_b and has_a:
                b = float(r["bid"])
                a = float(r["ask"])
                sp = a - b
                mid = 0.5 * (b + a)
                spreads.append(sp)
                mids.append(mid)
                if abs(sp) < 1e-12:
                    zero_spreads += 1
                if prev_ba is not None and (
                    abs(b - prev_ba[0]) > 1e-12 or abs(a - prev_ba[1]) > 1e-12
                ):
                    quote_changes += 1
                if prev_mid is not None and abs(mid - prev_mid) > 1e-12:
                    price_updates += 1
                prev_ba = (b, a)
                prev_mid = mid
            else:
                absent_quotes += 1

        n_obs = len(rows)
        per_minute.append({
            "broker_from_ts": f_ts,
            "observation_count": n_obs,
            "original_quote_count": len(spreads),
            "absent_quote_count": absent_quotes,
            "authentic_zero_spread_count": zero_spreads,
            "mean_spread": float(np.mean(spreads)) if spreads else None,
            "std_spread": float(np.std(spreads, ddof=0)) if spreads else None,
            "quote_change_freq": (quote_changes / max(1, len(spreads) - 1))
            if len(spreads) > 1
            else 0.0,
            "midpoint_net_move": (mids[-1] - mids[0]) if len(mids) >= 2 else None,
            "price_update_intensity": (price_updates / 60.0),
            "max_arrival_gap_seconds": round(max_gap_s, 3),
            "contains_recording_outage": outage_gaps > 0,
        })

    return {
        "minute_buckets": len(per_minute),
        "total_observations": len(live_rows),
        "outage_buckets": sum(1 for m in per_minute if m["contains_recording_outage"]),
        "per_minute": per_minute,
        "disclaimer": (
            "Exploratory audit of passive candle-generated updates only; not a complete tick "
            "stream and does not establish execution-price parity."
        ),
    }
