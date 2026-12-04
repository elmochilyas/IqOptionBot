"""Causal cross-asset feature engine (Milestone 4, Workstream D).

Builds a small, interpretable set of strictly causal cross-asset features on top
of CausalFeaturePipelineV2 (Arm A) using AlignedMultiAssetBundle (Workstream C).
Accounts for quote orientation (e.g., USDJPY negation), avoids treating
algebraically related pairs (EURUSD, GBPUSD, EURGBP) as independent USD signals,
and enforces strict prefix invariance with no future leakage or gap bridging.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from iqoption_research.ml.features_v2 import CausalFeaturePipelineV2
from iqoption_research.research.multi_asset_dataset import AlignedMultiAssetBundle

DEFAULT_ROLLING_CORR_WINDOW = 20
DEFAULT_VOL_WINDOW = 20
DEFAULT_MOM_WINDOW = 5


def _base_pair_code(symbol: str) -> str:
    sym = symbol.strip().upper().replace("/", "").replace("_", "")
    if sym.endswith("OP") and len(sym) == 8:
        sym = sym[:-2]
    return sym


def usd_orientation_sign(symbol: str) -> float:
    """Return +1.0 for XXXUSD pairs, -1.0 for USDXXX pairs (e.g. USDJPY, USDJPY_OP)."""
    sym = _base_pair_code(symbol)
    if sym.startswith("USD") and not sym.endswith("USD"):
        return -1.0
    return 1.0


@dataclass(slots=True)
class CrossAssetFeatureMatrix:
    """Matched Arm A (EURUSD-only) and Arm B (EURUSD + cross-asset) matrices."""

    timestamps: np.ndarray
    arm_a_features: np.ndarray
    arm_a_names: list[str]
    arm_b_features: np.ndarray
    arm_b_names: list[str]
    cross_feature_names: list[str]
    warmup_mask: np.ndarray  # True where bar is ineligible for either Arm A or Arm B


def compute_cross_asset_features(
    bundle: AlignedMultiAssetBundle,
    *,
    base_preset: str = "price_action_volatility_trend_temporal",
) -> CrossAssetFeatureMatrix:
    """Compute matched causal Arm A and Arm B feature matrices from an aligned bundle."""
    target_candles = bundle.target_candles
    n = len(target_candles)
    tf_sec = int(bundle.manifest.timeframe_seconds)
    timestamps = np.array([int(c.from_ts) for c in target_candles], dtype=np.int64)

    pipe = CausalFeaturePipelineV2(preset_name=base_preset)
    arm_a = pipe.compute_features(target_candles)

    aux_symbols = sorted(bundle.auxiliary_candles_by_ts.keys())
    cross_names: list[str] = []
    for sym in aux_symbols:
        tag = sym.lower()
        cross_names.extend([
            f"x_{tag}_ret_1",
            f"x_{tag}_ret_5",
            f"x_{tag}_corr_20",
            f"x_{tag}_rel_mom_5",
            f"x_{tag}_rel_vol_20",
        ])
    cross_names.extend([
        "x_agg_dir_agreement_1",
        "x_agg_currency_strength_diff",
        "x_agg_triangular_div_1",
        "x_agg_sync_ratio",
    ])

    n_cross = len(cross_names)
    cross_mat = np.zeros((n, n_cross), dtype=np.float64)
    cross_invalid = np.zeros(n, dtype=bool)
    # Require at least DEFAULT_ROLLING_CORR_WINDOW bars of contiguous history
    if n > 0:
        cross_invalid[: min(n, DEFAULT_ROLLING_CORR_WINDOW)] = True

    # Precompute target 1-bar log returns and contiguity
    target_closes = np.array([float(c.close) for c in target_candles], dtype=np.float64)
    target_ret_1 = np.zeros(n, dtype=np.float64)
    target_contig = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if int(timestamps[i] - timestamps[i - 1]) == tf_sec and target_closes[i - 1] > 0:
            target_ret_1[i] = math.log(target_closes[i] / target_closes[i - 1])
            target_contig[i] = True

    # Precompute auxiliary aligned closes, 1-bar USD-normalized log returns, and contiguity
    aux_ret_1: dict[str, np.ndarray] = {}
    aux_contig: dict[str, np.ndarray] = {}
    for sym in aux_symbols:
        ts_map = bundle.auxiliary_candles_by_ts[sym]
        sign = usd_orientation_sign(sym)
        r1 = np.zeros(n, dtype=np.float64)
        ctg = np.zeros(n, dtype=bool)
        for i in range(1, n):
            ts_cur = int(timestamps[i])
            ts_prev = int(timestamps[i - 1])
            if (ts_cur - ts_prev) != tf_sec:
                continue
            c_cur = ts_map.get(ts_cur)
            c_prev = ts_map.get(ts_prev)
            if c_cur is not None and c_prev is not None and c_prev.close > 0 and c_cur.close > 0:
                r1[i] = sign * math.log(float(c_cur.close) / float(c_prev.close))
                ctg[i] = True
        aux_ret_1[sym] = r1
        aux_contig[sym] = ctg

    usd_factor_syms = [s for s in aux_symbols if "USD" in _base_pair_code(s)]
    gbpusd_sym = next((s for s in aux_symbols if _base_pair_code(s) == "GBPUSD"), None)
    eurgbp_sym = next((s for s in aux_symbols if _base_pair_code(s) == "EURGBP"), None)
    has_gbpusd = gbpusd_sym is not None
    has_eurgbp = eurgbp_sym is not None

    for i in range(DEFAULT_ROLLING_CORR_WINDOW, n):
        if not bool(bundle.common_mask[i]):
            cross_invalid[i] = True
            continue
        # Require contiguous target history over the rolling window
        if not bool(np.all(target_contig[i - DEFAULT_ROLLING_CORR_WINDOW + 1 : i + 1])):
            cross_invalid[i] = True
            continue

        t_win = target_ret_1[i - DEFAULT_ROLLING_CORR_WINDOW + 1 : i + 1]
        t_std = float(np.std(t_win))
        t_ret5 = float(np.sum(target_ret_1[i - DEFAULT_MOM_WINDOW + 1 : i + 1]))

        col_idx = 0
        agree_count = 0
        valid_aux_for_agree = 0
        usd_strength_vals: list[float] = []
        sync_valid = 0

        for sym in aux_symbols:
            ctg = aux_contig[sym]
            r_arr = aux_ret_1[sym]
            win_ok = bool(np.all(ctg[i - DEFAULT_ROLLING_CORR_WINDOW + 1 : i + 1]))
            mom5_ok = bool(np.all(ctg[i - DEFAULT_MOM_WINDOW + 1 : i + 1]))
            if not win_ok:
                cross_invalid[i] = True
                col_idx += 5
                continue

            sync_valid += 1
            a_r1 = float(r_arr[i])
            a_ret5 = float(np.sum(r_arr[i - DEFAULT_MOM_WINDOW + 1 : i + 1])) if mom5_ok else 0.0
            a_win = r_arr[i - DEFAULT_ROLLING_CORR_WINDOW + 1 : i + 1]
            a_std = float(np.std(a_win))

            if t_std > 1e-12 and a_std > 1e-12:
                corr = float(np.corrcoef(t_win, a_win)[0, 1])
                if math.isnan(corr):
                    corr = 0.0
            else:
                corr = 0.0

            rel_mom = t_ret5 - a_ret5
            rel_vol = t_std / max(a_std, 1e-8)

            cross_mat[i, col_idx] = a_r1
            cross_mat[i, col_idx + 1] = a_ret5
            cross_mat[i, col_idx + 2] = corr
            cross_mat[i, col_idx + 3] = rel_mom
            cross_mat[i, col_idx + 4] = rel_vol
            col_idx += 5

            t_r1 = float(target_ret_1[i])
            if abs(t_r1) > 1e-12 and abs(a_r1) > 1e-12:
                valid_aux_for_agree += 1
                if (t_r1 > 0 and a_r1 > 0) or (t_r1 < 0 and a_r1 < 0):
                    agree_count += 1
            if sym in usd_factor_syms:
                usd_strength_vals.append(a_ret5)

        # Aggregate features
        dir_agree = (agree_count / valid_aux_for_agree) if valid_aux_for_agree > 0 else 0.5
        usd_strength = float(np.mean(usd_strength_vals)) if usd_strength_vals else 0.0

        tri_div = 0.0
        if (
            has_gbpusd
            and has_eurgbp
            and gbpusd_sym is not None
            and eurgbp_sym is not None
            and not cross_invalid[i]
        ):
            # EURUSD - (EURGBP + GBPUSD) in log-return space (all +1 orientation)
            tri_div = float(target_ret_1[i] - (aux_ret_1[eurgbp_sym][i] + aux_ret_1[gbpusd_sym][i]))

        sync_ratio = sync_valid / len(aux_symbols) if aux_symbols else 0.0

        cross_mat[i, col_idx] = dir_agree
        cross_mat[i, col_idx + 1] = usd_strength
        cross_mat[i, col_idx + 2] = tri_div
        cross_mat[i, col_idx + 3] = sync_ratio

    combined_warmup = arm_a.warmup_mask | cross_invalid | (~bundle.common_mask)
    arm_b_features = np.hstack([arm_a.features, cross_mat])
    arm_b_names = list(arm_a.feature_names) + cross_names

    return CrossAssetFeatureMatrix(
        timestamps=timestamps,
        arm_a_features=arm_a.features,
        arm_a_names=list(arm_a.feature_names),
        arm_b_features=arm_b_features,
        arm_b_names=arm_b_names,
        cross_feature_names=cross_names,
        warmup_mask=combined_warmup,
    )
