"""Offline synchronization and microstructure audit for synchronized live campaigns.

Verifies immutable campaign manifests, synchronizes EURUSD (1) and EURUSD_OP (1861)
strictly on exact broker timestamps (zero interpolation or forward-filling), and
reports descriptive microstructure statistics.

Maintains NO_DEMONSTRATED_EDGE, genuine execution DISABLED, Authority NONE.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_session_df(
    campaign_dir: Path,
    sess_meta: dict[str, Any],
    expected_aid: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    s_dir = Path(str(sess_meta["session_dir"]))
    if not s_dir.is_dir():
        s_dir = campaign_dir / ("eurusd" if expected_aid == 1 else "eurusd_op")
    ckpt_path = s_dir / "checkpoint.json"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint.json in {s_dir}")
    expected_ckpt_sha = sess_meta.get("checkpoint_sha256")
    if expected_ckpt_sha and _sha256_file(ckpt_path) != expected_ckpt_sha:
        raise ValueError(f"Checkpoint SHA-256 mismatch for active_id={expected_aid}")

    chunk_files = list(sess_meta.get("chunk_files", []))
    chunk_shas = dict(sess_meta.get("chunk_sha256s", {}))
    dfs: list[pd.DataFrame] = []
    for cname in chunk_files:
        cpath = s_dir / cname
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing chunk {cname} in {s_dir}")
        if cname in chunk_shas and _sha256_file(cpath) != chunk_shas[cname]:
            raise ValueError(f"Parquet chunk SHA-256 mismatch: {cname}")
        dfs.append(pd.read_parquet(cpath))

    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    seq_ok = True
    aid_ok = True
    dup_at = 0
    missing_intervals: list[dict[str, Any]] = []
    if not df.empty:
        seq = df["sequence_index"].to_numpy(dtype=np.int64)
        seq_ok = bool(np.array_equal(seq, np.arange(1, len(df) + 1)))
        aid_ok = bool(np.all(df["active_id"].to_numpy(dtype=np.int64) == expected_aid))
        dup_at = int(df.duplicated(subset=["broker_at_ts_ns"]).sum())
        at_ns = df["broker_at_ts_ns"].to_numpy(dtype=np.int64)
        diffs_s = np.diff(at_ns) / 1e9
        for idx, d_s in enumerate(diffs_s):
            if d_s > 1.5:
                missing_intervals.append({
                    "from_at_ts_ns": int(at_ns[idx]),
                    "to_at_ts_ns": int(at_ns[idx + 1]),
                    "gap_seconds": round(float(d_s), 3),
                })

    integrity = {
        "active_id": expected_aid,
        "row_count": len(df),
        "expected_persisted_updates": int(sess_meta.get("persisted_updates", len(df))),
        "row_count_matches": len(df) == int(sess_meta.get("persisted_updates", len(df))),
        "sequence_contiguous": seq_ok,
        "active_id_pure": aid_ok,
        "duplicate_broker_at_ts_ns": dup_at,
        "missing_intervals_count": len(missing_intervals),
        "missing_intervals": missing_intervals[:50],
    }
    return df, integrity


def synchronize_live_campaign(campaign_dir: Path) -> dict[str, Any]:
    """Synchronize EURUSD (1) and EURUSD_OP (1861) strictly on exact broker_at_ts_ns."""
    manifest_path = campaign_dir / "campaign_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Campaign manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sessions = manifest.get("sessions", {})
    df_1, int_1 = _load_verified_session_df(campaign_dir, sessions["1"], 1)
    df_1861, int_1861 = _load_verified_session_df(campaign_dir, sessions["1861"], 1861)

    if df_1.empty or df_1861.empty:
        return {
            "campaign_id": manifest["campaign_id"],
            "integrity": {"1": int_1, "1861": int_1861},
            "exact_matches_count": 0,
            "unmatched_eurusd_count": len(df_1),
            "unmatched_eurusd_op_count": len(df_1861),
            "common_observation_coverage_pct": 0.0,
            "arrival_time_diff_ms": None,
            "timestamp_offset_distribution_s": {},
            "note": "Exact broker_at_ts_ns matching only; zero interpolation or forward-fill.",
        }

    merged = pd.merge(
        df_1,
        df_1861,
        on="broker_at_ts_ns",
        how="inner",
        suffixes=("_eurusd", "_eurusd_op"),
    ).sort_values("broker_at_ts_ns")

    ts1_set = set(df_1["broker_at_ts_ns"].to_numpy(dtype=np.int64).tolist())
    ts2_set = set(df_1861["broker_at_ts_ns"].to_numpy(dtype=np.int64).tolist())
    union_n = len(ts1_set | ts2_set)
    exact_n = len(merged)
    cov_pct = (exact_n / union_n * 100.0) if union_n > 0 else 0.0

    arr_diff_ms = (
        merged["local_arrival_mono_ns_eurusd_op"].to_numpy(dtype=np.int64)
        - merged["local_arrival_mono_ns_eurusd"].to_numpy(dtype=np.int64)
    ) / 1e6
    arr_stats = (
        {
            "min": float(np.min(arr_diff_ms)),
            "p5": float(np.percentile(arr_diff_ms, 5)),
            "p25": float(np.percentile(arr_diff_ms, 25)),
            "p50": float(np.percentile(arr_diff_ms, 50)),
            "p75": float(np.percentile(arr_diff_ms, 75)),
            "p95": float(np.percentile(arr_diff_ms, 95)),
            "max": float(np.max(arr_diff_ms)),
            "warning": "Arrival-time differences reflect transport/publication order, NOT market lead/lag.",
        }
        if len(arr_diff_ms) > 0
        else None
    )

    # Timestamp offset distribution relative to minute start for unmatched rows
    unmatched_1 = df_1[~df_1["broker_at_ts_ns"].isin(ts2_set)]
    unmatched_2 = df_1861[~df_1861["broker_at_ts_ns"].isin(ts1_set)]
    off_1 = (
        (unmatched_1["broker_at_ts_ns"] // 1_000_000_000 - unmatched_1["broker_from_ts"])
        .value_counts()
        .head(10)
        .to_dict()
        if not unmatched_1.empty
        else {}
    )
    off_2 = (
        (unmatched_2["broker_at_ts_ns"] // 1_000_000_000 - unmatched_2["broker_from_ts"])
        .value_counts()
        .head(10)
        .to_dict()
        if not unmatched_2.empty
        else {}
    )

    return {
        "campaign_id": manifest["campaign_id"],
        "integrity": {"1": int_1, "1861": int_1861},
        "exact_matches_count": exact_n,
        "unmatched_eurusd_count": len(unmatched_1),
        "unmatched_eurusd_op_count": len(unmatched_2),
        "common_observation_coverage_pct": round(cov_pct, 4),
        "arrival_time_diff_ms": arr_stats,
        "timestamp_offset_distribution_s": {
            "eurusd_unmatched": {str(k): int(v) for k, v in off_1.items()},
            "eurusd_op_unmatched": {str(k): int(v) for k, v in off_2.items()},
        },
        "merged_df": merged,
        "df_eurusd": df_1,
        "df_eurusd_op": df_1861,
        "note": "Exact broker_at_ts_ns matching only; zero interpolation or forward-fill.",
    }


def _instrument_microstructure_stats(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"row_count": 0}
    bid = df["bid"].to_numpy(dtype=np.float64)
    ask = df["ask"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    spread = ask - bid
    mid = 0.5 * (bid + ask)
    same_q = (df["bid"] == df["bid"].shift(1)) & (df["ask"] == df["ask"].shift(1))
    runs: list[int] = []
    cur = 0
    for s in same_q.to_numpy()[1:]:
        if s:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    runs_arr = np.asarray(runs, dtype=np.int64) if runs else np.array([0], dtype=np.int64)

    rets = np.diff(np.log(np.maximum(close, 1e-12)))
    zero_ret_count = int(np.sum(np.abs(rets) <= 1e-12))
    nz_rets = rets[np.abs(rets) > 1e-12]
    rev_rate = (
        float(np.mean(np.sign(nz_rets[1:]) != np.sign(nz_rets[:-1]))) if len(nz_rets) > 1 else None
    )
    return {
        "row_count": len(df),
        "has_original_bid_count": int(df["has_original_bid"].sum()),
        "has_original_ask_count": int(df["has_original_ask"].sum()),
        "genuine_bid_ask_count": int(df["has_genuine_bid_ask"].sum()),
        "zero_spread_count": int(np.sum(np.abs(spread) <= 1e-12)),
        "crossed_spread_count": int(np.sum(spread < -1e-12)),
        "spread_quantiles": {
            "min": float(np.min(spread)),
            "p25": float(np.percentile(spread, 25)),
            "p50": float(np.percentile(spread, 50)),
            "p75": float(np.percentile(spread, 75)),
            "p95": float(np.percentile(spread, 95)),
            "max": float(np.max(spread)),
        },
        "close_equals_midpoint_count": int(np.sum(np.abs(close - mid) <= 1e-12)),
        "quote_change_frequency": float(df["price_changed"].mean()),
        "staleness_runs_seconds": {
            "median": float(np.median(runs_arr)),
            "p90": float(np.percentile(runs_arr, 90)),
            "max": int(np.max(runs_arr)),
        },
        "return_transitions": {
            "total_transitions": len(rets),
            "zero_return_count": zero_ret_count,
            "non_zero_return_count": len(nz_rets),
            "sign_reversal_rate_non_zero": rev_rate,
        },
    }


def audit_synchronized_live_campaign(campaign_dir: Path) -> dict[str, Any]:
    """Produce a descriptive offline microstructure audit for a synchronized live campaign."""
    sync = synchronize_live_campaign(campaign_dir)
    merged = sync.pop("merged_df", pd.DataFrame())
    df_1 = sync.pop("df_eurusd", pd.DataFrame())
    df_1861 = sync.pop("df_eurusd_op", pd.DataFrame())

    per_inst = {
        "EURUSD": _instrument_microstructure_stats(df_1),
        "EURUSD_OP": _instrument_microstructure_stats(df_1861),
    }

    sync_rel: dict[str, Any] = {}
    if not merged.empty:
        c1 = merged["close_eurusd"].to_numpy(dtype=np.float64)
        c2 = merged["close_eurusd_op"].to_numpy(dtype=np.float64)
        mid_diff = c2 - c1
        sp1 = (merged["ask_eurusd"] - merged["bid_eurusd"]).to_numpy(dtype=np.float64)
        sp2 = (merged["ask_eurusd_op"] - merged["bid_eurusd_op"]).to_numpy(dtype=np.float64)
        sp_diff = sp2 - sp1

        r1 = np.diff(np.log(np.maximum(c1, 1e-12)))
        r2 = np.diff(np.log(np.maximum(c2, 1e-12)))
        at_diffs = np.diff(merged["broker_at_ts_ns"].to_numpy(dtype=np.int64)) / 1e9
        step_1s = np.abs(at_diffs - 1.0) <= 0.1
        corr_1s = (
            float(np.corrcoef(r1[step_1s], r2[step_1s])[0, 1])
            if int(np.sum(step_1s)) > 2
            and np.std(r1[step_1s]) > 1e-15
            and np.std(r2[step_1s]) > 1e-15
            else None
        )
        sync_rel = {
            "matched_observations": len(merged),
            "midpoint_diff_op_minus_spot": {
                "mean": float(np.mean(mid_diff)),
                "std": float(np.std(mid_diff)),
                "min": float(np.min(mid_diff)),
                "p5": float(np.percentile(mid_diff, 5)),
                "p50": float(np.percentile(mid_diff, 50)),
                "p95": float(np.percentile(mid_diff, 95)),
                "max": float(np.max(mid_diff)),
                "exact_zero_diff_count": int(np.sum(np.abs(mid_diff) <= 1e-12)),
            },
            "spread_diff_op_minus_spot": {
                "mean": float(np.mean(sp_diff)),
                "p50": float(np.percentile(sp_diff, 50)),
                "p95": float(np.percentile(sp_diff, 95)),
            },
            "contemporaneous_1s_return_corr": corr_1s,
        }

    return {
        **sync,
        "per_instrument": per_inst,
        "synchronized_relationships": sync_rel,
        "execution_authority": "NONE",
        "disposition": "NO_DEMONSTRATED_EDGE",
    }
