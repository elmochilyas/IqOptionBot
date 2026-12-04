"""Milestone 5C Task 1 & 4: High-resolution S5 research dataset preparation and sufficiency."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pyarrow as pa
import pyarrow.parquet as pq

from iqoption_research.market_data.parquet_storage import (
    CANDLE_ARROW_SCHEMA,
    read_candles_parquet,
)
from iqoption_research.models.market import Candle
from iqoption_research.research.dataset_manager import ResearchDatasetManager
from iqoption_research.research.reservations import (
    R1_END,
    R1_START,
    R2_END,
    R2_START,
    R3_END,
    R3_START,
    UNCOVERED_END,
    UNCOVERED_START,
    assert_development_snapshot_allowed,
)

DEFAULT_HIGH_RES_DATASETS_DIR: Final[Path] = Path("data/high_res_datasets")


def _iso_to_ts(iso_str: str) -> int:
    return int(datetime.fromisoformat(iso_str).timestamp())


@dataclass(frozen=True, slots=True)
class SufficiencyAssessment:
    """Four-tier dataset sufficiency assessment distinguishing correlated S5 rows from M1 decisions."""

    eligible_m1_decisions: int
    distinct_trading_days: int
    s5_candle_count: int
    pipeline_development_ready: bool
    exploratory_evaluation_ready: bool
    statistical_evaluation_ready: bool
    independent_confirmation_ready: bool
    overall_tier: str
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_s5_sufficiency(
    *,
    eligible_m1_decisions: int,
    distinct_trading_days: int,
    s5_candle_count: int,
) -> SufficiencyAssessment:
    """Evaluate readiness tiers without treating correlated S5 bars as independent samples."""
    pipe_ok = eligible_m1_decisions >= 200 and distinct_trading_days >= 1
    expl_ok = eligible_m1_decisions >= 1000 and distinct_trading_days >= 2
    stat_ok = eligible_m1_decisions >= 5000 and distinct_trading_days >= 10
    conf_ok = eligible_m1_decisions >= 10000 and distinct_trading_days >= 15

    if conf_ok:
        tier = "INDEPENDENT_CONFIRMATION_READY"
    elif stat_ok:
        tier = "STATISTICAL_EVALUATION_READY"
    elif expl_ok:
        tier = "EXPLORATORY_EVALUATION_READY"
    elif pipe_ok:
        tier = "PIPELINE_DEVELOPMENT_READY"
    else:
        tier = "INSUFFICIENT_DATA"

    warnings: list[str] = []
    if not stat_ok:
        warnings.append(
            f"Insufficient data for statistical evaluation ({eligible_m1_decisions} M1 decisions "
            f"across {distinct_trading_days} days; need >=5,000 decisions and >=10 days). "
            f"Correlated S5 candles ({s5_candle_count:,}) do not represent independent samples."
        )
    if not expl_ok:
        warnings.append(
            "Dataset is below exploratory evaluation threshold (>=1,000 M1 decisions, >=2 days)."
        )
    return SufficiencyAssessment(
        eligible_m1_decisions=eligible_m1_decisions,
        distinct_trading_days=distinct_trading_days,
        s5_candle_count=s5_candle_count,
        pipeline_development_ready=pipe_ok,
        exploratory_evaluation_ready=expl_ok,
        statistical_evaluation_ready=stat_ok,
        independent_confirmation_ready=conf_ok,
        overall_tier=tier,
        warnings=warnings,
    )


@dataclass(frozen=True, slots=True)
class HighResDatasetManifest:
    """Immutable manifest for a prepared S5 + M1 causal research bundle."""

    dataset_id: str
    created_at_utc: str
    target_symbol: str
    target_active_id: int
    m1_snapshot_id: str
    s5_snapshot_ids: list[str]
    aux_op_s5_snapshot_ids: list[str]
    m1_candle_count: int
    s5_unique_count: int
    s5_duplicate_count: int
    s5_conflict_count: int
    s5_missing_intervals: list[dict[str, Any]]
    complete_m1_s5_groups: int
    incomplete_m1_s5_groups: int
    aux_op_s5_unique_count: int
    distinct_trading_days: int
    reservation_breakdown: dict[str, int]
    sufficiency: dict[str, Any]
    source_fingerprints: dict[str, str]
    manifest_sha256: str
    m1_snapshot_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HighResResearchBundle:
    """Loaded high-resolution dataset ready for causal feature extraction and comparison."""

    manifest: HighResDatasetManifest
    m1_candles: list[Candle]
    s5_candles: list[Candle]
    aux_op_s5_candles: list[Candle]


def _merge_s5_snapshots(
    root: Path,
    snapshot_ids: Sequence[str],
    *,
    expected_symbol: str,
    purpose: str,
) -> tuple[list[Candle], int, int, list[dict[str, Any]], dict[str, str], int]:
    mgr = ResearchDatasetManager(root)
    try:
        snapshots = mgr.list_snapshots(exclude_confirmatory=purpose.upper() == "DEVELOPMENT")
    except TypeError:
        # Preserve compatibility with narrow test doubles and older integrations.
        snapshots = mgr.list_snapshots()
    all_snaps = {s.manifest.snapshot_id: s for s in snapshots}
    by_ts: dict[int, Candle] = {}
    conflicts: set[int] = set()
    dup_count = 0
    fingerprints: dict[str, str] = {}
    expected_aid: int | None = None

    for sid in snapshot_ids:
        if sid not in all_snaps:
            raise KeyError(f"S5 snapshot not found: {sid}")
        snap = all_snaps[sid]
        if snap.manifest.symbol != expected_symbol:
            raise ValueError(
                f"Snapshot {sid} symbol {snap.manifest.symbol!r} != expected {expected_symbol!r}."
            )
        if snap.manifest.candle_size_seconds != 5:
            raise ValueError(
                f"Snapshot {sid} has size {snap.manifest.candle_size_seconds}s, expected 5s."
            )
        if int((snap.manifest.provenance_breakdown or {}).get("EXTENDED_LIVE_COLLECTION", 0)) > 0:
            raise PermissionError(
                f"Snapshot {sid} contains mixed EXTENDED_LIVE_COLLECTION provenance and is excluded."
            )
        if purpose.upper() == "DEVELOPMENT":
            assert_development_snapshot_allowed(
                root,
                from_ts=snap.manifest.from_ts,
                to_ts=snap.manifest.to_ts,
                snapshot_id=sid,
                purpose=purpose,
            )
        snap.verify_integrity()
        fingerprints[sid] = snap.manifest.sha256_checksum
        for c in snap.load_candles():
            if not c.is_complete:
                raise ValueError(
                    f"Incomplete/live candle rejected in historical S5 snapshot {sid}."
                )
            if c.from_ts % 5 != 0 or (c.to_ts - c.from_ts) != 5:
                raise ValueError(f"Invalid S5 boundary in {sid}: from={c.from_ts}, to={c.to_ts}")
            if expected_aid is None:
                expected_aid = int(c.active_id)
            elif int(c.active_id) != expected_aid:
                raise ValueError(f"Mixed active_id in {sid}: {c.active_id} vs {expected_aid}")
            if c.from_ts in by_ts:
                prev = by_ts[c.from_ts]
                if (
                    abs(prev.open - c.open) > 1e-12
                    or abs(prev.high - c.high) > 1e-12
                    or abs(prev.low - c.low) > 1e-12
                    or abs(prev.close - c.close) > 1e-12
                ):
                    conflicts.add(c.from_ts)
                else:
                    dup_count += 1
            else:
                by_ts[c.from_ts] = c

    for ts in conflicts:
        by_ts.pop(ts, None)

    sorted_candles = [by_ts[t] for t in sorted(by_ts)]
    missing_intervals: list[dict[str, Any]] = []
    for i in range(1, len(sorted_candles)):
        diff = sorted_candles[i].from_ts - sorted_candles[i - 1].from_ts
        if diff > 5:
            missing_intervals.append({
                "from_ts": sorted_candles[i - 1].to_ts,
                "to_ts": sorted_candles[i].from_ts,
                "missing_bars": (diff // 5) - 1,
            })
    return (
        sorted_candles,
        dup_count,
        len(conflicts),
        missing_intervals,
        fingerprints,
        expected_aid or (1 if expected_symbol == "EURUSD" else 1861),
    )


def _write_candles_flat(path: Path, candles: Sequence[Candle]) -> None:
    rows = [
        {
            "symbol": c.symbol,
            "active_id": int(c.active_id),
            "is_otc": False,
            "size_seconds": int(c.size),
            "from_ts": int(c.from_ts),
            "to_ts": int(c.to_ts),
            "at_ts": int(c.at_ts),
            "open": float(c.open),
            "high": float(c.high),
            "low": float(c.low),
            "close": float(c.close),
            "volume": round(float(c.volume)),
            "bid": float(c.bid),
            "ask": float(c.ask),
            "is_complete": bool(c.is_complete),
            "original_index": idx,
        }
        for idx, c in enumerate(candles)
    ]
    tbl = pa.Table.from_pylist(rows, schema=CANDLE_ARROW_SCHEMA)
    pq.write_table(tbl, path, compression="zstd")


def prepare_s5_research_dataset(
    root: Path,
    *,
    target_symbol: str,
    m1_snapshot_id: str | None = None,
    m1_snapshot_ids: Sequence[str] | None = None,
    s5_snapshot_ids: Sequence[str],
    aux_op_s5_snapshot_ids: Sequence[str] | None = None,
    purpose: str = "DEVELOPMENT",
) -> HighResResearchBundle:
    """Prepare a verified, leak-free S5 + M1 research dataset without touching source snapshots."""
    if target_symbol not in {"EURUSD", "EURUSD_OP"}:
        raise ValueError(f"Unsupported S5 research target symbol: {target_symbol}")
    if not s5_snapshot_ids:
        raise ValueError("At least one S5 snapshot ID is required.")
    resolved_m1_ids = list(m1_snapshot_ids or ([m1_snapshot_id] if m1_snapshot_id else []))
    if not resolved_m1_ids:
        raise ValueError("At least one M1 snapshot ID is required.")

    mgr = ResearchDatasetManager(root)
    try:
        snapshots = mgr.list_snapshots(exclude_confirmatory=purpose.upper() == "DEVELOPMENT")
    except TypeError:
        snapshots = mgr.list_snapshots()
    all_snaps = {s.manifest.snapshot_id: s for s in snapshots}
    m1_by_ts: dict[int, Candle] = {}
    fingerprints: dict[str, str] = {}
    for m1_id in resolved_m1_ids:
        if m1_id not in all_snaps:
            raise KeyError(f"M1 snapshot not found: {m1_id}")
        m1_snap = all_snaps[m1_id]
        if m1_snap.manifest.symbol != target_symbol or m1_snap.manifest.candle_size_seconds != 60:
            raise ValueError(f"M1 snapshot {m1_id} must match symbol={target_symbol} and size=60s.")
        if (
            int((m1_snap.manifest.provenance_breakdown or {}).get("EXTENDED_LIVE_COLLECTION", 0))
            > 0
        ):
            raise PermissionError(
                f"M1 snapshot {m1_id} contains mixed EXTENDED_LIVE_COLLECTION provenance and is excluded."
            )
        if purpose.upper() == "DEVELOPMENT":
            assert_development_snapshot_allowed(
                root,
                from_ts=m1_snap.manifest.from_ts,
                to_ts=m1_snap.manifest.to_ts,
                snapshot_id=m1_id,
                purpose=purpose,
            )
        m1_snap.verify_integrity()
        fingerprints[m1_id] = m1_snap.manifest.sha256_checksum
        for c in m1_snap.load_candles():
            if c.is_complete and c.from_ts not in m1_by_ts:
                m1_by_ts[c.from_ts] = c
    m1_all = [m1_by_ts[t] for t in sorted(m1_by_ts)]

    s5_candles, dup_cnt, conf_cnt, missing_ints, s5_fps, target_aid = _merge_s5_snapshots(
        root, s5_snapshot_ids, expected_symbol=target_symbol, purpose=purpose
    )
    fingerprints.update(s5_fps)

    aux_candles: list[Candle] = []
    aux_ids = list(aux_op_s5_snapshot_ids or [])
    if aux_ids:
        if target_symbol != "EURUSD":
            raise ValueError("aux_op_s5_snapshot_ids is only valid when target_symbol is EURUSD.")
        aux_candles, _, _, _, aux_fps, _ = _merge_s5_snapshots(
            root, aux_ids, expected_symbol="EURUSD_OP", purpose=purpose
        )
        fingerprints.update(aux_fps)

    if not s5_candles:
        raise ValueError("No valid S5 candles remaining after integrity/conflict checks.")
    r1_s, r1_e = _iso_to_ts(R1_START), _iso_to_ts(R1_END)
    unc_s, unc_e = _iso_to_ts(UNCOVERED_START), _iso_to_ts(UNCOVERED_END)
    r2_s, r2_e = _iso_to_ts(R2_START), _iso_to_ts(R2_END)
    r3_s, r3_e = _iso_to_ts(R3_START), _iso_to_ts(R3_END)

    s5_min_ts = s5_candles[0].from_ts
    s5_max_ts = s5_candles[-1].to_ts
    m1_in_span = [
        c
        for c in m1_all
        if (s5_min_ts - 3600) <= c.from_ts <= s5_max_ts
        and not (unc_s <= c.from_ts < unc_e)
        and not (r3_s <= c.from_ts <= r3_e)
    ]

    s5_buckets: dict[int, set[int]] = {}
    for c in s5_candles:
        s5_buckets.setdefault((c.from_ts // 60) * 60, set()).add(c.from_ts)
    complete_groups = sum(
        1 for m_ts, ts_set in s5_buckets.items() if all((m_ts + k * 5) in ts_set for k in range(12))
    )
    incomplete_groups = len(s5_buckets) - complete_groups

    res_counts = {"R1": 0, "NOV30_UNCOVERED": 0, "R2": 0, "R3": 0, "OTHER": 0}
    for c in s5_candles:
        t = c.from_ts
        if r1_s <= t < r1_e:
            res_counts["R1"] += 1
        elif unc_s <= t < unc_e:
            res_counts["NOV30_UNCOVERED"] += 1
        elif r2_s <= t <= r2_e:
            res_counts["R2"] += 1
        elif r3_s <= t <= r3_e:
            res_counts["R3"] += 1
        else:
            res_counts["OTHER"] += 1

    if purpose.upper() == "DEVELOPMENT" and res_counts["R3"] > 0:
        raise PermissionError("R3 candles are strictly prohibited in DEVELOPMENT datasets.")

    # Compute actual aligned eligible M1 prediction opportunities (complete 300s S5 lookback + H1 target)
    s5_ts_set = {c.from_ts for c in s5_candles}
    aux_ts_set = {c.from_ts for c in aux_candles} if aux_candles else None
    m1_by_from = {c.from_ts: c for c in m1_in_span}
    aligned_eligible_ts: list[int] = []
    for m1_c in m1_in_span:
        if m1_c.from_ts < s5_min_ts:
            continue
        next_m1 = m1_by_from.get(m1_c.from_ts + 60)
        if next_m1 is None or abs(next_m1.close - m1_c.close) <= 1e-12:
            continue
        decision_f = m1_c.to_ts
        start_5s = decision_f - 300
        if not all((start_5s + k * 5) in s5_ts_set for k in range(60)):
            continue
        if aux_ts_set is not None and not all((start_5s + k * 5) in aux_ts_set for k in range(60)):
            continue
        aligned_eligible_ts.append(m1_c.from_ts)

    days = len({datetime.fromtimestamp(t, UTC).date().isoformat() for t in aligned_eligible_ts})
    suff = assess_s5_sufficiency(
        eligible_m1_decisions=len(aligned_eligible_ts),
        distinct_trading_days=days,
        s5_candle_count=len(s5_candles),
    )

    dataset_id = f"hrds_{target_symbol.lower()}_s5_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    out_dir = root / DEFAULT_HIGH_RES_DATASETS_DIR / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_candles_flat(out_dir / "m1_target.parquet", m1_in_span)
    _write_candles_flat(out_dir / "s5_target.parquet", s5_candles)
    if aux_candles:
        _write_candles_flat(out_dir / "s5_aux_op.parquet", aux_candles)

    primary_m1_id = resolved_m1_ids[0]
    base_manifest: dict[str, Any] = {
        "dataset_id": dataset_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "target_symbol": target_symbol,
        "target_active_id": target_aid,
        "m1_snapshot_id": primary_m1_id,
        "m1_snapshot_ids": resolved_m1_ids,
        "s5_snapshot_ids": list(s5_snapshot_ids),
        "aux_op_s5_snapshot_ids": aux_ids,
        "m1_candle_count": len(m1_in_span),
        "s5_unique_count": len(s5_candles),
        "s5_duplicate_count": dup_cnt,
        "s5_conflict_count": conf_cnt,
        "s5_missing_intervals": missing_ints,
        "complete_m1_s5_groups": complete_groups,
        "incomplete_m1_s5_groups": incomplete_groups,
        "aux_op_s5_unique_count": len(aux_candles),
        "distinct_trading_days": days,
        "reservation_breakdown": res_counts,
        "sufficiency": suff.to_dict(),
        "source_fingerprints": fingerprints,
    }
    digest = hashlib.sha256(json.dumps(base_manifest, sort_keys=True).encode("utf-8")).hexdigest()
    manifest = HighResDatasetManifest(
        dataset_id=dataset_id,
        created_at_utc=str(base_manifest["created_at_utc"]),
        target_symbol=target_symbol,
        target_active_id=target_aid,
        m1_snapshot_id=primary_m1_id,
        m1_snapshot_ids=resolved_m1_ids,
        s5_snapshot_ids=list(s5_snapshot_ids),
        aux_op_s5_snapshot_ids=aux_ids,
        m1_candle_count=len(m1_in_span),
        s5_unique_count=len(s5_candles),
        s5_duplicate_count=dup_cnt,
        s5_conflict_count=conf_cnt,
        s5_missing_intervals=missing_ints,
        complete_m1_s5_groups=complete_groups,
        incomplete_m1_s5_groups=incomplete_groups,
        aux_op_s5_unique_count=len(aux_candles),
        distinct_trading_days=days,
        reservation_breakdown=res_counts,
        sufficiency=suff.to_dict(),
        source_fingerprints=fingerprints,
        manifest_sha256=digest,
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
    )
    return HighResResearchBundle(
        manifest=manifest,
        m1_candles=m1_in_span,
        s5_candles=s5_candles,
        aux_op_s5_candles=aux_candles,
    )


def list_s5_research_datasets(root: Path) -> list[HighResDatasetManifest]:
    base = root / DEFAULT_HIGH_RES_DATASETS_DIR
    if not base.is_dir():
        return []
    out: list[HighResDatasetManifest] = []
    for p in sorted(base.iterdir()):
        mf = p / "manifest.json"
        if mf.is_file():
            data = json.loads(mf.read_text(encoding="utf-8"))
            out.append(HighResDatasetManifest(**data))
    return out


def load_s5_research_dataset(
    root: Path, dataset_id: str, *, purpose: str = "DEVELOPMENT"
) -> HighResResearchBundle:
    ds_dir = root / DEFAULT_HIGH_RES_DATASETS_DIR / dataset_id
    data = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest = HighResDatasetManifest(**data)
    if purpose.upper() == "DEVELOPMENT" and manifest.reservation_breakdown.get("R3", 0) > 0:
        raise PermissionError(f"Dataset {dataset_id} contains protected R3 data.")
    m1_candles = read_candles_parquet(ds_dir / "m1_target.parquet")
    s5_candles = read_candles_parquet(ds_dir / "s5_target.parquet")
    aux_path = ds_dir / "s5_aux_op.parquet"
    aux_candles = read_candles_parquet(aux_path) if aux_path.is_file() else []
    return HighResResearchBundle(
        manifest=manifest,
        m1_candles=m1_candles,
        s5_candles=s5_candles,
        aux_op_s5_candles=aux_candles,
    )
