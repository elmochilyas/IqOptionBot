"""Causal multi-asset dataset alignment layer (Milestone 4, Workstream C).

Aligns immutable registered snapshots by exact completed-candle UTC timestamp
without interpolation, forward-filling across closures, or bridging missing
target boundaries. Enforces snapshot integrity, instrument identity, and
R1/R2/R3 reservation rules.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np

from iqoption_research.models.market import Candle
from iqoption_research.research.dataset_manager import (
    ResearchDatasetManager,
    ResearchDatasetSnapshot,
)
from iqoption_research.research.reservations import assert_development_snapshot_allowed

DEFAULT_MULTI_ASSET_DIR: Final[Path] = Path("data/multi_asset_datasets")


@dataclass(frozen=True, slots=True)
class AssetAlignmentCoverage:
    """Per-asset alignment & coverage summary against the primary target."""

    symbol: str
    active_id: int
    is_otc: bool
    snapshot_id: str
    snapshot_sha256: str
    total_candles: int
    aligned_matched_candles: int
    missing_on_target_timestamps: int
    coverage_ratio: float
    product_classification: str = "SPOT"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MultiAssetAlignmentManifest:
    """Reproducible manifest for a synchronized multi-asset dataset."""

    aligned_dataset_id: str
    created_at_utc: str
    target_symbol: str
    auxiliary_symbols: tuple[str, ...]
    timeframe_seconds: int
    from_ts: int
    to_ts: int
    target_candle_count: int
    common_eligible_count: int
    missing_boundary_count: int
    asset_coverages: tuple[AssetAlignmentCoverage, ...]
    source_snapshots: dict[str, dict[str, str]]
    manifest_sha256: str
    reservation_enforced: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["auxiliary_symbols"] = list(self.auxiliary_symbols)
        d["asset_coverages"] = [c.to_dict() for c in self.asset_coverages]
        return d


@dataclass(slots=True)
class AlignedMultiAssetBundle:
    """In-memory synchronized multi-asset bundle backed by immutable snapshots."""

    manifest: MultiAssetAlignmentManifest
    target_candles: list[Candle]
    auxiliary_candles_by_ts: dict[str, dict[int, Candle]]
    common_timestamps: list[int]
    common_mask: np.ndarray


def _validate_series_identity(candles: list[Candle], expected_symbol: str) -> tuple[int, bool]:
    """Verify uniform active_id and symbol across a snapshot's candle series."""
    if not candles:
        raise ValueError(f"Snapshot for {expected_symbol} contains zero candles.")
    first_active_id = int(candles[0].active_id)
    is_otc = "OTC" in expected_symbol.upper()
    seen_ts: set[int] = set()
    for idx, c in enumerate(candles):
        if int(c.active_id) != first_active_id:
            raise ValueError(
                f"Instrument mixing in {expected_symbol} at index {idx}: "
                f"expected active_id {first_active_id}, got {c.active_id}"
            )
        if c.symbol.upper() != expected_symbol.upper():
            raise ValueError(f"Symbol mismatch in {expected_symbol} at index {idx}: got {c.symbol}")
        if c.from_ts in seen_ts:
            raise ValueError(f"Duplicate timestamp {c.from_ts} in {expected_symbol}")
        seen_ts.add(c.from_ts)
    return first_active_id, is_otc


def _load_verified_snapshot(
    mgr: ResearchDatasetManager,
    root: Path,
    snapshot_id: str,
    *,
    purpose: str,
) -> ResearchDatasetSnapshot:
    snap = next((s for s in mgr.list_snapshots() if s.manifest.snapshot_id == snapshot_id), None)
    if snap is None:
        raise ValueError(f"Snapshot '{snapshot_id}' not found.")
    if not snap.verify_integrity():
        raise ValueError(f"Snapshot '{snapshot_id}' failed cryptographic integrity verification.")
    assert_development_snapshot_allowed(
        root,
        from_ts=snap.manifest.from_ts,
        to_ts=snap.manifest.to_ts,
        purpose=purpose,
        snapshot_id=snap.manifest.snapshot_id,
    )
    return snap


def build_synchronized_multi_asset_dataset(
    root: Path,
    target_snapshot_id: str,
    auxiliary_snapshot_ids: Sequence[str],
    *,
    purpose: str = "DEVELOPMENT",
    save: bool = True,
    require_regular_market: bool = True,
) -> AlignedMultiAssetBundle:
    """Align a primary target snapshot with auxiliary snapshots on exact completed bars."""
    if not auxiliary_snapshot_ids:
        raise ValueError(
            "At least one auxiliary snapshot ID is required for multi-asset alignment."
        )

    mgr = ResearchDatasetManager(root)
    target_snap = _load_verified_snapshot(mgr, root, target_snapshot_id, purpose=purpose)
    target_symbol = target_snap.manifest.symbol.upper()
    tf_sec = int(target_snap.manifest.candle_size_seconds)

    target_candles = sorted(target_snap.load_candles(), key=lambda c: c.from_ts)
    target_active_id, target_is_otc = _validate_series_identity(target_candles, target_symbol)
    if require_regular_market and target_is_otc:
        raise ValueError(f"Target snapshot '{target_snapshot_id}' is OTC ({target_symbol}).")

    aux_snaps: list[ResearchDatasetSnapshot] = []
    seen_aux_symbols: set[str] = set()
    for aux_id in auxiliary_snapshot_ids:
        snap = _load_verified_snapshot(mgr, root, aux_id, purpose=purpose)
        sym = snap.manifest.symbol.upper()
        if sym == target_symbol:
            raise ValueError(
                f"Auxiliary snapshot '{aux_id}' has the same symbol '{sym}' as target."
            )
        if sym in seen_aux_symbols:
            raise ValueError(f"Duplicate auxiliary symbol '{sym}' in alignment request.")
        if int(snap.manifest.candle_size_seconds) != tf_sec:
            raise ValueError(
                f"Timeframe mismatch for '{aux_id}' ({sym}): "
                f"expected {tf_sec}s, got {snap.manifest.candle_size_seconds}s."
            )
        seen_aux_symbols.add(sym)
        aux_snaps.append(snap)

    aux_candles_by_ts: dict[str, dict[int, Candle]] = {}
    aux_meta: dict[str, tuple[ResearchDatasetSnapshot, int, bool, int]] = {}
    for snap in aux_snaps:
        sym = snap.manifest.symbol.upper()
        candles = sorted(snap.load_candles(), key=lambda c: c.from_ts)
        active_id, is_otc = _validate_series_identity(candles, sym)
        if require_regular_market and is_otc:
            raise ValueError(f"Auxiliary snapshot '{snap.manifest.snapshot_id}' is OTC ({sym}).")
        ts_map: dict[int, Candle] = {}
        for c in candles:
            if c.is_complete and (c.to_ts - c.from_ts) == tf_sec:
                ts_map[int(c.from_ts)] = c
        aux_candles_by_ts[sym] = ts_map
        aux_meta[sym] = (snap, active_id, is_otc, len(candles))

    target_ts = [int(c.from_ts) for c in target_candles]
    n_target = len(target_candles)
    common_mask = np.ones(n_target, dtype=bool)

    for idx, c in enumerate(target_candles):
        if not c.is_complete or (c.to_ts - c.from_ts) != tf_sec:
            common_mask[idx] = False
            continue
        ts = int(c.from_ts)
        for ts_map in aux_candles_by_ts.values():
            if ts not in ts_map:
                common_mask[idx] = False
                break

    common_timestamps = [target_ts[i] for i in range(n_target) if bool(common_mask[i])]
    common_eligible_count = len(common_timestamps)

    coverages: list[AssetAlignmentCoverage] = [
        AssetAlignmentCoverage(
            symbol=target_symbol,
            active_id=target_active_id,
            is_otc=target_is_otc,
            snapshot_id=target_snap.manifest.snapshot_id,
            snapshot_sha256=target_snap.manifest.sha256_checksum,
            total_candles=n_target,
            aligned_matched_candles=n_target,
            missing_on_target_timestamps=0,
            coverage_ratio=1.0 if n_target > 0 else 0.0,
            product_classification="OPTIONS_PRODUCT" if target_symbol.endswith("_OP") else "SPOT",
        )
    ]
    source_snapshots: dict[str, dict[str, str]] = {
        target_symbol: {
            "snapshot_id": target_snap.manifest.snapshot_id,
            "sha256_checksum": target_snap.manifest.sha256_checksum,
        }
    }

    for sym in sorted(aux_candles_by_ts):
        snap, active_id, is_otc, total_c = aux_meta[sym]
        ts_map = aux_candles_by_ts[sym]
        matched = sum(1 for ts in target_ts if ts in ts_map)
        missing = n_target - matched
        coverages.append(
            AssetAlignmentCoverage(
                symbol=sym,
                active_id=active_id,
                is_otc=is_otc,
                snapshot_id=snap.manifest.snapshot_id,
                snapshot_sha256=snap.manifest.sha256_checksum,
                total_candles=total_c,
                aligned_matched_candles=matched,
                missing_on_target_timestamps=missing,
                coverage_ratio=(matched / n_target) if n_target > 0 else 0.0,
                product_classification="OPTIONS_PRODUCT" if sym.endswith("_OP") else "SPOT",
            )
        )
        source_snapshots[sym] = {
            "snapshot_id": snap.manifest.snapshot_id,
            "sha256_checksum": snap.manifest.sha256_checksum,
        }

    aux_syms_tuple = tuple(sorted(aux_candles_by_ts))
    tag = "_".join(s.lower() for s in (target_symbol, *aux_syms_tuple))
    uid = uuid.uuid4().hex[:8]
    now_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    aligned_id = f"ma_{tag}_m{tf_sec // 60}_{now_str}_{uid}"

    payload_for_hash = {
        "target_symbol": target_symbol,
        "auxiliary_symbols": list(aux_syms_tuple),
        "timeframe_seconds": tf_sec,
        "from_ts": int(target_ts[0]),
        "to_ts": int(target_ts[-1]),
        "target_candle_count": n_target,
        "common_eligible_count": common_eligible_count,
        "source_snapshots": source_snapshots,
    }
    manifest_sha = hashlib.sha256(
        json.dumps(payload_for_hash, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest = MultiAssetAlignmentManifest(
        aligned_dataset_id=aligned_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        target_symbol=target_symbol,
        auxiliary_symbols=aux_syms_tuple,
        timeframe_seconds=tf_sec,
        from_ts=int(target_ts[0]),
        to_ts=int(target_ts[-1]),
        target_candle_count=n_target,
        common_eligible_count=common_eligible_count,
        missing_boundary_count=n_target - common_eligible_count,
        asset_coverages=tuple(coverages),
        source_snapshots=source_snapshots,
        manifest_sha256=manifest_sha,
        reservation_enforced=True,
    )

    if save:
        out_dir = root / DEFAULT_MULTI_ASSET_DIR / aligned_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
        )

    return AlignedMultiAssetBundle(
        manifest=manifest,
        target_candles=target_candles,
        auxiliary_candles_by_ts=aux_candles_by_ts,
        common_timestamps=common_timestamps,
        common_mask=common_mask,
    )


def load_synchronized_multi_asset_dataset(
    root: Path,
    aligned_dataset_id: str,
    *,
    purpose: str = "DEVELOPMENT",
) -> AlignedMultiAssetBundle:
    """Reload a saved synchronized multi-asset bundle and re-verify source snapshots."""
    manifest_path = root / DEFAULT_MULTI_ASSET_DIR / aligned_dataset_id / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Aligned multi-asset manifest not found: {manifest_path}")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_sym = str(doc["target_symbol"]).upper()
    sources: dict[str, dict[str, str]] = doc["source_snapshots"]
    target_snap_id = str(sources[target_sym]["snapshot_id"])
    aux_snap_ids = [str(sources[sym]["snapshot_id"]) for sym in doc["auxiliary_symbols"]]
    bundle = build_synchronized_multi_asset_dataset(
        root,
        target_snap_id,
        aux_snap_ids,
        purpose=purpose,
        save=False,
    )
    # Verify source checksums have not drifted
    for sym, info in sources.items():
        actual_sha = bundle.manifest.source_snapshots[sym]["sha256_checksum"]
        if actual_sha != info["sha256_checksum"]:
            raise ValueError(
                f"Source snapshot SHA-256 mismatch for {sym}: "
                f"expected {info['sha256_checksum']}, got {actual_sha}"
            )
    bundle.manifest = replace(
        bundle.manifest,
        aligned_dataset_id=str(doc["aligned_dataset_id"]),
        created_at_utc=str(doc["created_at_utc"]),
    )
    return bundle


def list_synchronized_multi_asset_datasets(root: Path) -> list[MultiAssetAlignmentManifest]:
    """List saved multi-asset alignment manifests."""
    base = root / DEFAULT_MULTI_ASSET_DIR
    if not base.is_dir():
        return []
    out: list[MultiAssetAlignmentManifest] = []
    for sub in sorted(base.iterdir()):
        mp = sub / "manifest.json"
        if not sub.is_dir() or not mp.is_file():
            continue
        try:
            doc = json.loads(mp.read_text(encoding="utf-8"))
            coverages = tuple(AssetAlignmentCoverage(**c) for c in doc.get("asset_coverages", []))
            out.append(
                MultiAssetAlignmentManifest(
                    aligned_dataset_id=str(doc["aligned_dataset_id"]),
                    created_at_utc=str(doc["created_at_utc"]),
                    target_symbol=str(doc["target_symbol"]),
                    auxiliary_symbols=tuple(doc["auxiliary_symbols"]),
                    timeframe_seconds=int(doc["timeframe_seconds"]),
                    from_ts=int(doc["from_ts"]),
                    to_ts=int(doc["to_ts"]),
                    target_candle_count=int(doc["target_candle_count"]),
                    common_eligible_count=int(doc["common_eligible_count"]),
                    missing_boundary_count=int(doc["missing_boundary_count"]),
                    asset_coverages=coverages,
                    source_snapshots=dict(doc["source_snapshots"]),
                    manifest_sha256=str(doc["manifest_sha256"]),
                    reservation_enforced=bool(doc.get("reservation_enforced", True)),
                )
            )
        except Exception as exc:  # noqa: BLE001
            _ = exc
            continue
    return out
