"""Regression tests for the dashboard startup provenance failure.

The real failure was an authentic local collection receipt that the verifier
ignored because the catalog database was empty. These fixtures reproduce the
receipt/parquet/sidecar shape without reading or mutating repository data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from iqoption_research.market_data.collection_engine import (
    PROVENANCE_AUTHENTIC,
    RECEIPT_COMMITTED,
    RECEIPT_SCHEMA_VERSION,
    _compute_raw_payload_sha256,
)
from iqoption_research.market_data.parquet_storage import write_candles_parquet
from iqoption_research.ml.preflight import compute_candle_content_digest
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.research.prospective_eval import (
    PROVENANCE_LOCAL_BROKER_COLLECTION_VERIFIED,
    PROVENANCE_UNVERIFIED,
    ProspectiveEvaluationError,
    load_candles_from_storage,
)

SYMBOL = "EURUSD"
BOUNDARY_TS = 1795200360


def _candles(start_ts: int, count: int, timeframe_seconds: int) -> list[Candle]:
    size = CandleSize(timeframe_seconds)
    candles: list[Candle] = []
    for index in range(count):
        from_ts = start_ts + index * timeframe_seconds
        open_price = round(1.0995 + index * 0.0001, 6)
        close_price = round(open_price + 0.00005, 6)
        candles.append(
            Candle(
                active_id=1,
                symbol=SYMBOL,
                size=size,
                from_ts=from_ts,
                to_ts=from_ts + timeframe_seconds,
                at_ts=from_ts * 1_000_000_000,
                open=open_price,
                high=round(close_price + 0.00002, 6),
                low=round(open_price - 0.00002, 6),
                close=close_price,
                volume=100 + index,
                bid=round(close_price - 0.00001, 6),
                ask=round(close_price + 0.00001, 6),
            )
        )
    return candles


def _write_parquet(repo_root: Path, candles: list[Candle], relative_path: str) -> str:
    staged = write_candles_parquet(
        candles,
        root_dir=repo_root / "_stage" / uuid4().hex,
        source="offline_fixture",
        is_synthetic=False,
        catalog=None,
        on_duplicate="raise",
    )
    target = repo_root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(staged.parquet_path.read_bytes())
    sidecar = staged.parquet_path.with_suffix(".meta.json")
    if sidecar.is_file():
        target.with_suffix(".meta.json").write_bytes(sidecar.read_bytes())
    return staged.sha256_checksum


def _write_receipt(
    repo_root: Path,
    candles: list[Candle],
    *,
    parquet_relative: str,
    parquet_sha: str,
    job_id: str | None = None,
    commit_state: str = RECEIPT_COMMITTED,
    timeframe_seconds: int | None = None,
) -> Path:
    job_id = job_id or f"collect_eurusd_{uuid4().hex[:12]}"
    timeframe = timeframe_seconds or candles[0].size.value
    content_sha = compute_candle_content_digest(candles)
    receipt_id = f"rcpt_{job_id}_{candles[0].from_ts}_{candles[-1].to_ts}_{content_sha[:12]}"
    receipt: dict[str, Any] = {
        "receipt_id": receipt_id,
        "batch_id": receipt_id,
        "job_id": job_id,
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "commit_state": commit_state,
        "source_provenance": PROVENANCE_AUTHENTIC,
        "symbol": SYMBOL,
        "timeframe_seconds": timeframe,
        "from_ts": candles[0].from_ts,
        "to_ts": candles[-1].to_ts,
        "candle_count": len(candles),
        "first_candle_open": candles[0].open,
        "last_candle_close": candles[-1].close,
        "raw_payload_sha256": _compute_raw_payload_sha256(candles),
        "parquet_sha256": parquet_sha,
        "candle_content_sha256": content_sha,
        "parquet_relative_path": parquet_relative,
    }
    receipts_dir = repo_root / "data/collection_receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    path = receipts_dir / f"{receipt_id}.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _repo_with_receipt(tmp_path: Path, **receipt_kwargs: Any) -> tuple[Path, Path, list[Candle]]:
    repo_root = tmp_path.resolve()
    candles = _candles(BOUNDARY_TS - 240, 5, 60)
    parquet_relative = (
        "data/datasets/iqoption/eurusd/60s/year=2026/month=11/"
        "candles_1795181520_1795211460_d4c68f7f7c29.parquet"
    )
    parquet_sha = _write_parquet(repo_root, candles, parquet_relative)
    _write_receipt(
        repo_root,
        candles,
        parquet_relative=parquet_relative,
        parquet_sha=parquet_sha,
        **receipt_kwargs,
    )
    return repo_root, repo_root / parquet_relative, candles


def test_genuine_receipt_verifies_startup_outcome_boundary(tmp_path: Path) -> None:
    repo_root, _parquet_path, candles = _repo_with_receipt(tmp_path)

    result = load_candles_from_storage(
        repo_root / "data/datasets",
        symbol=SYMBOL,
        candle_size_seconds=60,
        target_boundaries={candles[-1].from_ts},
    )

    assert [c.from_ts for c in result.candles] == [BOUNDARY_TS]
    assert result.candle_provenances[BOUNDARY_TS, SYMBOL] == (
        PROVENANCE_LOCAL_BROKER_COLLECTION_VERIFIED
    )
    assert result.candle_sources[BOUNDARY_TS, SYMBOL].startswith("rcpt_")


def test_receipt_checksum_mismatch_fails_closed(tmp_path: Path) -> None:
    repo_root, _parquet_path, candles = _repo_with_receipt(tmp_path)
    # Rewrite the receipt with a checksum that does not bind the Parquet file.
    receipt = next((repo_root / "data/collection_receipts").glob("rcpt_*.json"))
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["parquet_sha256"] = "0" * 64
    receipt.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ProspectiveEvaluationError, match="checksum mismatch"):
        load_candles_from_storage(
            repo_root / "data/datasets",
            symbol=SYMBOL,
            candle_size_seconds=60,
            target_boundaries={candles[-1].from_ts},
        )


def test_non_committed_receipt_fails_closed(tmp_path: Path) -> None:
    repo_root, _parquet_path, candles = _repo_with_receipt(
        tmp_path,
        commit_state="PENDING",
    )

    with pytest.raises(ProspectiveEvaluationError, match="not COMMITTED"):
        load_candles_from_storage(
            repo_root / "data/datasets",
            symbol=SYMBOL,
            candle_size_seconds=60,
            target_boundaries={candles[-1].from_ts},
        )


def test_missing_receipt_stays_unverified(tmp_path: Path) -> None:
    repo_root = tmp_path.resolve()
    candles = _candles(BOUNDARY_TS - 240, 5, 60)
    parquet_relative = "data/datasets/iqoption/eurusd/60s/fixture.parquet"
    _write_parquet(repo_root, candles, parquet_relative)

    result = load_candles_from_storage(
        repo_root / "data/datasets",
        symbol=SYMBOL,
        candle_size_seconds=60,
        target_boundaries={candles[-1].from_ts},
    )

    assert [c.from_ts for c in result.candles] == [BOUNDARY_TS]
    assert result.candle_provenances[BOUNDARY_TS, SYMBOL] == PROVENANCE_UNVERIFIED


def test_other_timeframe_receipt_does_not_block_startup(tmp_path: Path) -> None:
    """Mixed M1/M5 storage must not let an unrelated timeframe receipt block M1."""
    repo_root, parquet_path, candles = _repo_with_receipt(tmp_path)

    m5_candles = _candles(BOUNDARY_TS - 1800, 3, 300)
    m5_relative = "data/datasets/iqoption/eurusd/300s/fixture_m5.parquet"
    m5_sha = _write_parquet(repo_root, m5_candles, m5_relative)
    _write_receipt(
        repo_root,
        m5_candles,
        parquet_relative=m5_relative,
        parquet_sha=m5_sha,
        job_id="collect_eurusd_m5_fixture",
    )
    # A stale M5 receipt that names the M1 Parquet is also skipped rather than
    # treated as a conflicting authentication of M1 candles.
    m1_relative = str(parquet_path.relative_to(repo_root)).replace("\\", "/")
    _write_receipt(
        repo_root,
        m5_candles,
        parquet_relative=m1_relative,
        parquet_sha=m5_sha,
        job_id="collect_eurusd_m5_stale_binding",
        timeframe_seconds=300,
    )

    result = load_candles_from_storage(
        repo_root / "data/datasets",
        symbol=SYMBOL,
        candle_size_seconds=60,
        target_boundaries={candles[-1].from_ts},
    )

    assert [c.from_ts for c in result.candles] == [BOUNDARY_TS]
    assert result.candle_provenances[BOUNDARY_TS, SYMBOL] == (
        PROVENANCE_LOCAL_BROKER_COLLECTION_VERIFIED
    )


def test_repeated_acquisition_preserves_all_receipt_identities(tmp_path: Path) -> None:
    root, parquet, candles = _repo_with_receipt(tmp_path, job_id="collect_a")
    first = next((root / "data/collection_receipts").glob("*.json"))
    data = json.loads(first.read_text())
    second = _write_receipt(
        root,
        candles,
        parquet_relative=data["parquet_relative_path"],
        parquet_sha=data["parquet_sha256"],
        job_id="collect_b",
    )
    before = {p: p.read_bytes() for p in (first, second, parquet)}
    result = load_candles_from_storage(
        root / "data/datasets", symbol=SYMBOL, candle_size_seconds=60
    )
    assert len(result.candles) == len(candles)
    assert result.candle_sources[candles[0].from_ts, SYMBOL] == "|".join(
        sorted([first.stem, second.stem])
    )
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_provenance", "SYNTHETIC_TEST_FIXTURE"),
        ("account_classification", "REAL"),
        ("candle_content_sha256", "f" * 64),
        ("raw_payload_sha256", "f" * 64),
    ],
)
def test_repeated_acquisition_incompatible_evidence_fails_closed(
    tmp_path: Path, field: str, value: str
) -> None:
    root, _, candles = _repo_with_receipt(tmp_path, job_id="collect_a")
    first = next((root / "data/collection_receipts").glob("*.json"))
    data = json.loads(first.read_text())
    second = _write_receipt(
        root,
        candles,
        parquet_relative=data["parquet_relative_path"],
        parquet_sha=data["parquet_sha256"],
        job_id="collect_b",
    )
    payload = json.loads(second.read_text())
    payload[field] = value
    second.write_text(json.dumps(payload))
    with pytest.raises(ProspectiveEvaluationError):
        load_candles_from_storage(root / "data/datasets", symbol=SYMBOL, candle_size_seconds=60)
