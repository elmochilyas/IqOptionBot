"""Read-only reproduction of the three historical PAPER settlement mismatches.

Evidence base
-------------
``data/bot_sessions/session_1796039257_journal.jsonl`` and its summary are opened
read-only and never rewritten. All three disputed orders are reconstructed from
the recorded candle closes and the recorded order timestamps.

Two rules are compared
----------------------
* Historical (defective): the contract expired at the *processing wall clock*
  plus 60 s, and the engine settled on the first completed candle whose
  ``to_ts >= expiry_ts``. Because the wall clock is a few hundred milliseconds
  past the candle boundary, that rule skips the intended target candle and
  silently borrows the next one.
* Corrected: a one-bar candle-horizon contract is entered at the decision
  candle close (``signal_to_ts``) and expires at exactly
  ``signal_to_ts + 60``. Settlement requires the candle whose ``to_ts`` equals
  that boundary. A later candle is never substituted.

The corrected column is a *counterfactual* for the historical session. It is
not an actual historical settlement and must not be reported as one.

Run: ``.venv/Scripts/python.exe scripts/reproduce_paper_settlement_timing.py``
Exit code 0 only when every reconstructed historical P&L matches the recorded
P&L and every disputed order is reproduced deterministically.
"""

from __future__ import annotations

import bisect
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SESSION_ID = "session_1796039257"
JOURNAL_PATH = ROOT / "data" / "bot_sessions" / f"{SESSION_ID}_journal.jsonl"
SUMMARY_PATH = ROOT / "data" / "bot_sessions" / f"{SESSION_ID}_summary.json"
REPORT_DIR = ROOT / "reports"
REPORT_STEM = f"paper_settlement_timing_{SESSION_ID}"

STAKE = 100.0
PAYOUT_RATE = 0.85


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _utc(ts: float | int) -> str:
    return datetime.fromtimestamp(float(ts), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pnl(direction: str, entry_price: float, exit_price: float) -> float:
    if exit_price == entry_price:
        return 0.0
    moved_up = exit_price > entry_price
    won = moved_up if direction == "UP" else not moved_up
    return STAKE * PAYOUT_RATE if won else -STAKE


def main() -> int:
    rows = _load_jsonl(JOURNAL_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    closes = {int(row["candle_to_ts"]): float(row["candle_close"]) for row in rows}
    boundaries = sorted(closes)
    trades = {trade["order_id"]: trade for trade in summary["trades"]}

    evidence: list[dict[str, Any]] = []
    inconsistencies: list[str] = []
    disputed: list[dict[str, Any]] = []

    for record in rows:
        order_id = record.get("paper_order_id")
        if not order_id:
            continue
        trade = trades.get(order_id)
        if trade is None:
            inconsistencies.append(f"{order_id}: journal order has no summary trade")
            continue

        direction = str(record["direction"])
        signal_ts = int(record["candle_to_ts"])
        candle_seconds = int(record.get("candle_size_seconds", 60))
        horizon_bars = int(record.get("horizon_bars", 1))
        target_ts = signal_ts + candle_seconds * horizon_bars
        if target_ts not in closes:
            inconsistencies.append(
                f"{order_id}: target candle boundary {target_ts} missing from journal"
            )
            continue

        entry_price = float(trade["entry_price"])
        recorded_pnl = float(trade["simulated_pnl"])

        historical_expiry = float(trade["expiry_ts"])
        index = bisect.bisect_left(boundaries, historical_expiry)
        if index >= len(boundaries):
            inconsistencies.append(f"{order_id}: no candle at/after historical expiry")
            continue
        historical_settlement_ts = boundaries[index]
        historical_close = closes[historical_settlement_ts]
        reconstructed_historical_pnl = _pnl(direction, entry_price, historical_close)
        if reconstructed_historical_pnl != recorded_pnl:
            inconsistencies.append(
                f"{order_id}: reconstructed historical P&L "
                f"{reconstructed_historical_pnl} != recorded {recorded_pnl}"
            )

        target_close = closes[target_ts]
        intended_pnl = _pnl(direction, entry_price, target_close)

        row = {
            "order_id": order_id,
            "direction": direction,
            "signal_candle_utc": _utc(signal_ts),
            "signal_candle_close": float(record["candle_close"]),
            "entry_price": entry_price,
            "entry_ts": float(trade["entry_ts"]),
            "entry_ts_utc": _utc(trade["entry_ts"]),
            "historical_expiry_ts": historical_expiry,
            "historical_expiry_utc": _utc(historical_expiry),
            "target_candle_utc": _utc(target_ts),
            "target_candle_to_ts": target_ts,
            "target_candle_close": target_close,
            "historical_settlement_candle_utc": _utc(historical_settlement_ts),
            "historical_settlement_to_ts": historical_settlement_ts,
            "historical_settlement_close": historical_close,
            "recorded_pnl": recorded_pnl,
            "intended_pnl": intended_pnl,
            "settlement_slipped_one_candle": historical_settlement_ts != target_ts,
        }
        evidence.append(row)
        if intended_pnl != recorded_pnl:
            disputed.append(row)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "session_id": SESSION_ID,
        "evidence_classification": "READ_ONLY_COUNTERFACTUAL_REPRODUCTION",
        "note": (
            "The intended P&L column is what the corrected exact-candle rule would "
            "have produced. It is not an actual historical settlement."
        ),
        "stake": STAKE,
        "payout_rate": PAYOUT_RATE,
        "candle_count": len(rows),
        "orders_settled": len(evidence),
        "disputed_orders": len(disputed),
        "inconsistencies": inconsistencies,
        "orders": evidence,
    }
    (REPORT_DIR / f"{REPORT_STEM}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# PAPER settlement timing reproduction — `{SESSION_ID}`",
        "",
        "Read-only reconstruction. The corrected column is a counterfactual, "
        "not an actual historical settlement.",
        "",
        "| Order | Signal candle | Target candle | Target close | Historical settlement candle | Historical close | Recorded P&L | Intended P&L |",
        "|---|---|---|---:|---|---:|---:|---:|",
    ]
    for row in evidence:
        lines.append(
            "| `{order_id}` | {signal} | {target} | {target_close:.6f} | {hist} | "
            "{hist_close:.6f} | {recorded:+.2f} | {intended:+.2f} |".format(
                order_id=row["order_id"],
                signal=row["signal_candle_utc"],
                target=row["target_candle_utc"],
                target_close=row["target_candle_close"],
                hist=row["historical_settlement_candle_utc"],
                hist_close=row["historical_settlement_close"],
                recorded=row["recorded_pnl"],
                intended=row["intended_pnl"],
            )
        )
    lines.extend([
        "",
        f"- Orders reconstructed: {len(evidence)}",
        f"- Orders where the historical settlement slipped past the intended "
        f"candle: {sum(1 for row in evidence if row['settlement_slipped_one_candle'])}",
        f"- Disputed (recorded P&L differs from intended): {len(disputed)}",
        f"- Inconsistencies: {len(inconsistencies)}",
        "",
        "The corrected engine rejects settlement when the exact target candle is "
        "absent (`UNRESOLVED_NO_TARGET_CANDLE`) and requires an observed quote at "
        "the fractional expiry for relative-duration contracts "
        "(`UNRESOLVED_NO_EXPIRY_QUOTE`). Both paths are covered by "
        "`tests/unit/bot/test_paper_settlement_horizon_regression.py`.",
    ])
    (REPORT_DIR / f"{REPORT_STEM}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {REPORT_DIR / (REPORT_STEM + '.json')}")
    print(f"wrote {REPORT_DIR / (REPORT_STEM + '.md')}")
    print(f"orders={len(evidence)} disputed={len(disputed)} inconsistencies={len(inconsistencies)}")
    for row in disputed:
        print(
            f"  {row['order_id']}: recorded {row['recorded_pnl']:+.2f} -> "
            f"intended {row['intended_pnl']:+.2f} "
            f"(target {row['target_candle_utc']}, settled "
            f"{row['historical_settlement_candle_utc']})"
        )

    if inconsistencies:
        for item in inconsistencies:
            print(f"INCONSISTENCY: {item}")
        return 1
    expected_disputed = {
        "ord_364db28faf5a": 85.0,
        "ord_9c1fe65b72f9": -100.0,
        "ord_f431771ced36": 85.0,
    }
    observed = {row["order_id"]: row["intended_pnl"] for row in disputed}
    return 0 if observed == expected_disputed else 1


if __name__ == "__main__":
    raise SystemExit(main())
