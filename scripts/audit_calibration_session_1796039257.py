"""Read-only calibration audit for the historical Logistic Regression collapse.

Loads the exact frozen artifact, verifies its manifest, and reproduces every
recorded calibrated probability in ``session_1796039257``. It also reports the
raw model's ranking quality and trivial baselines on the same resolved
outcomes. Nothing is retrained, repaired, or written back to the artifact.

Artifact: ``data/phase30/study-001/models/logistic_regression``
Manifest: ``077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450``

Run: ``.venv/Scripts/python.exe scripts/audit_calibration_session_1796039257.py``
Exit code 0 only when the artifact reproduces the recorded probabilities and is
diagnosed as degenerate.
"""

from __future__ import annotations

import json
import statistics
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from iqoption_research.inference.pipeline import ModelInferencePipeline
from iqoption_research.ml.tracking.artifacts import load_model_bundle

ROOT = Path(__file__).resolve().parents[1]
SESSION_ID = "session_1796039257"
BUNDLE_PATH = ROOT / "data" / "phase30" / "study-001" / "models" / "logistic_regression"
JOURNAL_PATH = ROOT / "data" / "bot_sessions" / f"{SESSION_ID}_journal.jsonl"
REPORT_DIR = ROOT / "reports"
REPORT_STEM = f"calibration_audit_{SESSION_ID}"
EXPECTED_MANIFEST = "077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450"
RECORDED_PROBABILITY_TOLERANCE = 1e-12


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _auc(labels: list[int], scores: list[float]) -> float | None:
    positives = [score for score, label in zip(scores, labels, strict=True) if label == 1]
    negatives = [score for score, label in zip(scores, labels, strict=True) if label == 0]
    if not positives or not negatives:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a, b in product(positives, negatives))
    return wins / (len(positives) * len(negatives))


def main() -> int:
    rows = _load_jsonl(JOURNAL_PATH)
    bundle = load_model_bundle(BUNDLE_PATH, verify=True)
    calibrator = bundle.calibrator
    if calibrator is None:
        print("artifact has no calibrator; cannot audit calibration")
        return 1

    raw = np.array([float(row["raw_probability"]) for row in rows], dtype=np.float64)
    recorded_calibrated = np.array(
        [float(row["calibrated_probability"]) for row in rows], dtype=np.float64
    )
    recomputed = calibrator.calibrate(raw)[:, 1]
    max_abs_diff = float(np.max(np.abs(recomputed - recorded_calibrated)))

    pipeline = ModelInferencePipeline(bundle)
    resolved = [row for row in rows if row["outcome_status"] in {"correct", "incorrect"}]
    labels = [1 if row["outcome_status"] == "correct" else 0 for row in resolved]
    raw_scores = [float(row["raw_probability"]) for row in resolved]
    up_rate = statistics.fmean(labels) if labels else 0.0
    always_up = up_rate
    always_down = 1.0 - up_rate
    majority_oracle = max(up_rate, always_down)

    directions: dict[str, int] = {}
    for row in rows:
        directions[str(row["direction"])] = directions.get(str(row["direction"]), 0) + 1

    payload = {
        "session_id": SESSION_ID,
        "evidence_classification": "READ_ONLY_ARTIFACT_AUDIT",
        "artifact_path": str(BUNDLE_PATH.relative_to(ROOT)),
        "manifest_sha256": bundle.manifest_sha256,
        "manifest_matches_expected": bundle.manifest_sha256 == EXPECTED_MANIFEST,
        "calibration": {
            "method": calibrator.method,
            "fit_version": calibrator.fit_version,
            "slope": calibrator.slope_,
            "intercept": calibrator.intercept_,
            "degeneracy_reason": calibrator.degeneracy_reason,
            "effective_call_threshold": pipeline.call_threshold,
            "effective_put_threshold": pipeline.put_threshold,
            "threshold_source": pipeline.threshold_source,
            "max_abs_probability_reproduction_error": max_abs_diff,
            "recorded_min": float(recorded_calibrated.min()),
            "recorded_max": float(recorded_calibrated.max()),
            "recorded_std": float(recorded_calibrated.std()),
        },
        "raw_model": {
            "min": float(raw.min()),
            "max": float(raw.max()),
            "auc_on_resolved_outcomes": _auc(labels, raw_scores),
        },
        "outcomes": {
            "predictions": len(rows),
            "direction_counts": directions,
            "resolved_decisive": len(labels),
            "correct": sum(labels),
            "incorrect": len(labels) - sum(labels),
            "ties": sum(1 for row in rows if row["outcome_status"] == "tie"),
            "pending": sum(1 for row in rows if row["outcome_status"] == "pending"),
        },
        "baselines_decisive_accuracy": {
            "always_up": always_up,
            "always_down": always_down,
            "majority_label_from_evaluation_window": majority_oracle,
            "note": (
                "The majority figure here is an oracle label derived from the same "
                "evaluation outcomes, shown only to bound trivial performance. The "
                "evaluation protocol forbids deriving a prospective majority baseline "
                "from future labels."
            ),
        },
        "verdict": (
            "DEGENERATE_ARTIFACT: constant calibration, no reliability as confidence; "
            "pipeline must abstain. NO_DEMONSTRATED_EDGE."
        ),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{REPORT_STEM}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# Calibration audit — `{SESSION_ID}`",
        "",
        "Read-only artifact audit. No model was retrained, repaired, or replaced.",
        "",
        f"- Artifact: `{payload['artifact_path']}`",
        f"- Manifest: `{bundle.manifest_sha256}` "
        f"(expected match: {payload['manifest_matches_expected']})",
        f"- Calibrator: {calibrator.method}, fit version `{calibrator.fit_version}`",
        f"- Slope: `{calibrator.slope_}`",
        f"- Intercept: `{calibrator.intercept_}`",
        f"- Diagnosis: `{calibrator.degeneracy_reason}`",
        f"- Thresholds: CALL `{pipeline.call_threshold}`, PUT `{pipeline.put_threshold}` "
        f"({pipeline.threshold_source})",
        "",
        "## Probability reproduction",
        "",
        f"- Recorded calibrated range: `{recorded_calibrated.min():.10f}` to "
        f"`{recorded_calibrated.max():.10f}`",
        f"- Recorded standard deviation: `{recorded_calibrated.std():.3e}`",
        f"- Max reproduction error: `{max_abs_diff:.3e}`",
        "",
        "## Raw model and baselines (resolved decisive outcomes)",
        "",
        f"- Raw probability range: `{raw.min():.6f}` to `{raw.max():.6f}`",
        f"- Raw AUC: `{payload['raw_model']['auc_on_resolved_outcomes']}`",
        f"- Always-UP accuracy: `{always_up:.4f}`",
        f"- Always-DOWN accuracy: `{always_down:.4f}`",
        f"- Majority-label (oracle, evaluation window) accuracy: `{majority_oracle:.4f}`",
        "",
        "Verdict: `DEGENERATE_ARTIFACT` — the pipeline must abstain; `NO_DEMONSTRATED_EDGE`.",
    ]
    (REPORT_DIR / f"{REPORT_STEM}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {REPORT_DIR / (REPORT_STEM + '.json')}")
    print(f"wrote {REPORT_DIR / (REPORT_STEM + '.md')}")
    print(
        f"manifest_match={payload['manifest_matches_expected']} "
        f"slope={calibrator.slope_} intercept={calibrator.intercept_} "
        f"degenerate={calibrator.degeneracy_reason}"
    )
    print(f"max_reproduction_error={max_abs_diff:.3e}")
    print(
        f"raw_auc={payload['raw_model']['auc_on_resolved_outcomes']} "
        f"always_up={always_up:.4f} resolved={len(labels)}"
    )

    ok = (
        payload["manifest_matches_expected"]
        and calibrator.degeneracy_reason == "DEGENERATE_CALIBRATION"
        and max_abs_diff <= RECORDED_PROBABILITY_TOLERANCE
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
