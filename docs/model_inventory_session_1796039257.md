# Verified model inventory — `session_1796039257`

## Method

Inventory is based on verified `artifact_manifest.json` digests and the runtime-compatible discovery result, not on directory names or model family. All manifest hashes were recomputed with `verify_manifest().digest()`. The current discovery returns **11 runtime-compatible bundles** representing **4 distinct artifact identities**. Two additional manifests under `data/ml_workspace/` are not part of the 11 compatible options and are not counted as session identities.

No artifact was edited, retrained, repaired, or replaced.

## Identity summary

| Identity | Manifest SHA-256 | Paths | Model | Calibration | Frozen policy |
| --- | --- | ---: | --- | --- | --- |
| A | `8dc27f329148af54a5c44234268c4b4e31233b6b3b4e7ed79bd13e5cd98de872` | 7 | Random forest | Sigmoid artifact, legacy version `1.0` on load | **None registered**; runtime defaults `0.55 / 0.45` |
| B | `90a53ae068dabb0a582ad66f4e74db4b96b3dc66c6d84310ec6280dfd134915b` | 2 | Random forest | Sigmoid artifact, legacy version `1.0` on load | Phase30 `CALL >= 0.60`, `PUT <= 0.40` |
| C | `077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450` | 1 | Logistic regression | **Degenerate** sigmoid artifact, version `1.0` | Phase30 `CALL >= 0.60`, `PUT <= 0.40` |
| D | `166b3db2831150e7bb5c72091a3ca872013d13f25b70ce81b7648fbb03ccecac` | 1 | Majority-class prior | No calibrator artifact | Phase30 `CALL >= 0.60`, `PUT <= 0.40` |

All four identities are labeled `NO_DEMONSTRATED_EDGE` where an evaluation verdict is available. None authorizes genuine execution.

## Identity A — replicated random forest (`8dc…de872`)

Seven distinct paths verify to the same manifest digest, so they are duplicate copies of one artifact identity, not seven independently validated models:

1. `data/phase13/candidate_models/candidate_h1_rf`
2. `data/phase28/implementation-observation/model`
3. `data/phase28/implementation-observation-v2/model`
4. `data/phase28/operator-001/model`
5. `data/phase29/implementation-001/model`
6. `data/phase29/operator-20261118-090107/model`
7. `data/phase29/review-001/model`

Classification:

- Runtime-compatible, `authentic_trained` provenance in discovery.
- Carries a sigmoid calibrator file, but no corrected calibration version is embedded; legacy deserialization assigns version `1.0`.
- No frozen threshold policy is registered for this digest. It must not silently inherit the Phase30 `0.60 / 0.40` policy merely because its model family is random forest.
- The UI discovery label still reports the historical runtime defaults `CALL > 0.55 / PUT < 0.45` for these copies.
- Discovery verdicts include `NO_DEMONSTRATED_EDGE`, `NONE`, `AWAITING_LABEL_COLLECTION`, and `ProspectivePolicy/0.60/assumed-payout-0.85/v1`; these are research labels, not broker-verified performance.

## Identity B — Phase30 prospective random forest (`90a…4915b`)

Two paths verify to the same digest:

1. `data/phase30/prospective-001/model`
2. `data/phase30/study-001/models/random_forest`

Classification:

- The Phase30-selected development model by Brier score.
- Frozen Phase30 policy is registered for this exact manifest identity and contract hash.
- Duplicate paths share one immutable identity; the second path is not a separate model.

## Identity C — defective logistic regression (`077b…5450`)

Path:

1. `data/phase30/study-001/models/logistic_regression`

Classification:

- **Degenerate calibration artifact.** The fitted sigmoid is effectively constant: slope `1e-06`, intercept `0.24942771486393434`.
- Its formula reproduces all 60 probabilities in `session_1796039257`, so identity is high-confidence from probability reproduction and manifest match. The exact loaded path was not persisted by the historical session, so the identification is not an absolute path-level claim.
- The unconstrained fit was slope `-0.5720425313864744`. The legacy implementation floored the slope without refitting the intercept. Corrected fitting version `2.0` uses a constrained optimizer and refits the intercept; this artifact remains version `1.0`.
- Under corrected inference it emits `DEGENERATE_CALIBRATION` and forces `HOLD`; it is never treated as reliable confidence.
- Frozen Phase30 policy is registered for this exact manifest identity, but the historical runtime used `0.55 / 0.45` instead. Under the frozen `0.60 / 0.40` policy, the session's approximately `0.562036` probability would be SKIP, not CALL.
- The defective artifact was deliberately left frozen and identifiable. No corrected artifact was created without separate retraining approval.

## Identity D — majority-class baseline (`166b…cecac`)

Path:

1. `data/phase30/study-001/models/majority_direction_prior`

Classification:

- Baseline-only comparator, not an edge-bearing model.
- No calibrator artifact.
- Frozen Phase30 policy is registered for this exact manifest identity.
- Baseline on the 59 resolved session outcomes: session / always-UP / majority all produce `31` correct, `25` incorrect, `3` ties; `52.54%` including ties and `55.36%` decisive. This demonstrates no advantage over the trivial baseline.

## Frozen policy registry

All registered policies use source `phase30_study_registry` and contract hash `ee8f0c34822d44640cd70792ca474bc1dc9b531602eee52c25d41156cb3148fe`.

| Manifest identity | CALL | PUT | Conflict behavior |
| --- | ---: | ---: | --- |
| `077bf5b0…5450` | `0.60` | `0.40` | Fail closed on digest, contract-hash, or embedded-threshold conflict |
| `90a53ae0…4915b` | `0.60` | `0.40` | Fail closed on digest, contract-hash, or embedded-threshold conflict |
| `166b3db2…cecac` | `0.60` | `0.40` | Fail closed on digest, contract-hash, or embedded-threshold conflict |

Identity A has no registry entry and therefore remains governed by explicitly supplied runtime thresholds. A model family name is never used as a policy key.

## Excluded manifests

These two manifests were verified but are not among the 11 runtime-compatible discovery options and are not session identities:

- `data/ml_workspace/bundle`
- `data/ml_workspace/prepared`

## Interpretation limits

- Manifest identity proves file-set integrity; it does not prove predictive edge, broker-fill equivalence, or Demo contract fidelity.
- `0.85` payout, one-bar expiry, quote/strike, tie, settlement, and latency semantics remain local research assumptions.
- No genuine broker order or settlement evidence exists.
- Research verdict remains `NO_DEMONSTRATED_EDGE`; execution authority remains `NONE`; genuine broker execution remains `DISABLED`.
