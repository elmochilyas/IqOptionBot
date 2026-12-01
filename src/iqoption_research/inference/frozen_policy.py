"""Verified frozen research policies bound to model artifact identities.

Thresholds are never inferred from filenames, model family, or a short live
observation. Every policy entry is keyed by the verified artifact manifest
SHA-256 and additionally checked against the embedded contract hash and
declared confidence threshold.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from iqoption_research.ml.tracking.artifacts import ModelBundle


@dataclass(frozen=True, slots=True)
class FrozenThresholdPolicy:
    """Decision thresholds verified for one immutable model artifact identity."""

    manifest_sha256: str
    call_threshold: float
    put_threshold: float
    contract_hash: str
    source: str


PHASE30_CONTRACT_HASH = "ee8f0c34822d44640cd70792ca474bc1dc9b531602eee52c25d41156cb3148fe"
PHASE30_SOURCE = "phase30_study_registry"

FROZEN_THRESHOLD_POLICIES: Mapping[str, FrozenThresholdPolicy] = {
    entry.manifest_sha256: entry
    for entry in (
        FrozenThresholdPolicy(
            manifest_sha256=("077bf5b0d72d0c364588a12aeb90d638afff6672fc2abe20cdf12a3b5eaa5450"),
            call_threshold=0.60,
            put_threshold=0.40,
            contract_hash=PHASE30_CONTRACT_HASH,
            source=PHASE30_SOURCE,
        ),
        FrozenThresholdPolicy(
            manifest_sha256=("90a53ae068dabb0a582ad66f4e74db4b96b3dc66c6d84310ec6280dfd134915b"),
            call_threshold=0.60,
            put_threshold=0.40,
            contract_hash=PHASE30_CONTRACT_HASH,
            source=PHASE30_SOURCE,
        ),
        FrozenThresholdPolicy(
            manifest_sha256=("166b3db2831150e7bb5c72091a3ca872013d13f25b70ce81b7648fbb03ccecac"),
            call_threshold=0.60,
            put_threshold=0.40,
            contract_hash=PHASE30_CONTRACT_HASH,
            source=PHASE30_SOURCE,
        ),
    )
}


def resolve_frozen_policy(bundle: ModelBundle) -> FrozenThresholdPolicy | None:
    """Return the verified frozen policy for ``bundle`` or ``None``.

    Raises:
        ValueError: If verified metadata conflicts with the registered policy.
    """
    digest = bundle.manifest_sha256.strip().lower()
    policy = FROZEN_THRESHOLD_POLICIES.get(digest)
    if policy is None:
        return None

    nested: dict[str, Any] = bundle.metadata.get("metadata", {})
    if not isinstance(nested, dict):
        raise ValueError("FROZEN_THRESHOLD_CONFLICT: bundle metadata is not an object")

    contract_hash = str(nested.get("contract_hash", "")).strip().lower()
    if contract_hash and contract_hash != policy.contract_hash:
        raise ValueError("FROZEN_THRESHOLD_CONFLICT: contract hash does not match verified policy")

    target_contract: dict[str, Any] = nested.get("target_contract", {})
    if not isinstance(target_contract, dict):
        raise ValueError("FROZEN_THRESHOLD_CONFLICT: target contract is not an object")
    embedded_call = target_contract.get("confidence_threshold")
    if embedded_call is not None and not math.isclose(
        float(embedded_call), policy.call_threshold, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(
            "FROZEN_THRESHOLD_CONFLICT: embedded confidence threshold differs from registry"
        )

    return policy
