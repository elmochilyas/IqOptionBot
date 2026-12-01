"""Read-only desktop observation sidecar for PAPER shadow validation.

Nothing in this package places an order, changes an account, moves a window, or
reads broker credentials.  A desktop UI agreement is never presented as proof of
broker-side execution or routing.
"""

from __future__ import annotations

from iqoption_research.desktop_observation.contracts import (
    UI_STATE_DISCLAIMER,
    AccountMode,
    DesktopObservationSnapshot,
    PaperDecisionSnapshot,
    ShadowComparison,
    ShadowComparisonStatus,
)

__all__ = [
    "UI_STATE_DISCLAIMER",
    "AccountMode",
    "DesktopObservationSnapshot",
    "PaperDecisionSnapshot",
    "ShadowComparison",
    "ShadowComparisonStatus",
]
