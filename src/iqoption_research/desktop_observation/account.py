"""Multi-frame account recognition from the calibrated header balance ROI.

The single-frame colour heuristic and the agreement rules are adapted from the
validated IQDesktopPoC reference. Nothing here interacts with the application:
no focus changes, clicks, keyboard input, account switching or balance changes
are performed. UNKNOWN is returned whenever evidence is insufficient, stale or
conflicting.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from iqoption_research.desktop_observation.calibration import field_rect
from iqoption_research.desktop_observation.contracts import AccountMode

# HSV ranges (OpenCV H:0-179), identical to the validated reference.
ORANGE_RANGE = ((5, 70, 70), (28, 255, 255))
GREEN_RANGE = ((35, 55, 55), (95, 255, 255))
MIN_PIXELS = 40
MIN_RATIO = 0.002
DOMINANCE_RATIO = 1.8


@dataclass(frozen=True, slots=True)
class AccountFrameEvidence:
    """One frame's calibrated balance-colour evidence (UI state only)."""

    label: AccountMode
    orange_pixels: int
    green_pixels: int
    sampled_pixels: int
    reason: str


@dataclass(frozen=True, slots=True)
class AccountAgreement:
    """Agreement result after applying freshness and multi-frame rules."""

    label: AccountMode
    reason: str
    frames: int


def classify_balance_roi(image: object, calibration: dict[str, object]) -> AccountFrameEvidence:
    """Classify one frame from the calibrated balance ROI, never from its amount."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return AccountFrameEvidence(
            AccountMode.UNKNOWN, 0, 0, 0, "balance colour recognition is unavailable"
        )

    x, y, width, height = field_rect(calibration, "balance")
    pad_x, pad_y = 12, 8
    x0 = max(x - pad_x, 0)
    y0 = max(y - pad_y, 0)
    # Exclude the far-right header controls from the calibrated ROI.
    x1 = min(x + width + pad_x + int(width * 0.08), int(image.shape[1]))  # type: ignore[attr-defined]
    y1 = min(y + height + pad_y, int(image.shape[0]))  # type: ignore[attr-defined]
    roi = image[y0:y1, x0:x1, :3]  # type: ignore[index]
    if roi.size == 0:
        return AccountFrameEvidence(AccountMode.UNKNOWN, 0, 0, 0, "balance ROI is empty")

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, np.array(ORANGE_RANGE[0]), np.array(ORANGE_RANGE[1]))
    green = cv2.inRange(hsv, np.array(GREEN_RANGE[0]), np.array(GREEN_RANGE[1]))

    # A large uniform green control inside the ROI is not balance text.
    excluded = np.zeros(roi.shape[:2], dtype=np.uint8)
    contours, _ = cv2.findContours(green.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        cx, cy, cw, ch = cv2.boundingRect(contour)
        if (
            cv2.contourArea(contour) > max(250.0, height * height * 0.8)
            and x0 + cx > x + width * 0.35
        ):
            excluded[cy : cy + ch, cx : cx + cw] = 255

    valid = excluded == 0
    overlap = ((orange > 0) & (green > 0) & valid).sum()
    orange_pixels = max(int(((orange > 0) & valid).sum()) - int(overlap), 0)
    green_pixels = max(int(((green > 0) & valid).sum()) - int(overlap), 0)
    sampled = int(valid.sum())
    if sampled <= 0:
        return AccountFrameEvidence(AccountMode.UNKNOWN, 0, 0, 0, "no usable balance ROI pixels")

    orange_ratio = orange_pixels / sampled
    green_ratio = green_pixels / sampled
    if (
        orange_pixels >= MIN_PIXELS
        and orange_ratio >= MIN_RATIO
        and orange_pixels >= green_pixels * DOMINANCE_RATIO
    ):
        return AccountFrameEvidence(
            AccountMode.DEMO,
            orange_pixels,
            green_pixels,
            sampled,
            "orange balance text (visible UI state only)",
        )
    if (
        green_pixels >= MIN_PIXELS
        and green_ratio >= MIN_RATIO
        and green_pixels >= orange_pixels * DOMINANCE_RATIO
    ):
        return AccountFrameEvidence(
            AccountMode.REAL,
            orange_pixels,
            green_pixels,
            sampled,
            "green balance text (visible UI state only)",
        )
    if orange_pixels > 0 and green_pixels > 0:
        return AccountFrameEvidence(
            AccountMode.UNKNOWN,
            orange_pixels,
            green_pixels,
            sampled,
            "conflicting balance colours",
        )
    return AccountFrameEvidence(
        AccountMode.UNKNOWN,
        orange_pixels,
        green_pixels,
        sampled,
        "insufficient balance colour evidence",
    )


class AccountStateTracker:
    """Require fresh, consecutive, agreeing frames before reporting a mode."""

    def __init__(
        self,
        *,
        min_agree: int = 2,
        window_seconds: float = 8.0,
        max_gap_seconds: float = 6.0,
        max_frames: int = 8,
    ) -> None:
        if min_agree < 1 or window_seconds <= 0 or max_gap_seconds <= 0 or max_frames < 1:
            raise ValueError("invalid account agreement configuration")
        self.min_agree = int(min_agree)
        self.window_seconds = float(window_seconds)
        self.max_gap_seconds = float(max_gap_seconds)
        self.max_frames = int(max_frames)
        self._frames: deque[tuple[float, AccountMode]] = deque(maxlen=self.max_frames)
        self._reason = "no balance colour evidence yet"

    @property
    def reason(self) -> str:
        return self._reason

    def reset(self) -> None:
        """Discard all evidence after a capture failure, STOP or identity break."""
        self._frames.clear()
        self._reason = "account evidence was invalidated"

    def submit(self, now: float, evidence: AccountFrameEvidence) -> AccountMode:
        """Add one frame and return only a fresh, agreed DEMO/REAL mode."""
        if self._frames and now < self._frames[-1][0]:
            self.reset()
            self._reason = "non-monotonic capture timestamps"
            return AccountMode.UNKNOWN
        if self._frames and now - self._frames[-1][0] > self.max_gap_seconds:
            self.reset()
            self._reason = "account evidence gap exceeded the freshness limit"
        cutoff = now - self.window_seconds
        while self._frames and self._frames[0][0] < cutoff:
            self._frames.popleft()

        if evidence.label is AccountMode.UNKNOWN:
            self.reset()
            self._reason = evidence.reason
            return AccountMode.UNKNOWN

        self._frames.append((float(now), evidence.label))
        labels = {label for _, label in self._frames}
        if len(labels) != 1:
            self.reset()
            self._reason = "conflicting account evidence across fresh frames"
            return AccountMode.UNKNOWN
        label = evidence.label
        if len(self._frames) < self.min_agree:
            self._reason = f"account agreement requires {self.min_agree} fresh frames"
            return AccountMode.UNKNOWN
        self._reason = f"{label.value} agreed across {len(self._frames)} fresh frames"
        return label


__all__ = [
    "AccountFrameEvidence",
    "AccountStateTracker",
    "classify_balance_roi",
]
