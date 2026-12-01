"""Calibrated ROI preprocessing ported from IQDesktopPoC/calibrated_reader.py.

Imported only during native recognition; no files, input actions or template fallback.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def preprocess_variants(crop: Any, field: str = "") -> dict[str, Any]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    scale = 4 if max(gray.shape[:2]) < 220 else 3
    up = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(up)
    blur = cv2.GaussianBlur(clahe, (0, 0), 1.0)
    sharp = cv2.addWeighted(clahe, 1.7, blur, -0.7, 0)
    _, otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(otsu)
    adapt = cv2.adaptiveThreshold(
        sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    adapt_inv = cv2.bitwise_not(adapt)
    variants = {
        "sharp": sharp,
        "otsu": otsu,
        "otsu_inv": inv,
        "adapt": adapt,
        "adapt_inv": adapt_inv,
    }
    if field == "payout_percentage":
        variants.update(_payout_variants(crop, scale))
    return variants


def _payout_variants(crop: Any, scale: int = 4) -> dict[str, Any]:
    """HSV green segmentation for thin green payout text like +92%."""
    bgr = crop if crop.ndim == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    up = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    # Green text (IQ Option payout green), broad enough for AA/thin strokes.
    m1 = cv2.inRange(
        hsv, np.array([35, 40, 80], dtype=np.uint8), np.array([95, 255, 255], dtype=np.uint8)
    )
    # Also capture bright white/greenish digits sometimes present.
    m2 = cv2.inRange(
        hsv, np.array([0, 0, 180], dtype=np.uint8), np.array([180, 70, 255], dtype=np.uint8)
    )
    mask = cv2.bitwise_or(m1, m2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)
    # contrast enhance in value channel then mask
    v = hsv[:, :, 2]
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(v)
    enhanced = cv2.bitwise_and(clahe, clahe, mask=mask)
    _, bin_mask = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # fallback: use mask directly if otsu wipes it
    if cv2.countNonZero(bin_mask) < 20:
        bin_mask = mask.copy()
    inv = cv2.bitwise_not(bin_mask)
    # tight crop around mask to reduce noise
    ys, xs = np.where(bin_mask > 0)
    tight = bin_mask
    tight_inv = inv
    if len(xs) and len(ys):
        x0, x1 = max(int(xs.min()) - 4, 0), min(int(xs.max()) + 5, bin_mask.shape[1])
        y0, y1 = max(int(ys.min()) - 4, 0), min(int(ys.max()) + 5, bin_mask.shape[0])
        tight = bin_mask[y0:y1, x0:x1]
        tight_inv = inv[y0:y1, x0:x1]
        pad = 6
        tight = cv2.copyMakeBorder(tight, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        tight_inv = cv2.copyMakeBorder(
            tight_inv, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
        )
    return {
        "payout_mask": bin_mask,
        "payout_mask_inv": inv,
        "payout_tight": tight,
        "payout_tight_inv": tight_inv,
    }
