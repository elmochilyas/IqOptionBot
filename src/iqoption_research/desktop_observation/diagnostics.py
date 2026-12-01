"""Passive non-trading panel diagnostics adapted from the validated PoC.

Only geometry and OCR corroboration are reused. No input/focus actions exist here.
A single panel state is not evidence of a completed interaction cycle.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from iqoption_research.desktop_observation.contracts import normalize_text


def _panel_geometry(client: Any) -> dict[str, Any]:
    """Simple geometric indicators for history/left panel state.

    Primary signal: vertical edge projection in middle band. When panel is open,
    chart/content boundary is near nav strip (~90). When closed, boundary is far
    right (panel width) where panel meets chart.
    """
    h, w = client.shape[:2]
    band = client[int(h * 0.15) : int(h * 0.80), 60 : min(520, w)]
    if band.size == 0:
        return {"boundary_peak_x": None, "boundary_peak_val": 0.0, "geom_state": "ambiguous"}
    g = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    proj = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    idx = int(np.argmax(proj[10:])) + 10 if len(proj) > 20 else 0
    peak_x = idx + 60
    peak_val = float(proj[idx]) if len(proj) else 0.0

    # Secondary geometric stats: panel area vs chart area texture
    panel = client[int(h * 0.10) : int(h * 0.85), 90 : min(430, w)]
    chart_x0 = min(max(peak_x + 20, 430), w - 120)
    chart = client[int(h * 0.10) : int(h * 0.85), chart_x0 : min(chart_x0 + 350, w)]
    pg = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY) if panel.size else None
    cg = cv2.cvtColor(chart, cv2.COLOR_BGR2GRAY) if chart.size else None
    panel_sobx = (
        float(np.abs(cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3)).mean()) if pg is not None else 0.0
    )
    chart_sobx = (
        float(np.abs(cv2.Sobel(cg, cv2.CV_32F, 1, 0, ksize=3)).mean()) if cg is not None else 0.0
    )

    # Closed: strong boundary far right of nav strip.
    closed_geom = peak_x >= 140 and peak_val >= 60
    # Open: boundary near nav strip; panel occupies left region.
    open_geom = peak_x <= 125 and peak_val >= 40
    if closed_geom and not open_geom:
        geom_state = "closed"
    elif open_geom and not closed_geom:
        geom_state = "open"
    else:
        geom_state = "ambiguous"

    return {
        "boundary_peak_x": peak_x,
        "boundary_peak_val": round(peak_val, 2),
        "panel_sobx": round(panel_sobx, 2),
        "chart_sobx": round(chart_sobx, 2),
        "geom_state": geom_state,
    }


def classify_panel(client: Any, lines: Any) -> str:
    """Reuse PoC boundary thresholds and reject conflicting OCR corroboration."""
    geometry = _panel_geometry(client)["geom_state"]
    content = [
        line
        for line in lines
        if 90 < line.rect[0] < 520 and 60 < line.rect[1] < client.shape[0] - 20
    ]
    header = any("HISTORIQUE" in normalize_text(line.text) for line in content)
    filters = any("TOUTES LES POSITIONS" in normalize_text(line.text) for line in content)
    close = any(normalize_text(line.text) == "X" for line in content)
    ocr_open = (len(content) >= 5 and (header or filters)) or (header and close)
    ocr_closed = len(content) <= 2 and not header and not filters
    if geometry == "closed" and not ocr_open:
        return "CLOSED"
    if geometry == "open" and not ocr_closed:
        return "OPEN"
    return "UNKNOWN"
