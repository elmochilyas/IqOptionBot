"""Desktop tests for the read-only desktop shadow status section."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from typing import Any

import pytest

from iqoption_research.desktop.app import Dashboard

pytestmark = pytest.mark.desktop


@pytest.fixture(scope="module")
def tk_toplevel_factory() -> object:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter unavailable: {exc}")
    root.withdraw()

    def _make_window() -> tk.Toplevel:
        win = tk.Toplevel(root)
        win.withdraw()
        return win

    yield _make_window
    root.destroy()


class _CountingAdapter:
    def __init__(self) -> None:
        self.calls = 0

    def observe(self) -> Any:
        self.calls += 1
        raise AssertionError("dashboard tick must not capture")


def test_desktop_shadow_section_is_readonly_and_lazy(
    tmp_path: Path, tk_toplevel_factory: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("IQRESEARCH_DESKTOP_SHADOW", raising=False)
    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    try:
        panel = dash.shadow_evaluation
        assert "Desktop Shadow" in panel.desktop_shadow_status.cget("text")
        assert "not order execution" in panel.desktop_shadow_note.cget("text")
        details = panel.desktop_shadow_details.cget("text")
        assert "Safety REJECTED" in details
        assert "Genuine execution DISABLED" in details
        assert "Last shadow NO DECISIONS" in details
        assert (
            dash.desktop_observation.journal.directory == tmp_path / "data" / "desktop_observation"
        )
        assert (
            panel.desktop_shadow_status.master.master is panel.observation_center.obs_scroll_inner
        )

        counting = _CountingAdapter()
        dash.desktop_observation.adapter = counting  # type: ignore[assignment]
        for _ in range(5):
            panel.tick()
        assert counting.calls == 0
    finally:
        dash.close()
