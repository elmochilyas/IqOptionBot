"""Settings workspace: application preferences, storage paths, and collection policy."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

from iqoption_research.desktop.theme import SPACING
from iqoption_research.desktop.widgets import CardFrame, SectionHeader


class SettingsPanel(ttk.Frame):
    """Operator-facing settings for paths, defaults, and reconnect/logging preferences."""

    def __init__(self, parent: tk.Misc, root: Path) -> None:
        super().__init__(parent, style="TFrame", padding=SPACING["l"])
        self.root = root

        SectionHeader(
            self,
            "Settings",
            "Application preferences, storage locations, and read-only collection defaults.",
        ).pack(fill="x", pady=(0, SPACING["m"]))

        card_wrap = CardFrame(self, padding=SPACING["card"])
        card_wrap.pack(fill="x", pady=(0, SPACING["m"]))
        card = card_wrap.body

        ttk.Label(card, text="Collection & Market Defaults", style="Heading.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, SPACING["s"])
        )

        self.default_asset = tk.StringVar(value="EURUSD")
        self.default_timeframe = tk.StringVar(value="60 (M1 - 1 Minute)")
        self.reconnect_policy = tk.StringVar(value="Bounded backoff (explicit Start only)")
        self.log_level = tk.StringVar(value="INFO")

        rows: list[tuple[str, tk.Widget]] = [
            (
                "Default Asset",
                ttk.Entry(card, textvariable=self.default_asset, state="readonly", width=36),
            ),
            (
                "Default Timeframe",
                ttk.Entry(card, textvariable=self.default_timeframe, state="readonly", width=36),
            ),
            (
                "Reconnect Policy",
                ttk.Combobox(
                    card,
                    textvariable=self.reconnect_policy,
                    values=[
                        "Bounded backoff (explicit Start only)",
                        "Disabled (manual Resume only)",
                    ],
                    state="readonly",
                    width=34,
                ),
            ),
            (
                "Logging Level",
                ttk.Combobox(
                    card,
                    textvariable=self.log_level,
                    values=["DEBUG", "INFO", "WARNING", "ERROR"],
                    state="readonly",
                    width=34,
                ),
            ),
        ]
        for idx, (label, widget) in enumerate(rows, start=1):
            ttk.Label(card, text=label, style="Surface.TLabel").grid(
                row=idx, column=0, sticky="w", padx=(0, SPACING["l"]), pady=SPACING["xs"]
            )
            widget.grid(row=idx, column=1, sticky="w", pady=SPACING["xs"])

        paths_wrap = CardFrame(self, padding=SPACING["card"])
        paths_wrap.pack(fill="x")
        paths_card = paths_wrap.body

        ttk.Label(paths_card, text="Storage Locations (Read-Only)", style="Heading.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, SPACING["s"])
        )
        for idx, (label, path) in enumerate(
            [
                ("Workspace Root", str(root)),
                ("Observation Library", str(root / "data" / "extended_market_data")),
                ("Research Partitions", str(root / "data" / "research_partitions")),
                ("Model Artifacts", str(root / "artifacts")),
            ],
            start=1,
        ):
            ttk.Label(paths_card, text=label, style="Surface.TLabel").grid(
                row=idx, column=0, sticky="w", padx=(0, SPACING["l"]), pady=SPACING["xs"]
            )
            ttk.Label(paths_card, text=path, style="SurfaceSecondary.TLabel").grid(
                row=idx, column=1, sticky="w", pady=SPACING["xs"]
            )

    def snapshot(self) -> dict[str, Any]:
        return {
            "default_asset": self.default_asset.get(),
            "default_timeframe": self.default_timeframe.get(),
            "reconnect_policy": self.reconnect_policy.get(),
            "log_level": self.log_level.get(),
        }
