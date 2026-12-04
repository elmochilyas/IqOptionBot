"""Settings workspace: persistent preferences, storage paths, and collection defaults."""

from __future__ import annotations

import json
import logging
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

from iqoption_research.desktop.theme import SPACING
from iqoption_research.desktop.widgets import CardFrame, SectionHeader, StatusChip

SETTINGS_REL_PATH = Path("data/desktop_settings.json")

DEFAULT_SETTINGS: dict[str, str] = {
    "default_asset": "EURUSD",
    "default_timeframe": "60 (M1 - 1 Minute)",
    "reconnect_policy": "Bounded backoff (explicit Start only)",
    "log_level": "INFO",
}


def load_desktop_settings(root: Path) -> dict[str, str]:
    """Load non-secret operator preferences from disk, falling back to defaults."""
    target = root / SETTINGS_REL_PATH
    result = dict(DEFAULT_SETTINGS)
    if not target.is_file():
        return result
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("reconnect_policy", "log_level"):
                val = data.get(key)
                if isinstance(val, str) and val.strip():
                    result[key] = val.strip()
    except (OSError, ValueError):
        pass
    return result


def save_desktop_settings(root: Path, settings: dict[str, Any]) -> Path:
    """Persist non-secret operator preferences atomically (never stores credentials)."""
    target = root / SETTINGS_REL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    sanitized = {
        "default_asset": DEFAULT_SETTINGS["default_asset"],
        "default_timeframe": DEFAULT_SETTINGS["default_timeframe"],
        "reconnect_policy": str(
            settings.get("reconnect_policy", DEFAULT_SETTINGS["reconnect_policy"])
        ),
        "log_level": str(settings.get("log_level", DEFAULT_SETTINGS["log_level"])),
    }
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(json.dumps(sanitized, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(target)
    return target


class SettingsPanel(ttk.Frame):
    """Operator-facing settings for paths, defaults, and reconnect/logging preferences."""

    def __init__(self, parent: tk.Misc, root: Path) -> None:
        super().__init__(parent, style="TFrame", padding=SPACING["l"])
        self.root = root
        loaded = load_desktop_settings(root)

        hdr = ttk.Frame(self, style="TFrame")
        hdr.pack(fill="x", pady=(0, SPACING["m"]))
        SectionHeader(
            hdr,
            "Settings",
            "Application preferences, storage locations, and read-only collection defaults.",
        ).pack(side="left", fill="x", expand=True)
        self.status_chip = StatusChip(hdr, "Loaded", state="neutral")
        self.status_chip.pack(side="right", anchor="ne")

        card_wrap = CardFrame(self, padding=SPACING["card"])
        card_wrap.pack(fill="x", pady=(0, SPACING["m"]))
        card = card_wrap.body

        ttk.Label(card, text="Collection & Market Defaults", style="Heading.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, SPACING["s"])
        )

        self.default_asset = tk.StringVar(value=loaded["default_asset"])
        self.default_timeframe = tk.StringVar(value=loaded["default_timeframe"])
        self.reconnect_policy = tk.StringVar(value=loaded["reconnect_policy"])
        self.log_level = tk.StringVar(value=loaded["log_level"])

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

        btn_row = ttk.Frame(card, style="Surface.TFrame")
        btn_row.grid(row=len(rows) + 1, column=0, columnspan=2, sticky="w", pady=(SPACING["m"], 0))
        ttk.Button(
            btn_row, text="Save Settings", style="Primary.TButton", command=self.save_settings
        ).pack(side="left", padx=(0, SPACING["s"]))
        ttk.Button(btn_row, text="Reset Defaults", command=self.reset_defaults).pack(side="left")

        paths_wrap = CardFrame(self, padding=SPACING["card"])
        paths_wrap.pack(fill="x")
        paths_card = paths_wrap.body

        ttk.Label(paths_card, text="Storage Locations (Read-Only)", style="Heading.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, SPACING["s"])
        )
        for idx, (label, path) in enumerate(
            [
                ("Workspace Root", str(root)),
                ("Settings File", str(root / SETTINGS_REL_PATH)),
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

        self.apply_state({"log_level": self.log_level.get()})

    def save_settings(self) -> None:
        save_desktop_settings(
            self.root,
            {
                "reconnect_policy": self.reconnect_policy.get(),
                "log_level": self.log_level.get(),
            },
        )
        self.apply_state({"log_level": self.log_level.get()})
        self.status_chip.set("Saved", state="success")

    def reset_defaults(self) -> None:
        self.reconnect_policy.set(DEFAULT_SETTINGS["reconnect_policy"])
        self.log_level.set(DEFAULT_SETTINGS["log_level"])
        self.save_settings()
        self.status_chip.set("Defaults Restored", state="info")

    def apply_state(self, state: dict[str, Any]) -> None:
        if "reconnect_policy" in state:
            self.reconnect_policy.set(str(state["reconnect_policy"]))
        if "log_level" in state:
            lvl = str(state["log_level"]).upper()
            self.log_level.set(lvl)
            numeric = getattr(logging, lvl, logging.INFO)
            logging.getLogger("iqoption_research").setLevel(numeric)
