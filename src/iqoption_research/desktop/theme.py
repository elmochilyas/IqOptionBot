"""Design tokens and dark-theme ttk styling for the IQ Research Workstation.

Single source of truth for colours, fonts, spacing, and widget restyling.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

# --- Palette (Dark Financial Research Workstation) ---------------------------
COLORS: dict[str, str] = {
    "bg": "#0B1120",  # Main canvas
    "nav": "#101827",  # Sidebar
    "nav_hover": "#172337",
    "nav_active": "#1E293B",  # Selected sidebar item
    "surface": "#131E30",  # Card surface
    "elevated": "#1B293D",  # Elevated surface / inputs / headers
    "border": "#263449",  # Subtle 1px hairline border
    "primary": "#2563EB",  # Primary accent
    "primary_hover": "#1D4ED8",
    "accent_hi": "#60A5FA",  # Accent highlight
    "text": "#F8FAFC",  # Primary text
    "text_secondary": "#94A3B8",  # Secondary text
    "muted": "#64748B",  # Muted text
    "text_on_nav": "#94A3B8",
    "text_on_nav_active": "#F8FAFC",
    "success": "#10B981",
    "success_bg": "#064E3B",
    "warning": "#F59E0B",
    "warning_bg": "#451A03",
    "error": "#EF4444",
    "error_bg": "#450A0A",
    "info": "#60A5FA",
    "info_bg": "#1E3A8A",
    "chip_bg": "#1B293D",
}

FONT_FAMILY = "Segoe UI"
FONT_MONO_FAMILY = "Consolas"
FONT: tuple[str, int, str] = (FONT_FAMILY, 10, "normal")  # ~13-14 px
FONT_BOLD: tuple[str, int, str] = (FONT_FAMILY, 10, "bold")
FONT_H1: tuple[str, int, str] = (FONT_FAMILY, 20, "bold")  # ~27 px
FONT_H2: tuple[str, int, str] = (FONT_FAMILY, 13, "bold")  # ~17-18 px
FONT_KPI: tuple[str, int, str] = (FONT_FAMILY, 22, "bold")  # ~29 px
FONT_SMALL: tuple[str, int, str] = (FONT_FAMILY, 9, "normal")  # ~12 px
FONT_SMALL_BOLD: tuple[str, int, str] = (FONT_FAMILY, 9, "bold")
FONT_MONO: tuple[str, int, str] = (FONT_MONO_FAMILY, 10, "normal")

SPACING: dict[str, int] = {"xs": 4, "s": 8, "m": 12, "l": 20, "card": 16, "row": 30}
SIDEBAR_WIDTH = 228
HEADER_HEIGHT = 54
MIN_WINDOW = (1180, 700)

TONE: dict[str, str] = {
    "success": COLORS["success"],
    "warning": COLORS["warning"],
    "error": COLORS["error"],
    "info": COLORS["accent_hi"],
    "neutral": COLORS["text_secondary"],
}


def display_scale(root: tk.Misc) -> float:
    """Pixels-per-inch relative to 96 DPI, clamped to sane bounds."""
    try:
        dpi = float(root.winfo_fpixels("1i"))
    except tk.TclError:
        return 1.0
    return max(0.75, min(2.5, dpi / 96.0))


def apply_styles(root: tk.Tk) -> ttk.Style:
    """Configure the dark-theme ttk styles and Tk option database."""
    root.configure(bg=COLORS["bg"])
    style = ttk.Style(root)
    style.theme_use("clam")

    scale = display_scale(root)
    row_height = max(26, int(SPACING["row"] * scale))
    pad_y = max(5, int(SPACING["s"] * scale))
    pad_x = max(8, int(SPACING["m"] * scale))

    # Tk-level defaults for Combobox dropdown popups, Text, Listbox, Menu
    root.option_add("*TCombobox*Listbox.background", COLORS["elevated"])
    root.option_add("*TCombobox*Listbox.foreground", COLORS["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", COLORS["primary"])
    root.option_add("*TCombobox*Listbox.selectForeground", COLORS["text"])
    root.option_add("*TCombobox*Listbox.font", FONT)

    # --- Frames -------------------------------------------------------------
    style.configure("TFrame", background=COLORS["bg"])
    style.configure("Surface.TFrame", background=COLORS["surface"])
    style.configure("Elevated.TFrame", background=COLORS["elevated"])
    style.configure("Nav.TFrame", background=COLORS["nav"])
    style.configure("Header.TFrame", background=COLORS["nav"])
    style.configure("Card.TFrame", background=COLORS["surface"])
    style.configure("Border.TFrame", background=COLORS["border"])
    style.configure("Muted.TFrame", background=COLORS["surface"])

    # --- Labels -------------------------------------------------------------
    style.configure("TLabel", background=COLORS["bg"], foreground=COLORS["text"], font=FONT)
    style.configure(
        "Surface.TLabel", background=COLORS["surface"], foreground=COLORS["text"], font=FONT
    )
    style.configure(
        "Elevated.TLabel", background=COLORS["elevated"], foreground=COLORS["text"], font=FONT
    )
    style.configure("Header.TLabel", background=COLORS["nav"], foreground=COLORS["text"], font=FONT)
    style.configure(
        "HeaderSecondary.TLabel",
        background=COLORS["nav"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL,
    )
    style.configure(
        "Title.TLabel", background=COLORS["bg"], foreground=COLORS["text"], font=FONT_H1
    )
    style.configure(
        "Heading.TLabel", background=COLORS["surface"], foreground=COLORS["text"], font=FONT_H2
    )
    style.configure(
        "Section.TLabel", background=COLORS["bg"], foreground=COLORS["text"], font=FONT_H2
    )
    style.configure(
        "Secondary.TLabel",
        background=COLORS["bg"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL,
    )
    style.configure(
        "SurfaceSecondary.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL,
    )
    style.configure(
        "Muted.TLabel", background=COLORS["bg"], foreground=COLORS["muted"], font=FONT_SMALL
    )
    style.configure(
        "Mono.TLabel", background=COLORS["surface"], foreground=COLORS["text"], font=FONT_MONO
    )
    style.configure(
        "Success.TLabel", background=COLORS["surface"], foreground=COLORS["success"], font=FONT_BOLD
    )
    style.configure(
        "Warning.TLabel", background=COLORS["surface"], foreground=COLORS["warning"], font=FONT_BOLD
    )
    style.configure(
        "Error.TLabel", background=COLORS["surface"], foreground=COLORS["error"], font=FONT_BOLD
    )
    style.configure(
        "Danger.TLabel", background=COLORS["bg"], foreground=COLORS["error"], font=FONT_BOLD
    )
    style.configure(
        "Safety.TLabel", background=COLORS["bg"], foreground=COLORS["warning"], font=FONT_SMALL_BOLD
    )

    # --- Sidebar Labels -----------------------------------------------------
    style.configure(
        "NavTitle.TLabel",
        background=COLORS["nav"],
        foreground=COLORS["text"],
        font=("Segoe UI", 13, "bold"),
    )
    style.configure(
        "NavSub.TLabel", background=COLORS["nav"], foreground=COLORS["accent_hi"], font=FONT_SMALL
    )
    style.configure(
        "NavGroup.TLabel",
        background=COLORS["nav"],
        foreground=COLORS["muted"],
        font=("Segoe UI", 8, "bold"),
    )
    style.configure(
        "NavFooter.TLabel", background=COLORS["nav"], foreground=COLORS["muted"], font=FONT_SMALL
    )

    # --- Cards --------------------------------------------------------------
    style.configure(
        "CardTitle.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL_BOLD,
    )
    style.configure(
        "CardValue.TLabel", background=COLORS["surface"], foreground=COLORS["text"], font=FONT_H2
    )
    style.configure(
        "CardKPI.TLabel", background=COLORS["surface"], foreground=COLORS["text"], font=FONT_KPI
    )
    style.configure(
        "CardKPISuccess.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["success"],
        font=FONT_KPI,
    )
    style.configure(
        "CardKPIWarning.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["warning"],
        font=FONT_KPI,
    )
    style.configure(
        "CardKPIError.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["error"],
        font=FONT_KPI,
    )
    style.configure(
        "CardKPIInfo.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["accent_hi"],
        font=FONT_KPI,
    )
    style.configure(
        "CardNote.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL,
    )

    # --- Buttons (eliminate native grey Windows chrome) ---------------------
    style.configure(
        "TButton",
        font=FONT,
        padding=(pad_x, pad_y - 1),
        background=COLORS["elevated"],
        foreground=COLORS["text"],
        bordercolor=COLORS["border"],
        lightcolor=COLORS["elevated"],
        darkcolor=COLORS["elevated"],
        focuscolor=COLORS["border"],
        borderwidth=1,
        relief="flat",
    )
    style.map(
        "TButton",
        background=[
            ("active", COLORS["border"]),
            ("pressed", COLORS["nav_active"]),
            ("disabled", COLORS["surface"]),
        ],
        foreground=[("disabled", COLORS["muted"])],
        bordercolor=[("focus", COLORS["accent_hi"]), ("active", COLORS["muted"])],
    )

    style.configure(
        "Primary.TButton",
        font=FONT_BOLD,
        padding=(pad_x + 2, pad_y - 1),
        background=COLORS["primary"],
        foreground="#FFFFFF",
        bordercolor=COLORS["primary"],
        lightcolor=COLORS["primary"],
        darkcolor=COLORS["primary"],
        focuscolor=COLORS["accent_hi"],
        borderwidth=1,
        relief="flat",
    )
    style.map(
        "Primary.TButton",
        background=[
            ("active", COLORS["primary_hover"]),
            ("pressed", "#1E40AF"),
            ("disabled", COLORS["elevated"]),
        ],
        foreground=[("disabled", COLORS["muted"])],
        bordercolor=[("disabled", COLORS["border"])],
    )

    style.configure(
        "Danger.TButton",
        font=FONT_BOLD,
        padding=(pad_x + 2, pad_y - 1),
        background=COLORS["error"],
        foreground="#FFFFFF",
        bordercolor=COLORS["error"],
        lightcolor=COLORS["error"],
        darkcolor=COLORS["error"],
        focuscolor=COLORS["error"],
        borderwidth=1,
        relief="flat",
    )
    style.map(
        "Danger.TButton",
        background=[("active", "#DC2626"), ("disabled", COLORS["elevated"])],
        foreground=[("disabled", COLORS["muted"])],
    )

    style.configure(
        "Ghost.TButton",
        font=FONT,
        padding=(pad_x, pad_y - 1),
        background=COLORS["surface"],
        foreground=COLORS["text_secondary"],
        bordercolor=COLORS["border"],
        borderwidth=1,
        relief="flat",
    )
    style.map(
        "Ghost.TButton",
        background=[("active", COLORS["elevated"])],
        foreground=[("active", COLORS["text"])],
    )

    # --- Inputs -------------------------------------------------------------
    style.configure(
        "TEntry",
        font=FONT,
        padding=(pad_x, 5),
        fieldbackground=COLORS["elevated"],
        foreground=COLORS["text"],
        insertcolor=COLORS["text"],
        bordercolor=COLORS["border"],
        lightcolor=COLORS["border"],
        darkcolor=COLORS["border"],
    )
    style.map(
        "TEntry",
        fieldbackground=[("readonly", COLORS["surface"]), ("disabled", COLORS["bg"])],
        foreground=[("disabled", COLORS["muted"])],
        bordercolor=[("focus", COLORS["accent_hi"])],
    )

    style.configure(
        "TCombobox",
        font=FONT,
        padding=(pad_x, 5),
        fieldbackground=COLORS["elevated"],
        background=COLORS["elevated"],
        foreground=COLORS["text"],
        arrowcolor=COLORS["text_secondary"],
        bordercolor=COLORS["border"],
        lightcolor=COLORS["border"],
        darkcolor=COLORS["border"],
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", COLORS["elevated"]), ("disabled", COLORS["surface"])],
        foreground=[("readonly", COLORS["text"]), ("disabled", COLORS["muted"])],
        background=[("active", COLORS["border"])],
        bordercolor=[("focus", COLORS["accent_hi"])],
    )

    style.configure(
        "TCheckbutton",
        background=COLORS["bg"],
        foreground=COLORS["text"],
        font=FONT,
        indicatorbackground=COLORS["elevated"],
        indicatorforeground=COLORS["accent_hi"],
    )
    style.map(
        "TCheckbutton",
        background=[("active", COLORS["bg"])],
        indicatorbackground=[("selected", COLORS["primary"])],
    )
    style.configure(
        "Surface.TCheckbutton",
        background=COLORS["surface"],
        foreground=COLORS["text"],
        font=FONT,
        indicatorbackground=COLORS["elevated"],
        indicatorforeground=COLORS["accent_hi"],
    )
    style.configure(
        "TRadiobutton",
        background=COLORS["bg"],
        foreground=COLORS["text"],
        font=FONT,
        indicatorbackground=COLORS["elevated"],
    )

    style.configure(
        "TLabelframe",
        background=COLORS["surface"],
        bordercolor=COLORS["border"],
        relief="solid",
        borderwidth=1,
    )
    style.configure(
        "TLabelframe.Label",
        background=COLORS["surface"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL_BOLD,
    )
    style.configure(
        "Surface.TLabelframe", background=COLORS["surface"], bordercolor=COLORS["border"]
    )
    style.configure(
        "Surface.TLabelframe.Label",
        background=COLORS["surface"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL_BOLD,
    )

    # --- Tables -------------------------------------------------------------
    style.configure(
        "Treeview",
        background=COLORS["surface"],
        fieldbackground=COLORS["surface"],
        foreground=COLORS["text"],
        font=FONT,
        rowheight=row_height,
        borderwidth=0,
        relief="flat",
    )
    style.configure(
        "Treeview.Heading",
        background=COLORS["elevated"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL_BOLD,
        relief="flat",
        borderwidth=0,
        padding=(pad_x, pad_y - 2),
    )
    style.map("Treeview.Heading", background=[("active", COLORS["border"])])
    style.map(
        "Treeview",
        background=[("selected", COLORS["primary"])],
        foreground=[("selected", "#FFFFFF")],
    )

    # --- Notebooks ----------------------------------------------------------
    style.configure(
        "TNotebook",
        background=COLORS["bg"],
        borderwidth=0,
        tabmargins=(0, 0, 0, 0),
    )
    style.configure(
        "TNotebook.Tab",
        background=COLORS["surface"],
        foreground=COLORS["text_secondary"],
        font=FONT,
        padding=(pad_x + 4, pad_y - 1),
        borderwidth=0,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", COLORS["elevated"]), ("active", COLORS["nav_hover"])],
        foreground=[("selected", COLORS["text"]), ("active", COLORS["text"])],
    )

    # --- Progress & Scrollbars ----------------------------------------------
    style.configure(
        "TProgressbar",
        background=COLORS["primary"],
        troughcolor=COLORS["elevated"],
        bordercolor=COLORS["border"],
        lightcolor=COLORS["primary"],
        darkcolor=COLORS["primary"],
        thickness=max(8, int(10 * scale)),
    )
    style.configure(
        "TScrollbar",
        background=COLORS["elevated"],
        troughcolor=COLORS["bg"],
        bordercolor=COLORS["bg"],
        arrowcolor=COLORS["text_secondary"],
        relief="flat",
    )
    style.map("TScrollbar", background=[("active", COLORS["border"])])
    style.configure("TSeparator", background=COLORS["border"])

    # --- Chips (status pills) ----------------------------------------------
    style.configure(
        "Chip.TLabel",
        background=COLORS["chip_bg"],
        foreground=COLORS["text"],
        font=FONT_SMALL_BOLD,
        padding=(10, 4),
    )
    style.configure(
        "ChipSuccess.TLabel",
        background=COLORS["success_bg"],
        foreground=COLORS["success"],
        font=FONT_SMALL_BOLD,
        padding=(10, 4),
    )
    style.configure(
        "ChipWarning.TLabel",
        background=COLORS["warning_bg"],
        foreground=COLORS["warning"],
        font=FONT_SMALL_BOLD,
        padding=(10, 4),
    )
    style.configure(
        "ChipError.TLabel",
        background=COLORS["error_bg"],
        foreground=COLORS["error"],
        font=FONT_SMALL_BOLD,
        padding=(10, 4),
    )
    style.configure(
        "ChipInfo.TLabel",
        background=COLORS["info_bg"],
        foreground=COLORS["accent_hi"],
        font=FONT_SMALL_BOLD,
        padding=(10, 4),
    )
    style.configure(
        "ChipNeutral.TLabel",
        background=COLORS["chip_bg"],
        foreground=COLORS["text_secondary"],
        font=FONT_SMALL_BOLD,
        padding=(10, 4),
    )

    return style


def apply_dark_surface_recursive(widget: tk.Misc) -> None:
    """Restyle legacy raw Tk widgets (Text, Listbox, Frame, Label) to match the dark theme."""
    try:
        children = widget.winfo_children()
    except tk.TclError:
        return
    for child in children:
        if isinstance(child, tk.Text):
            child.configure(
                background=COLORS["surface"],
                foreground=COLORS["text"],
                insertbackground=COLORS["text"],
                selectbackground=COLORS["primary"],
                selectforeground="#FFFFFF",
                highlightthickness=1,
                highlightbackground=COLORS["border"],
                relief="flat",
            )
        elif isinstance(child, tk.Listbox):
            child.configure(
                background=COLORS["surface"],
                foreground=COLORS["text"],
                selectbackground=COLORS["primary"],
                selectforeground="#FFFFFF",
                highlightthickness=1,
                highlightbackground=COLORS["border"],
                relief="flat",
            )
        elif isinstance(child, tk.Canvas) and child.cget("background") in (
            "SystemButtonFace",
            "#ffffff",
            "#eef2f6",
            "#F1F5F9",
        ):
            child.configure(background=COLORS["bg"], highlightthickness=0)
        elif isinstance(child, (ttk.Label, tk.Label)):
            try:
                fg = str(child.cget("foreground")).lower()
            except tk.TclError:
                fg = ""
            if fg in ("#17324d", "#0e2a47", "#20364a", "#1e293b", "#0f172a", "#0b2239"):
                child.configure(foreground=COLORS["text"])
            elif fg in ("#0052cc", "#1d4ed8", "#2563eb", "#0066cc"):
                child.configure(foreground=COLORS["accent_hi"])
            elif fg in ("#5a6b7c", "#475569", "#334155"):
                child.configure(foreground=COLORS["text_secondary"])
            if isinstance(child, tk.Label):
                try:
                    bg = str(child.cget("background")).lower()
                    if bg in ("#ffffff", "#eef2f6", "#f1f5f9", "systembuttonface"):
                        child.configure(background=COLORS["bg"])
                except tk.TclError:
                    pass
        apply_dark_surface_recursive(child)


CHIP_STYLE: dict[str, str] = {
    "success": "ChipSuccess.TLabel",
    "warning": "ChipWarning.TLabel",
    "error": "ChipError.TLabel",
    "info": "ChipInfo.TLabel",
    "neutral": "ChipNeutral.TLabel",
    "default": "Chip.TLabel",
}
