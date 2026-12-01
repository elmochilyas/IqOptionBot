"""Reusable presentation components for the research workstation.

Every component here is presentation-only: it renders values it is given and
never reaches into a service, never starts work and never holds business state.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from tkinter import ttk
from typing import Any

from iqoption_research.desktop.theme import (
    CHIP_STYLE,
    COLORS,
    FONT,
    FONT_BOLD,
    SPACING,
)

TONE_STYLE = {
    "success": "Success.TLabel",
    "warning": "Warning.TLabel",
    "error": "Error.TLabel",
    "neutral": "TLabel",
    "info": "TLabel",
}

KPI_TONE_STYLE = {
    "success": "CardKPISuccess.TLabel",
    "warning": "CardKPIWarning.TLabel",
    "error": "CardKPIError.TLabel",
    "info": "CardKPIInfo.TLabel",
    "neutral": "CardKPI.TLabel",
}


def unknown(value: Any) -> str:
    """Render an absent value honestly rather than as zero."""
    return "Unknown" if value is None else str(value)


class CardFrame(tk.Frame):
    """Dark card container with a crisp 1px #263449 border."""

    def __init__(self, parent: tk.Misc, *, padding: int = SPACING["card"]) -> None:
        super().__init__(
            parent,
            bg=COLORS["surface"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["border"],
            bd=0,
        )
        self.body = ttk.Frame(self, style="Surface.TFrame", padding=padding)
        self.body.pack(fill="both", expand=True)


class NavItem(tk.Frame):
    """Custom dark sidebar navigation item with monochrome icon, hover, and active indicator."""

    def __init__(
        self,
        parent: tk.Misc,
        label: str,
        icon: str,
        command: Callable[[], None],
    ) -> None:
        super().__init__(parent, bg=COLORS["nav"], cursor="hand2", bd=0, highlightthickness=0)
        self._command = command
        self._active = False

        self._indicator = tk.Frame(self, bg=COLORS["nav"], width=3)
        self._indicator.pack(side="left", fill="y")

        self._inner = tk.Frame(self, bg=COLORS["nav"], padx=12, pady=9)
        self._inner.pack(side="left", fill="both", expand=True)

        self._icon = tk.Label(
            self._inner,
            text=icon,
            bg=COLORS["nav"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 11, "normal"),
            width=2,
            anchor="w",
        )
        self._icon.pack(side="left")

        self._text = tk.Label(
            self._inner,
            text=label,
            bg=COLORS["nav"],
            fg=COLORS["text_on_nav"],
            font=FONT,
            anchor="w",
        )
        self._text.pack(side="left", fill="x", expand=True)

        for w in (self, self._indicator, self._inner, self._icon, self._text):
            w.bind("<Button-1>", self._on_click)
            w.bind("<Enter>", self._on_enter)
            w.bind("<Leave>", self._on_leave)

    def _on_click(self, _event: object = None) -> None:
        self._command()

    def _on_enter(self, _event: object = None) -> None:
        if not self._active:
            self._paint(
                COLORS["nav_hover"], COLORS["nav_hover"], COLORS["text"], COLORS["accent_hi"]
            )

    def _on_leave(self, _event: object = None) -> None:
        self.set_active(self._active)

    def _paint(self, bg: str, ind: str, fg: str, icon_fg: str, bold: bool = False) -> None:
        self.configure(bg=bg)
        self._inner.configure(bg=bg)
        self._indicator.configure(bg=ind)
        self._text.configure(bg=bg, fg=fg, font=FONT_BOLD if bold else FONT)
        self._icon.configure(bg=bg, fg=icon_fg)

    def set_active(self, active: bool) -> None:
        self._active = active
        if active:
            self._paint(
                COLORS["nav_active"],
                COLORS["primary"],
                COLORS["text_on_nav_active"],
                COLORS["accent_hi"],
                bold=True,
            )
        else:
            self._paint(
                COLORS["nav"],
                COLORS["nav"],
                COLORS["text_on_nav"],
                COLORS["text_secondary"],
                bold=False,
            )


class KPICard(tk.Frame):
    """Primary dark KPI card with icon, label, large 29px value, and supporting line."""

    def __init__(
        self,
        parent: tk.Misc,
        title: str,
        icon: str = "•",
        *,
        tone: str = "neutral",
        compact: bool = False,
    ) -> None:
        super().__init__(
            parent,
            bg=COLORS["surface"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            bd=0,
        )
        self._tone = tone
        self._compact = compact
        inner = ttk.Frame(
            self,
            style="Surface.TFrame",
            padding=(SPACING["m"], SPACING["s"]) if compact else SPACING["card"],
        )
        inner.pack(fill="both", expand=True)

        top = ttk.Frame(inner, style="Surface.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text=icon, style="CardTitle.TLabel").pack(side="left", padx=(0, 6))
        self._title = ttk.Label(top, text=title.upper(), style="CardTitle.TLabel")
        self._title.pack(side="left")

        val_style = "Heading.TLabel" if compact else KPI_TONE_STYLE.get(tone, "CardKPI.TLabel")
        self._value = ttk.Label(inner, text="—", style=val_style)
        self._value.pack(
            anchor="w",
            pady=(SPACING["xs"], 2) if compact else (SPACING["s"], SPACING["xs"]),
        )

        self._note = ttk.Label(inner, text="", style="CardNote.TLabel", wraplength=210)
        self._note.pack(anchor="w")

    def set(
        self,
        *,
        value: Any = None,
        note: str | None = None,
        tone: str | None = None,
    ) -> None:
        if value is not None:
            self._value.configure(text=str(value))
        if note is not None:
            self._note.configure(text=note)
        if tone is not None:
            self._tone = tone
        if self._compact:
            self._value.configure(style=TONE_STYLE.get(self._tone, "Heading.TLabel"))
        else:
            self._value.configure(style=KPI_TONE_STYLE.get(self._tone, "CardKPI.TLabel"))


class StatusCard(ttk.Frame):
    """A single metric card: title, value, optional note."""

    def __init__(self, parent: tk.Misc, title: str = "", *, tone: str = "neutral") -> None:
        super().__init__(parent, style="Card.TFrame", padding=SPACING["card"])
        self._title = ttk.Label(self, text=title, style="CardTitle.TLabel")
        self._title.pack(anchor="w")
        self._value = ttk.Label(self, text="—", style="CardValue.TLabel")
        self._value.pack(anchor="w", pady=(SPACING["xs"], 0))
        self._note = ttk.Label(self, text="", style="CardNote.TLabel", wraplength=220)
        self._note.pack(anchor="w")
        self._tone = tone

    def set(
        self,
        *,
        title: str | None = None,
        value: Any = None,
        note: str | None = None,
        tone: str | None = None,
    ) -> None:
        if title is not None:
            self._title.configure(text=title)
        if value is not None:
            self._value.configure(text=str(value))
        if note is not None:
            self._note.configure(text=note)
        if tone is not None:
            self._tone = tone
        self._value.configure(style=TONE_STYLE.get(self._tone, "CardValue.TLabel"))


class StatusChip(ttk.Frame):
    """A pill showing one labelled state."""

    def __init__(self, parent: tk.Misc, label: str = "", state: str = "neutral") -> None:
        super().__init__(parent, style="TFrame")
        self._label = ttk.Label(self, text=label, style=CHIP_STYLE.get(state, "Chip.TLabel"))
        self._label.pack()

    def set(self, label: str, state: str = "neutral") -> None:
        self._label.configure(text=label, style=CHIP_STYLE.get(state, "Chip.TLabel"))


class SectionHeader(ttk.Frame):
    """Workspace title with an optional subtitle line."""

    def __init__(self, parent: tk.Misc, title: str, subtitle: str = "") -> None:
        super().__init__(parent, style="TFrame")
        ttk.Label(self, text=title, style="Title.TLabel").pack(anchor="w")
        self._subtitle = ttk.Label(self, text=subtitle, style="Secondary.TLabel", wraplength=1100)
        self._subtitle.pack(anchor="w", pady=(SPACING["xs"], 0))

    def set_subtitle(self, subtitle: str) -> None:
        self._subtitle.configure(text=subtitle)


class EmptyState(ttk.Frame):
    """Placeholder shown when a table or view has nothing to display."""

    def __init__(self, parent: tk.Misc, title: str, hint: str = "") -> None:
        super().__init__(parent, style="Muted.TFrame", padding=SPACING["l"])
        self._title = ttk.Label(self, text=title, style="Surface.TLabel")
        self._title.pack(anchor="w")
        self._hint = ttk.Label(self, text=hint, style="SurfaceSecondary.TLabel", wraplength=700)
        self._hint.pack(anchor="w", pady=(SPACING["xs"], 0))

    def set(self, title: str, hint: str = "") -> None:
        self._title.configure(text=title)
        self._hint.configure(text=hint)


class ProgressPanel(ttk.Frame):
    """Labelled progress bar with an elapsed/target caption."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, style="TFrame")
        self._caption = ttk.Label(self, text="", style="Secondary.TLabel")
        self._caption.pack(anchor="w")
        self._bar = ttk.Progressbar(self, maximum=100)
        self._bar.pack(fill="x", pady=(SPACING["xs"], 0))
        self._bar.configure(value=0)

    def set(self, caption: str, percent: float | None) -> None:
        self._caption.configure(text=caption)
        if percent is None:
            self._bar.configure(mode="indeterminate")
            if str(self._bar.cget("mode")) != "indeterminate":
                self._bar.start(12)
        else:
            self._bar.configure(mode="determinate", value=max(0.0, min(100.0, percent)))


class ErrorBanner(ttk.Frame):
    """Non-modal failure display with an optional expandable detail."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, style="TFrame")
        self._message = ttk.Label(self, text="", style="Error.TLabel", wraplength=900)
        self._message.pack(anchor="w")
        self._detail = ttk.Label(self, text="", style="Secondary.TLabel", wraplength=900)
        self._detail.pack(anchor="w", pady=(SPACING["xs"], 0))
        self.hide()

    def show(self, message: str, detail: str = "") -> None:
        self._message.configure(text=message)
        self._detail.configure(text=detail)
        self.pack(fill="x", pady=(0, SPACING["s"]))

    def hide(self) -> None:
        self.pack_forget()


class Field(ttk.Frame):
    """Label / control row with an optional validation message below."""

    def __init__(
        self, parent: tk.Misc, label: str, control: tk.Widget, *, label_width: int = 22
    ) -> None:
        super().__init__(parent, style="TFrame")
        ttk.Label(self, text=label, style="TLabel", width=label_width, anchor="w").pack(
            side="left", padx=(0, SPACING["s"])
        )
        self._control = control
        control.pack(side="left", fill="x", expand=True)
        self._validation = ttk.Label(self, text="", style="Secondary.TLabel", wraplength=520)

    def set_validation(self, message: str, tone: str = "neutral") -> None:
        self._validation.configure(text=message)
        style = {"error": "Error.TLabel", "warning": "Warning.TLabel"}.get(tone, "Secondary.TLabel")
        self._validation.configure(style=style)
        if message:
            self._validation.pack(fill="x", pady=(2, 0))


class DataTable(ttk.Frame):
    """Sortable, searchable table with an empty state.

    columns: sequence of ``(id, heading, width)``.
    rows: sequence of ``dict`` keyed by column id (missing keys render as ``""``).
    """

    def __init__(
        self,
        parent: tk.Misc,
        columns: Sequence[tuple[str, str, int]],
        *,
        searchable: bool = True,
        search_label: str = "Search:",
        filter_column: str | None = None,
        filter_label: str = "Filter:",
        show_count: bool = True,
        empty_title: str = "Nothing here yet",
        empty_hint: str = "",
        on_select: Callable[[dict[str, Any]], None] | None = None,
        row_height: int | None = None,
        height: int | None = None,
        horizontal_scroll: bool = False,
    ) -> None:
        super().__init__(parent, style="TFrame")
        self._columns = list(columns)
        self._on_select = on_select
        self._filter_column = filter_column
        self._show_count = show_count
        self._rows: list[dict[str, Any]] = []
        self._visible: list[dict[str, Any]] = []

        self._search: ttk.Entry | None = None
        self._filter_combo: ttk.Combobox | None = None
        self._count_label: ttk.Label | None = None
        if searchable or filter_column is not None or show_count:
            bar = ttk.Frame(self, style="TFrame")
            bar.pack(fill="x", pady=(0, SPACING["xs"]))
            if searchable:
                ttk.Label(bar, text=search_label, style="Secondary.TLabel").pack(
                    side="left", padx=(0, SPACING["xs"])
                )
                self._search = ttk.Entry(bar)
                self._search.pack(side="left", fill="x", expand=True)
                self._search.bind("<KeyRelease>", lambda _e: self._apply_filter())
                ttk.Button(bar, text="Clear", command=self._clear_search).pack(
                    side="left", padx=(SPACING["xs"], SPACING["s"])
                )
            if filter_column is not None:
                ttk.Label(bar, text=filter_label, style="Secondary.TLabel").pack(
                    side="left", padx=(0, SPACING["xs"])
                )
                self._filter_combo = ttk.Combobox(bar, state="readonly", width=22, values=["All"])
                self._filter_combo.set("All")
                self._filter_combo.pack(side="left", padx=(0, SPACING["s"]))
                self._filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_filter())
            if show_count:
                self._count_label = ttk.Label(bar, text="0 of 0", style="Secondary.TLabel")
                self._count_label.pack(side="right")

        body = ttk.Frame(self, style="TFrame")
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        ids = [c[0] for c in self._columns]
        tree_kwargs: dict[str, Any] = {
            "columns": ids,
            "show": "headings",
            "selectmode": "browse",
        }
        if height is not None:
            tree_kwargs["height"] = height
        self._tree = ttk.Treeview(body, **tree_kwargs)
        if row_height is not None:
            ttk.Style(self).configure("Treeview", rowheight=row_height)
        for col_id, heading, width in self._columns:
            self._tree.heading(col_id, text=heading, command=self._make_sort_cmd(col_id))
            self._tree.column(
                col_id,
                width=width,
                minwidth=min(width, 60),
                anchor="w",
                stretch=not horizontal_scroll,
            )
        scroll_y = ttk.Scrollbar(body, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=scroll_y.set)
        self._tree.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        if horizontal_scroll:
            scroll_x = ttk.Scrollbar(body, orient="horizontal", command=self._tree.xview)
            self._tree.configure(xscrollcommand=scroll_x.set)
            scroll_x.grid(row=1, column=0, sticky="ew")
        if self._on_select is not None:
            self._tree.bind("<<TreeviewSelect>>", self._on_select_event)

        self._empty = EmptyState(body, empty_title, empty_hint)
        self._sort_column: str | None = None
        self._sort_descending = False
        self._filter = ""

    # --- public API -------------------------------------------------------
    def set_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        self._rows = [dict(r) for r in rows]
        if self._filter_combo is not None and self._filter_column is not None:
            current = self._filter_combo.get() or "All"
            vals = sorted({
                str(r.get(self._filter_column, "")).strip()
                for r in self._rows
                if r.get(self._filter_column)
            })
            options = ["All", *vals]
            self._filter_combo.configure(values=options)
            self._filter_combo.set(current if current in options else "All")
        self._apply_filter()

    def rows(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def selected(self) -> dict[str, Any] | None:
        selection = self._tree.selection()
        if not selection:
            return None
        try:
            index = int(selection[0].rsplit("_", 1)[-1].lstrip("r"))
        except ValueError:
            return None
        if 0 <= index < len(self._visible):
            return dict(self._visible[index])
        return None

    def select_row(self, key: str, value: Any) -> bool:
        """Select the first visible row where ``row.get(key) == value``."""
        for index, row in enumerate(self._visible):
            if row.get(key) == value:
                iid = f"r{index}"
                self._tree.selection_set(iid)
                self._tree.focus(iid)
                self._tree.see(iid)
                if self._on_select is not None:
                    self._on_select(dict(row))
                return True
        return False

    # --- internals --------------------------------------------------------
    def _clear_search(self) -> None:
        if self._search is not None:
            self._search.delete(0, "end")
        if self._filter_combo is not None:
            self._filter_combo.set("All")
        self._apply_filter()

    def _apply_filter(self) -> None:
        query = self._search.get().strip().lower() if self._search is not None else ""
        selected_filter = self._filter_combo.get() if self._filter_combo is not None else "All"
        visible = [
            r
            for r in self._rows
            if (
                not query
                or any(query in str(r.get(cid, "")).lower() for cid, _, _ in self._columns)
                or query in str(r.get("_search_blob", "")).lower()
            )
            and (
                self._filter_column is None
                or selected_filter in ("", "All")
                or str(r.get(self._filter_column, "")) == selected_filter
            )
        ]
        if self._sort_column:
            key = self._sort_column
            sort_key = f"_{key}_sort"
            visible.sort(
                key=lambda r: (
                    r.get(sort_key, r.get(key)) is None,
                    r.get(sort_key) if sort_key in r else str(r.get(key, "")).lower(),
                ),
                reverse=self._sort_descending,
            )
        self._tree.delete(*self._tree.get_children())
        for index, row in enumerate(visible):
            self._tree.insert(
                "",
                "end",
                iid=f"r{index}",
                values=[row.get(cid, "") for cid, _, _ in self._columns],
            )
        self._visible = visible
        if self._count_label is not None:
            self._count_label.configure(text=f"Showing {len(visible)} of {len(self._rows)}")
        if visible:
            self._empty.grid_forget()
        else:
            self._empty.grid(row=0, column=0, sticky="nsew")

    def _make_sort_cmd(self, column: str) -> Callable[[], None]:
        return lambda: self._sort_by(column)

    def _sort_by(self, column: str) -> None:
        if self._sort_column == column:
            self._sort_descending = not self._sort_descending
        else:
            self._sort_column, self._sort_descending = column, False
        self._apply_filter()

    def _on_select_event(self, _event: object) -> None:
        if self._on_select is None:
            return
        row = self.selected()
        if row is not None:
            self._on_select(row)


def confirm(
    parent: tk.Misc,
    *,
    title: str,
    body: str,
    confirm_label: str,
    cancel_label: str = "Cancel",
    danger: bool = False,
) -> bool:
    """Modal dialog that requires an explicit, deliberately worded action.

    Used for every Start and for Stop/Cancel during an active session, so that
    authorisation is an operator decision and never a default.
    """
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.transient(parent.winfo_toplevel())
    dialog.resizable(False, False)
    dialog.configure(bg=COLORS["surface"])

    frame = ttk.Frame(dialog, style="Surface.TFrame", padding=SPACING["l"])
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text=title, style="Heading.TLabel", wraplength=460).pack(anchor="w")
    ttk.Label(frame, text=body, style="Surface.TLabel", wraplength=460).pack(
        anchor="w", pady=(SPACING["m"], SPACING["l"])
    )

    result = {"ok": False}

    def accept() -> None:
        result["ok"] = True
        dialog.destroy()

    def decline() -> None:
        dialog.destroy()

    actions = ttk.Frame(frame, style="Surface.TFrame")
    actions.pack(fill="x")
    style = "Danger.TButton" if danger else "Primary.TButton"
    ttk.Button(actions, text=confirm_label, style=style, command=accept).pack(side="right")
    ttk.Button(actions, text=cancel_label, command=decline).pack(
        side="right", padx=(0, SPACING["s"])
    )

    dialog.protocol("WM_DELETE_WINDOW", decline)
    dialog.grab_set()
    dialog.wait_window()
    return bool(result["ok"])
