"""Launch the real Tk research workstation and capture per-workspace screenshots.

Usage:
    python scripts/capture_ui.py --phase before
    python scripts/capture_ui.py --phase after --width 1920 --height 1080

Offline only: the dashboard performs no broker connection at startup.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import tkinter as tk  # noqa: E402
from PIL import ImageGrab  # noqa: E402
from tkinter import ttk  # noqa: E402

from iqoption_research.desktop.app import Dashboard  # noqa: E402


def pump(root: tk.Misc, seconds: float) -> None:
    """Let Tk process events (including `after` callbacks) for a while."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        root.update()
        root.update_idletasks()
        time.sleep(0.02)


def slug(text: str) -> str:
    keep = [c.lower() if (c.isalnum() or c in " -_") else "" for c in text]
    return "_".join("".join(keep).split()) or "tab"


def find_notebooks(widget: tk.Misc, found: list[ttk.Notebook] | None = None) -> list[ttk.Notebook]:
    found = [] if found is None else found
    for child in widget.winfo_children():
        if isinstance(child, ttk.Notebook):
            found.append(child)
        find_notebooks(child, found)
    return found


def select_tab(notebook: ttk.Notebook, label: str) -> bool:
    for tab_id in notebook.tabs():
        if notebook.tab(tab_id, "text").strip() == label:
            notebook.select(tab_id)
            return True
    return False


def grab(root: tk.Tk, path: Path) -> None:
    import ctypes
    from ctypes import wintypes
    from PIL import Image

    root.update()
    root.update_idletasks()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        hwnd = root.winfo_id()
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        w, h = rect.right - rect.left, rect.bottom - rect.top
        if w > 0 and h > 0:
            hdc_win = user32.GetWindowDC(hwnd)
            hdc_mem = gdi32.CreateCompatibleDC(hdc_win)
            hbmp = gdi32.CreateCompatibleBitmap(hdc_win, w, h)
            old = gdi32.SelectObject(hdc_mem, hbmp)
            ok = user32.PrintWindow(hwnd, hdc_mem, 2)
            if ok:
                class BITMAPINFOHEADER(ctypes.Structure):
                    _fields_ = [
                        ("biSize", wintypes.DWORD),
                        ("biWidth", wintypes.LONG),
                        ("biHeight", wintypes.LONG),
                        ("biPlanes", wintypes.WORD),
                        ("biBitCount", wintypes.WORD),
                        ("biCompression", wintypes.DWORD),
                        ("biSizeImage", wintypes.DWORD),
                        ("biXPelsPerMeter", wintypes.LONG),
                        ("biYPelsPerMeter", wintypes.LONG),
                        ("biClrUsed", wintypes.DWORD),
                        ("biClrImportant", wintypes.DWORD),
                    ]
                bmi = BITMAPINFOHEADER()
                bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
                bmi.biWidth = w
                bmi.biHeight = -h
                bmi.biPlanes = 1
                bmi.biBitCount = 32
                buf = ctypes.create_string_buffer(w * h * 4)
                gdi32.GetDIBits(hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), 0)
                img = Image.frombuffer("RGBA", (w, h), buf, "raw", "BGRA", 0, 1).convert("RGB")
                img.save(path)
                gdi32.SelectObject(hdc_mem, old)
                gdi32.DeleteObject(hbmp)
                gdi32.DeleteDC(hdc_mem)
                user32.ReleaseDC(hwnd, hdc_win)
                return
            gdi32.SelectObject(hdc_mem, old)
            gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(hwnd, hdc_win)
    except Exception:
        pass
    x, y = root.winfo_rootx(), root.winfo_rooty()
    image = ImageGrab.grab(bbox=(x, y, x + root.winfo_width(), y + root.winfo_height()))
    image.save(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="after", choices=("before", "after"))
    parser.add_argument("--width", type=int, default=1366)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "screenshots"))
    args = parser.parse_args()

    out_dir = Path(args.out) / args.phase
    out_dir.mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    root.geometry(f"{args.width}x{args.height}+20+20")
    try:
        dashboard = Dashboard(root, REPO_ROOT)
    except Exception as exc:  # noqa: BLE001 - report, do not crash the capture
        print(f"Dashboard failed to build: {type(exc).__name__}: {exc}")
        return 1

    pump(root, 2.5)
    sections = [
        ("Overview", None),
        ("Data Collection", "Historical Backfill"),
        ("Data Collection", "Continuous Live Collection"),
        ("Data Library", None),
        ("AI Research", None),
        ("Live Testing", None),
        ("Reports", None),
        ("Accounts", None),
        ("Settings", None),
        ("Diagnostics", None),
    ]
    for index, (section, subtab) in enumerate(sections, start=1):
        dashboard.navigate(section)
        if subtab and hasattr(dashboard, "collection_notebook"):
            select_tab(dashboard.collection_notebook, subtab)
        pump(root, 0.8)
        label = subtab or section
        name = f"{index:02d}_{slug(label)}.png"
        grab(root, out_dir / name)
        print(f"captured {name}")

    print(f"dashboard degraded panels: {sorted(getattr(dashboard, 'degraded_panels', []))}")
    root.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())