"""Entry point: python -m SegScribble [example_images_root]"""
from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from pathlib import Path

from .app import AnnotatorApp, _set_app_icon

_PACKAGE_DIR = Path(__file__).resolve().parent   # SegScribble/
_INSTALL_DIR = _PACKAGE_DIR.parent.parent         # the folder the whole app is installed into (e.g. the Desktop)
DEFAULT_ROOT = _INSTALL_DIR


def main():
    # Must be set before any window is created -- without an explicit
    # AppUserModelID, Windows groups/identifies this process's taskbar
    # button as plain "python.exe" and can show its generic icon there even
    # though WM_SETICON (via _set_app_icon below) already correctly updates
    # the window's own title-bar/Alt-Tab icon.
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SegScribble.AnnotatorTool")
        except Exception:
            pass

    root_arg = sys.argv[1] if len(sys.argv) > 1 else None
    images_root = Path(root_arg) if root_arg else DEFAULT_ROOT

    tk_root = tk.Tk()
    tk_root.update_idletasks()  # let Windows finish realizing the window before we fetch its real HWND
    _set_app_icon(tk_root)
    AnnotatorApp(tk_root, images_root)
    # Re-apply once more now that the full UI is built and the window is
    # definitely mapped -- a defensive second pass in case the first call
    # raced ahead of the OS actually registering the window with the taskbar.
    tk_root.update_idletasks()
    _set_app_icon(tk_root)
    tk_root.mainloop()


if __name__ == "__main__":
    main()
