"""Color themes for the Tkinter UI."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont, ttk

# Base size for every default-font-using widget app-wide (Tk's own default is
# usually 9) and the size+weight used for every section/panel title, kept as
# shared constants so app.py and view3d.py never drift out of sync with
# each other's title font again.
BASE_FONT_SIZE = 10
TITLE_FONT = ("TkDefaultFont", 12, "bold")


def _lighten(hex_color: str, factor: float = 0.45) -> str:
    """Blend a hex color toward white by `factor` (0 = unchanged, 1 = white)."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    r = round(r + (255 - r) * factor)
    g = round(g + (255 - g) * factor)
    b = round(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


THEMES = {
    "Light":           dict(bg="#f0f0f0", fg="#1a1a1a", field="#ffffff", sel="#0a64d6", selfg="#ffffff",
                            btn="#e1e1e1", active="#d0d8e8", border="#b0b0b0", canvas="#000000"),
    "Dark":            dict(bg="#2b2b2b", fg="#e6e6e6", field="#3a3a3a", sel="#3d6fb6", selfg="#ffffff",
                            btn="#3c3f41", active="#4b5056", border="#555555", canvas="#000000"),
    "Midnight blue":   dict(bg="#1e2533", fg="#dfe6f0", field="#2a3345", sel="#5c7cfa", selfg="#ffffff",
                            btn="#2f3a50", active="#3c4964", border="#46536d", canvas="#0b0e14"),
    "Solarized light": dict(bg="#fdf6e3", fg="#586e75", field="#eee8d5", sel="#268bd2", selfg="#fdf6e3",
                            btn="#eee8d5", active="#e4dcc4", border="#c9c1a9", canvas="#000000"),
    "Solarized dark":  dict(bg="#002b36", fg="#93a1a1", field="#073642", sel="#268bd2", selfg="#fdf6e3",
                            btn="#073642", active="#0d4a5a", border="#2a5560", canvas="#00141a"),
    "High contrast":   dict(bg="#000000", fg="#ffffff", field="#000000", sel="#ffff00", selfg="#000000",
                            btn="#1a1a1a", active="#333333", border="#ffffff", canvas="#000000"),
    "Pink Panther":    dict(bg="#f6c6d8", fg="#3d1a2b", field="#fde8f0", sel="#c2185b", selfg="#ffffff",
                            btn="#eeaac4", active="#e595b5", border="#c67797", canvas="#000000"),
    "Forest green":    dict(bg="#1f3a2b", fg="#e4f0e6", field="#294a37", sel="#5aa469", selfg="#ffffff",
                            btn="#2c513c", active="#386650", border="#4e7a60", canvas="#08120c"),
}

DEFAULT_THEME = "Light"


class ThemeManager:
    """Applies a theme to the ttk.Style plus the classic (non-ttk) widgets
    this app uses directly (tk.Canvas, tk.Scale, tk.Button swatches).
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.style = ttk.Style(root)
        self._classic_widgets = []  # widgets to re-color directly on theme change
        self.current = DEFAULT_THEME

        # Bumps every widget that uses Tk's default font (plain labels,
        # buttons, the tree, entries/spinboxes, etc.) in one place.
        try:
            tkfont.nametofont("TkDefaultFont").configure(size=BASE_FONT_SIZE)
        except tk.TclError:
            pass

    def register(self, widget) -> None:
        """Track a classic Tk widget (Canvas/Scale/Button) for re-coloring."""
        self._classic_widgets.append(widget)

    def apply(self, name: str) -> None:
        t = THEMES.get(name, THEMES[DEFAULT_THEME])
        self.current = name

        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        self.root.configure(bg=t["bg"])

        self.style.configure("TFrame", background=t["bg"])
        self.style.configure("TLabel", background=t["bg"], foreground=t["fg"])
        self.style.configure(
            "TButton", background=t["btn"], foreground=t["fg"], bordercolor=t["border"]
        )
        self.style.map(
            "TButton",
            background=[("active", t["active"])],
            foreground=[("active", t["fg"])],
        )
        self.style.configure(
            "Treeview",
            background=t["field"],
            fieldbackground=t["field"],
            foreground=t["fg"],
            bordercolor=t["border"],
        )
        self.style.map(
            "Treeview",
            background=[("selected", t["sel"])],
            foreground=[("selected", t["selfg"])],
        )
        self.style.configure("TPanedwindow", background=t["bg"])
        self.style.configure(
            "TCombobox", fieldbackground=t["field"], foreground=t["fg"],
            background=t["field"], arrowcolor=t["fg"],
        )
        # "clam"'s own built-in state maps for readonly/focus otherwise win
        # over the plain configure() above (map entries always take
        # precedence when their state matches) -- pin every relevant state
        # to the theme's normal field/fg colors so the box never goes
        # grey-on-grey once it loses focus. Not meant to look "highlighted"
        # when focused, just always readable.
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", t["field"]), ("disabled", t["field"])],
            foreground=[("readonly", t["fg"]), ("disabled", t["fg"])],
            selectbackground=[("readonly", t["field"]), ("!focus", t["field"])],
            selectforeground=[("readonly", t["fg"]), ("!focus", t["fg"])],
            background=[("readonly", t["field"])],
            arrowcolor=[("readonly", t["fg"]), ("disabled", t["fg"])],
        )
        # The dropdown's popup list is a plain Tk Listbox, not covered by
        # ttk.Style -- styled via Tk's option database instead. Kept fixed
        # and neutral regardless of theme (not derived from `t`) since this
        # is the control used to *choose* a theme -- it shouldn't itself be
        # reskinned by whichever theme happens to be active.
        self.root.option_add("*TCombobox*Listbox.background", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.foreground", "#1a1a1a")
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#0a64d6")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.style.configure("Banner.TLabel", background=t["bg"], foreground=t["fg"])
        self.style.configure(
            "TLabelframe", background=t["bg"], bordercolor=t["border"],
            relief="groove", borderwidth=2,
        )
        self.style.configure(
            "TLabelframe.Label", background=t["bg"], foreground=t["fg"],
            font=TITLE_FONT,
        )

        # Clearly-highlighted style for the currently-armed category button --
        # a plain ttk.Frame relief is barely visible under the "clam" theme,
        # so arming a category needs a much louder visual cue than that.
        self.style.configure(
            "Armed.TButton", background=t["sel"], foreground=t["selfg"],
            bordercolor=t["sel"], font=TITLE_FONT,
        )
        self.style.map(
            "Armed.TButton",
            background=[("active", t["sel"])],
            foreground=[("active", t["selfg"])],
        )

        # Color-only "this is the selected one" cue -- unlike Armed.TButton,
        # never changes font/padding, so toggling a button into/out of this
        # style never resizes it (only its color changes).
        self.style.configure(
            "Selected.TButton", background=t["sel"], foreground=t["selfg"], bordercolor=t["sel"],
        )
        self.style.map(
            "Selected.TButton",
            background=[("active", t["sel"])],
            foreground=[("active", t["selfg"])],
        )

        # Smaller padding for compact toggle-pair buttons (e.g. the
        # Correct/Incorrect implicit-label toggle), plus its own
        # same-padding "selected" counterpart so swapping between the two
        # never changes size either.
        self.style.configure(
            "Compact.TButton", background=t["btn"], foreground=t["fg"],
            bordercolor=t["border"], padding=(4, 1),
        )
        self.style.map(
            "Compact.TButton",
            background=[("active", t["active"])],
            foreground=[("active", t["fg"])],
        )
        self.style.configure(
            "SelectedCompact.TButton", background=t["sel"], foreground=t["selfg"],
            bordercolor=t["sel"], padding=(4, 1),
        )
        self.style.map(
            "SelectedCompact.TButton",
            background=[("active", t["sel"])],
            foreground=[("active", t["selfg"])],
        )

        for widget in self._classic_widgets:
            self._recolor_classic(widget, t)

    def _recolor_classic(self, widget, t: dict) -> None:
        try:
            cls = widget.winfo_class()
        except tk.TclError:
            return
        try:
            if cls == "Canvas":
                widget.configure(bg=t["canvas"])
            elif cls == "Scale":
                # Every slider's handle uses a lightened tone of the theme's
                # accent color (e.g. a soft yellow in High Contrast), so it
                # stands out just enough without looking like a bold block.
                accent = _lighten(t["sel"])
                widget.configure(
                    bg=accent, fg=t["fg"], troughcolor=t["field"],
                    highlightbackground=t["bg"], activebackground=accent,
                )
            elif cls == "Button":
                # Category color swatches set their own bg to represent a color;
                # only re-theme buttons that don't carry a swatch marker.
                if not getattr(widget, "is_color_swatch", False):
                    widget.configure(bg=t["btn"], fg=t["fg"], activebackground=t["active"])
            elif cls == "Checkbutton":
                widget.configure(
                    bg=t["bg"], fg=t["fg"], activebackground=t["bg"], activeforeground=t["fg"],
                    selectcolor=t["field"], highlightbackground=t["bg"],
                )
            elif cls == "Spinbox":
                widget.configure(
                    bg=t["field"], fg=t["fg"], buttonbackground=t["btn"],
                    highlightbackground=t["bg"], insertbackground=t["fg"],
                )
            elif cls == "Text":
                widget.configure(
                    bg=t["field"], fg=t["fg"], insertbackground=t["fg"],
                    selectbackground=t["sel"], selectforeground=t["selfg"],
                    highlightbackground=t["bg"],
                )
        except tk.TclError:
            pass
