"""Tkinter GUI for SegScribble.

Three panels: XY / XZ / YZ orthogonal sample stacks (loaded as a matched
triplet from Example_images, each with its own independent slice slider and
its own zoom/pan -- no synchronized 3D cursor, no embedded mesh viewer,
unlike seg_check). Each pane supports drawing a brush stroke, an ellipse, a
polygon, a rectangle, or a polyline (click to add a node, double-click to
close/finish) to annotate structures for a later training pipeline.

Annotations are organized into named, colored "categories" (semantic
segmentation classes) -- a category is "armed" before drawing and every new
shape freezes that category's current color, exactly like seg_check's
category-marking workflow (seg_check/app.py's category panel, rename/delete/
arm flow, number-key shortcuts -- reused verbatim where the mechanism
transfers, seg_check/data.py's CategoryConfig/MarkStore). A left-hand dataset
tree, the review workflow (Save for Later / Finish -> Next Sample), and the
theme system all mirror seg_check's exact mechanisms as well.
"""
from __future__ import annotations

import gc
import math
import queue
import sys
import threading
from collections import OrderedDict
import tkinter as tk
from tkinter import ttk, filedialog, colorchooser, messagebox, simpledialog
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import psutil
from PIL import Image, ImageTk, ImageDraw
from skimage import exposure, restoration

from . import data as qdata
from . import preprocess as qpreprocess
from . import shapes as qshapes
from . import theme as qtheme

SECTION_TITLE_FONT = qtheme.TITLE_FONT
DRAFT_HIGHLIGHT = (255, 255, 0)
DEFAULT_BRUSH_WIDTH = 1

ACTIVE_COLOR = (255, 106, 0)
NODE_HIT_RADIUS_PX = 6  # canvas pixels, for polygon/polyline-node drag hit-testing
ELLIPSE_EDGE_TOLERANCE_PX = 6  # canvas pixels, for right-click rotate hit-testing
MIN_ZOOM, MAX_ZOOM = 0.2, 15.0
ZOOM_STEP = 1.1
TIER1_CACHE_MAX = 48

PATH_TOOLS = ("polygon", "polyline")  # tools whose committed shapes get node-drag editing

# Per-channel pseudo-color, cycling if there are more channels than colors --
# shared with shapes.py's composite_all_channels_to_uint8_rgb (used by the
# saved _annot.tif/_annotfill.tif preview) so the two can never drift apart.
CHANNEL_PALETTE = qshapes.CHANNEL_PALETTE

_PACKAGE_DIR = Path(__file__).resolve().parent   # SegScribble/


def _set_windows_icon_native(root: tk.Misc, ico_path: Path) -> bool:
    """Set the title-bar/taskbar icon by loading the exact-size frame Windows
    is asking for directly via the Win32 API, bypassing Tk's own iconbitmap
    loading path -- which does not reliably pick the matching frame out of a
    multi-resolution .ico, causing it to be stretched/blurry even when the
    file itself has the correctly-sized frame. Works on the main window or
    any Toplevel popup, since both expose winfo_id()."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        # ctypes defaults every return value to a 32-bit c_int, which silently
        # truncates the 64-bit HWND/HICON pointers these calls actually return
        # on 64-bit Windows -- without these explicit restype/argtypes, the
        # truncated-but-nonzero handles look "successful" while SendMessageW
        # is actually handed garbage, so nothing visibly happens.
        user32.GetAncestor.restype = wintypes.HWND
        user32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.LoadImageW.argtypes = [
            wintypes.HINSTANCE, wintypes.LPCWSTR, ctypes.c_uint,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint,
        ]
        user32.SendMessageW.restype = wintypes.LPARAM
        user32.SendMessageW.argtypes = [wintypes.HWND, ctypes.c_uint, wintypes.WPARAM, wintypes.LPARAM]

        GA_ROOT = 2
        hwnd = user32.GetAncestor(wintypes.HWND(root.winfo_id()), GA_ROOT)
        SM_CXICON, SM_CYICON, SM_CXSMICON, SM_CYSMICON = 11, 12, 49, 50
        small_w, small_h = user32.GetSystemMetrics(SM_CXSMICON), user32.GetSystemMetrics(SM_CYSMICON)
        big_w, big_h = user32.GetSystemMetrics(SM_CXICON), user32.GetSystemMetrics(SM_CYICON)
        IMAGE_ICON, LR_LOADFROMFILE = 1, 0x0010
        h_small = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, small_w, small_h, LR_LOADFROMFILE)
        h_big = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, big_w, big_h, LR_LOADFROMFILE)
        WM_SETICON, ICON_SMALL, ICON_BIG = 0x0080, 0, 1
        if h_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small)
        if h_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
        return bool(hwnd and (h_small or h_big))
    except Exception:
        return False


def _set_app_icon(root: tk.Misc) -> None:
    """Apply the app's logo as the window icon -- used for the main window
    and every custom Toplevel popup, so none of them fall back to Tk's
    default icon."""
    assets_dir = _PACKAGE_DIR / "assets"
    ico_path, png_path = assets_dir / "icon.ico", assets_dir / "icon.png"
    try:
        if sys.platform == "win32" and ico_path.exists():
            if not _set_windows_icon_native(root, ico_path):
                root.iconbitmap(default=str(ico_path))
        elif png_path.exists():
            root._icon_photo = tk.PhotoImage(file=str(png_path))  # keep a reference so it isn't garbage-collected
            root.iconphoto(True, root._icon_photo)
    except tk.TclError:
        pass  # missing/unsupported icon file should never block the app from launching


def _make_arrow_icon(color=ACTIVE_COLOR, size: int = 14) -> ImageTk.PhotoImage:
    """Solid right-pointing triangle marking the currently-open sample in the
    tree -- same construction as seg_check's _make_arrow_icon (seg_check/app.py:48-55)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.polygon([(1, 1), (size - 2, size // 2), (1, size - 2)], fill=(*color, 255))
    return ImageTk.PhotoImage(img)


def to_uint8_gray(frame: np.ndarray) -> np.ndarray:
    """Normalize a single 2D/3D frame to an (H, W, 3) uint8 image via
    per-frame min-max scaling (fallback display path, no channel toggles)."""
    a = np.asarray(frame)
    if a.ndim == 2:
        a = a[:, :, None]
    channels = a.shape[2]
    if channels == 1:
        a = np.repeat(a, 3, axis=2)
    elif channels >= 3:
        a = a[:, :, :3]
    if a.dtype != np.uint8:
        a = a.astype(np.float32)
        lo, hi = float(a.min()), float(a.max())
        if hi > lo:
            a = (a - lo) / (hi - lo) * 255.0
        else:
            a = np.zeros_like(a)
        a = a.astype(np.uint8)
    return np.ascontiguousarray(a)


def _gaussian_psf(sigma: float, size: Optional[int] = None) -> np.ndarray:
    sigma = max(0.1, float(sigma))
    if size is None:
        size = max(3, int(2 * round(3 * sigma) + 1))
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    psf /= psf.sum()
    return psf


def _shortcuts_enabled(root: tk.Tk) -> bool:
    """False while a text-entry-like widget has focus, so single-letter tool
    shortcuts (and Enter) don't fire while the user is typing."""
    w = root.focus_get()
    return not isinstance(w, (tk.Entry, tk.Spinbox, ttk.Entry, ttk.Combobox))


class OrthoDrawView:
    """One canvas showing a plane's current frame, with its own slice slider,
    independent zoom/pan, and brush/ellipse/polygon/rectangle/polyline tools."""

    def __init__(self, parent, title: str, app: "AnnotatorApp", plane: str):
        self.app = app
        self.plane = plane
        self.frame = ttk.Frame(parent)
        self.title_label = ttk.Label(self.frame, text=title, font=SECTION_TITLE_FONT)
        self.title_label.pack(anchor="w")
        self.canvas = tk.Canvas(self.frame, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        slider_row = ttk.Frame(self.frame)
        slider_row.pack(fill="x", padx=(0, 2))
        self.frame_var = tk.IntVar(value=0)
        self.slider = tk.Scale(slider_row, from_=0, to=0, orient=tk.HORIZONTAL,
                                variable=self.frame_var, showvalue=False, command=self._on_slider)
        self.slider.pack(side="left", fill="x", expand=True)
        self.frame_spin = tk.Spinbox(slider_row, from_=0, to=0, width=5, textvariable=self.frame_var,
                                      command=lambda: self.set_frame(self.frame_var.get()))
        self.frame_spin.pack(side="left", padx=(4, 0))
        self.frame_spin.bind("<Return>", lambda e: self.set_frame(self.frame_var.get()))
        self.frame_spin.bind("<MouseWheel>", self._on_wheel)
        self.status_label = ttk.Label(self.frame, text="")
        self.status_label.pack(anchor="w", pady=(2, 4))

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Double-Button-1>", self._on_double_click)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Configure>", lambda e: self._do_render())
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Control-MouseWheel>", self._on_ctrl_wheel)
        self.canvas.bind("<ButtonPress-2>", self._on_pan_press)
        self.canvas.bind("<B2-Motion>", self._on_pan_drag)
        self.canvas.bind("<ButtonRelease-2>", lambda e: self._end_pan())
        self.canvas.bind("<ButtonPress-3>", self._on_right_press)
        self.canvas.bind("<B3-Motion>", self._on_right_drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_right_release)
        self.canvas.bind("<Enter>", lambda e: self.canvas.focus_set())
        self.canvas.bind("<Escape>", lambda e: self._cancel_draft())
        self.slider.bind("<MouseWheel>", self._on_wheel)
        # Also catch wheel events over the title/status text or any gap within
        # this pane, not just the exact canvas/slider pixel area, so "hover
        # over the image and scroll" is forgiving about where the cursor sits
        # (each child widget needs its own binding -- Tk doesn't propagate
        # MouseWheel from a child up to a parent Frame's own binding).
        self.frame.bind("<MouseWheel>", self._on_wheel)
        self.title_label.bind("<MouseWheel>", self._on_wheel)
        self.status_label.bind("<MouseWheel>", self._on_wheel)

        self.tif_path: Optional[Path] = None
        self.stack: Optional[np.ndarray] = None
        self.positions: Optional[List[int]] = None
        self.frame_shapes: Dict[int, List[dict]] = {}
        self.current_frame = 0
        self.image_shape: Tuple[int, int] = (0, 0)
        self.dirty = False

        self._photo = None
        self._scale = 1.0
        self._offset = (0.0, 0.0)
        self._img_size = (1, 1)
        self._zoom = 1.0
        self._pan: Optional[Tuple[float, float]] = None

        self._draft_type: Optional[str] = None
        self._draft_points: List[Tuple[float, float]] = []
        self._draft_start: Optional[Tuple[float, float]] = None
        self._draft_hover: Optional[Tuple[float, float]] = None

        self._editing_node: Optional[Tuple[dict, int]] = None
        self._rotating: Optional[Tuple[dict, float, float]] = None
        self._pan_drag_start: Optional[Tuple[int, int, float, float]] = None
        self._space_panning = False
        self._empty_message = "(no file)"

    # -- data loading ---------------------------------------------------
    def set_stack(self, stack: Optional[np.ndarray], positions: Optional[List[int]],
                  frame_shapes: Optional[Dict[int, List[dict]]], tif_path: Optional[Path],
                  message: str = "(no file)"):
        self.tif_path = tif_path
        self.stack = stack
        self.positions = positions
        self.frame_shapes = frame_shapes or {}
        self.dirty = False
        self._empty_message = message
        self._cancel_draft()
        self._zoom = 1.0
        self._pan = None
        if stack is None:
            self.slider.config(to=0)
            self.frame_spin.config(to=0)
            self.image_shape = (0, 0)
            self.current_frame = 0
            self._do_render()
            return
        self.image_shape = (stack.shape[1], stack.shape[2])
        to_val = max(0, stack.shape[0] - 1)
        self.slider.config(to=to_val)
        self.frame_spin.config(to=to_val)
        self.slider.set(0)
        self.set_frame(0)

    def set_frame(self, index: int):
        if self.stack is None:
            return
        index = max(0, min(self.stack.shape[0] - 1, index))
        self.current_frame = index
        self._cancel_draft()
        self._update_status()
        self._do_render()

    def _update_status(self):
        if self.stack is None:
            self.status_label.config(text=self._empty_message)
            return
        n = self.stack.shape[0]
        text = f"frame {self.current_frame + 1}/{n}"
        if self.positions and self.current_frame < len(self.positions):
            text += f"  (pos {self.positions[self.current_frame]})"
        if abs(self._zoom - 1.0) > 1e-3:
            text += f"  zoom {self._zoom:.1f}x"
        self.status_label.config(text=text)

    def _on_slider(self, value):
        self.set_frame(int(float(value)))

    # -- undo / clear -----------------------------------------------------
    def undo_last_shape(self):
        lst = self.frame_shapes.get(self.current_frame)
        if lst:
            lst.pop()
            self.dirty = True
            self._do_render()

    def clear_frame(self):
        if self.frame_shapes.get(self.current_frame):
            self.frame_shapes[self.current_frame] = []
            self.dirty = True
            self._do_render()

    # -- zoom / pan -----------------------------------------------------
    def _fit_scale(self) -> float:
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        w, h = self._img_size
        return min(canvas_w / w, canvas_h / h)

    def reset_zoom(self):
        self._zoom = 1.0
        w, h = self.image_shape[1], self.image_shape[0]
        self._pan = (w / 2.0, h / 2.0) if (w and h) else None
        self._update_status()
        self._do_render()

    def set_pan_cursor(self, held: bool):
        self.canvas.config(cursor="fleur" if held else "")

    def _on_wheel(self, event):
        delta = 1 if event.delta > 0 else -1
        lo = int(float(self.slider.cget("from")))
        hi = int(float(self.slider.cget("to")))
        new_val = max(lo, min(hi, self.slider.get() + delta))
        self.slider.set(new_val)

    def _on_ctrl_wheel(self, event):
        if self.stack is None:
            return
        coords = self._pixel_to_image_xy(event) or self._pan or (
            self._img_size[0] / 2.0, self._img_size[1] / 2.0)
        img_x, img_y = coords
        factor = ZOOM_STEP if event.delta > 0 else 1.0 / ZOOM_STEP
        self._zoom = max(MIN_ZOOM, min(MAX_ZOOM, self._zoom * factor))
        # True zoom-to-cursor: solve for the pan that keeps this exact canvas
        # pixel mapped to the same image point after the zoom change, so the
        # hovered feature stays pinned under the mouse instead of jumping to
        # the canvas center.
        new_scale = self._fit_scale() * self._zoom
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        self._pan = (
            img_x - (event.x - canvas_w / 2.0) / new_scale,
            img_y - (event.y - canvas_h / 2.0) / new_scale,
        )
        self._update_status()
        self._do_render()

    def _begin_pan(self, event):
        if self.stack is None or self._pan is None:
            return
        self._pan_drag_start = (event.x, event.y, self._pan[0], self._pan[1])

    def _continue_pan(self, event):
        if self._pan_drag_start is None:
            return
        start_x, start_y, pan_x, pan_y = self._pan_drag_start
        dx, dy = event.x - start_x, event.y - start_y
        self._pan = (pan_x - dx / self._scale, pan_y - dy / self._scale)
        self._do_render()

    def _end_pan(self):
        self._pan_drag_start = None

    def _on_pan_press(self, event):
        self._begin_pan(event)

    def _on_pan_drag(self, event):
        self._continue_pan(event)

    # -- coordinate mapping -------------------------------------------------
    def _pixel_to_image_xy(self, event) -> Optional[Tuple[float, float]]:
        off_x, off_y = self._offset
        img_x = (event.x - off_x) / self._scale
        img_y = (event.y - off_y) / self._scale
        w, h = self._img_size
        if -1 <= img_x <= w + 1 and -1 <= img_y <= h + 1:
            return img_x, img_y
        return None

    def _image_to_canvas_xy(self, x: float, y: float) -> Tuple[float, float]:
        off_x, off_y = self._offset
        return x * self._scale + off_x, y * self._scale + off_y

    # -- drawing interaction -------------------------------------------------
    def _cancel_draft(self):
        self._draft_type = None
        self._draft_points = []
        self._draft_start = None
        self._draft_hover = None
        self._editing_node = None

    def _hit_test_path_node(self, event) -> Optional[Tuple[dict, int]]:
        """Hit-test against the nodes of already-committed polygons/polylines
        on the current frame, for click-and-drag node editing."""
        for shape in self.frame_shapes.get(self.current_frame, []):
            if shape.get("type") not in PATH_TOOLS:
                continue
            for idx, (x, y) in enumerate(shape["points"]):
                cx, cy = self._image_to_canvas_xy(x, y)
                if math.hypot(event.x - cx, event.y - cy) <= NODE_HIT_RADIUS_PX:
                    return shape, idx
        return None

    def _hit_test_ellipse(self, img_x: float, img_y: float) -> Optional[dict]:
        tolerance = ELLIPSE_EDGE_TOLERANCE_PX / max(1e-6, self._scale)
        for shape in reversed(self.frame_shapes.get(self.current_frame, [])):
            if shape.get("type") != "ellipse":
                continue
            if qshapes.point_near_ellipse_edge(shape, img_x, img_y, tolerance):
                return shape
        return None

    def _hit_test_any_shape(self, img_x: float, img_y: float) -> Optional[dict]:
        """Broad bounding-box hit-test across every shape type on the current
        frame, for the right-click "reassign category" menu -- doesn't need
        pixel-perfect geometry, just a reasonable click target."""
        tolerance = 4.0 / max(1e-6, self._scale)
        for shape in reversed(self.frame_shapes.get(self.current_frame, [])):
            if qshapes.point_in_shape_bbox(shape, img_x, img_y, tolerance):
                return shape
        return None

    def _on_press(self, event):
        if self.stack is None:
            return
        self.app.set_active_view(self)

        if self.app.space_held:
            self._space_panning = True
            self._begin_pan(event)
            return

        if not self.app.armed_category:
            self.app.flash_status("Add or arm a category first")
            return

        tool = self.app.tool

        if tool in PATH_TOOLS and self._draft_type is None:
            hit = self._hit_test_path_node(event)
            if hit is not None:
                self._editing_node = hit
                return

        coords = self._pixel_to_image_xy(event)
        if coords is None:
            return

        if tool in PATH_TOOLS:
            if self._draft_type != tool:
                self._draft_type = tool
                self._draft_points = []
            self._draft_points.append(coords)
            self._do_render()
            return

        if tool == "brush":
            self._draft_type = "brush"
            self._draft_points = [coords]
            self._do_render()
        elif tool in ("ellipse", "rectangle"):
            self._draft_type = tool
            self._draft_start = coords
            self._draft_hover = coords
            self._do_render()

    def _on_drag(self, event):
        if self.stack is None:
            return
        if self._space_panning:
            self._continue_pan(event)
            return
        if self._editing_node is not None:
            coords = self._pixel_to_image_xy(event)
            if coords is not None:
                shape, idx = self._editing_node
                shape["points"][idx] = [coords[0], coords[1]]
                self.dirty = True
                self._do_render()
            return
        if self.app.tool in PATH_TOOLS:
            return
        coords = self._pixel_to_image_xy(event)
        if coords is None:
            return
        if self.app.tool == "brush" and self._draft_type == "brush":
            self._draft_points.append(coords)
            self._do_render()
        elif self.app.tool in ("ellipse", "rectangle") and self._draft_type == self.app.tool:
            self._draft_hover = coords
            self._do_render()

    def _on_release(self, event):
        if self.stack is None:
            return
        if self._space_panning:
            self._space_panning = False
            self._end_pan()
            return
        if self._editing_node is not None:
            self._editing_node = None
            return
        tool = self.app.tool
        color = self.app.categories.color_of(self.app.armed_category) if self.app.armed_category else (255, 0, 0)
        category = self.app.armed_category
        if tool == "brush" and self._draft_type == "brush":
            if self._draft_points:
                shape = qshapes.make_brush(self._draft_points, self.app.brush_width, color, category)
                if not shape["closed"]:
                    self._check_closed_via_neighbor(shape)
                self._commit_shape(shape)
            self._cancel_draft()
            self._do_render()
        elif tool == "ellipse" and self._draft_type == "ellipse":
            start = self._draft_start
            end = self._draft_hover or start
            if start is not None:
                cx, cy, rx, ry = qshapes.ellipse_from_corners(start[0], start[1], end[0], end[1])
                if rx >= 1 and ry >= 1:
                    shape = qshapes.make_ellipse(cx, cy, rx, ry, color, category)
                    self._commit_shape(shape)
            self._cancel_draft()
            self._do_render()
        elif tool == "rectangle" and self._draft_type == "rectangle":
            start = self._draft_start
            end = self._draft_hover or start
            if start is not None and (abs(end[0] - start[0]) >= 1 and abs(end[1] - start[1]) >= 1):
                shape = qshapes.make_rectangle(start[0], start[1], end[0], end[1], color, category)
                self._commit_shape(shape)
            self._cancel_draft()
            self._do_render()
        # polygon/polyline: handled entirely by press (add node / drag node) / double-click (finish)

    def _on_double_click(self, event):
        if self.stack is None or self.app.tool not in PATH_TOOLS or self._draft_type != self.app.tool:
            return
        coords = self._pixel_to_image_xy(event)
        if coords is not None:
            self._draft_points.append(coords)
        color = self.app.categories.color_of(self.app.armed_category) if self.app.armed_category else (255, 0, 0)
        category = self.app.armed_category
        if self.app.tool == "polygon" and len(self._draft_points) >= 3:
            shape = qshapes.make_polygon(self._draft_points, color, category,
                                          smooth=self.app.polygon_smooth_var.get(),
                                          smooth_amount=self.app.polygon_smooth_amount_var.get())
            self._commit_shape(shape)
        elif self.app.tool == "polyline" and len(self._draft_points) >= 2:
            shape = qshapes.make_polyline(self._draft_points, color, category,
                                           width_px=self.app.brush_width,
                                           smooth=self.app.polyline_smooth_var.get(),
                                           smooth_amount=self.app.polyline_smooth_amount_var.get())
            self._commit_shape(shape)
        self._cancel_draft()
        self._do_render()

    def _on_motion(self, event):
        if self.stack is None or self.app.tool not in PATH_TOOLS or self._draft_type != self.app.tool:
            return
        coords = self._pixel_to_image_xy(event)
        if coords is not None:
            self._draft_hover = coords
            self._do_render()

    def _on_right_press(self, event):
        if self.stack is None:
            return
        coords = self._pixel_to_image_xy(event)
        if coords is None:
            return
        shape = self._hit_test_ellipse(*coords)
        if shape is not None:
            angle0 = math.degrees(math.atan2(coords[1] - shape["cy"], coords[0] - shape["cx"]))
            self._rotating = (shape, shape.get("rotation", 0.0), angle0)
            return
        hit = self._hit_test_any_shape(*coords)
        if hit is not None:
            self.app.show_reassign_menu(self, hit, event)
        else:
            self.app.show_view_context_menu(self, event)

    def _on_right_drag(self, event):
        if self._rotating is None:
            return
        shape, start_rotation, start_angle = self._rotating
        coords = self._pixel_to_image_xy(event)
        if coords is None:
            return
        cur_angle = math.degrees(math.atan2(coords[1] - shape["cy"], coords[0] - shape["cx"]))
        shape["rotation"] = start_rotation + (cur_angle - start_angle)
        self.dirty = True
        self._do_render()

    def _on_right_release(self, event):
        self._rotating = None

    def _commit_shape(self, shape: dict):
        shape["category_slug"] = self.app.categories.slug_of(shape.get("category"))
        self.frame_shapes.setdefault(self.current_frame, []).append(shape)
        self.dirty = True

    def _check_closed_via_neighbor(self, shape: dict):
        """A brush stroke that doesn't loop back to its own start is still a
        complete annotation if both its ends are anchored against an
        already-drawn neighbor -- e.g. two touching cells sharing a border,
        where the second stroke only needs to trace its own unique edge.
        Prefers actually splicing in the neighbor's real boundary (so the
        shared edge matches the neighbor exactly); falls back to an
        open-path render (no artificial chord) if the two ends touch
        different shapes or a shape with no real interior to borrow from."""
        pts = shape.get("points") or []
        if len(pts) < 2:
            return
        others = [s for s in self.frame_shapes.get(self.current_frame, []) if s is not shape]
        tolerance = max(qshapes.CLOSE_GAP_PX, shape.get("width_px", 1)) * 2

        for other in others:
            if other.get("type") not in qshapes.RING_CAPABLE_TYPES:
                continue
            if qshapes.bridge_brush_to_neighbor(shape, other, tolerance):
                return

        start_touch = any(qshapes.point_in_filled_shape(s, pts[0][0], pts[0][1], tolerance) for s in others)
        end_touch = any(qshapes.point_in_filled_shape(s, pts[-1][0], pts[-1][1], tolerance) for s in others)
        if start_touch and end_touch:
            shape["closed"] = True
            shape["closed_via_neighbor"] = True

    # -- rendering ------------------------------------------------------
    def _do_render(self):
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        self.canvas.delete("all")

        if self.stack is None:
            self.canvas.create_text(canvas_w // 2, canvas_h // 2, text=self._empty_message, fill="#888888")
            return

        frame = self.stack[self.current_frame]
        rgb = self.app.compose_frame(frame, (str(self.tif_path), self.current_frame))
        h, w = rgb.shape[:2]
        self._img_size = (w, h)
        if self._pan is None:
            self._pan = (w / 2.0, h / 2.0)

        scale = self._fit_scale() * self._zoom
        self._scale = scale
        pan_x, pan_y = self._pan
        off_x = canvas_w / 2.0 - pan_x * scale
        off_y = canvas_h / 2.0 - pan_y * scale
        self._offset = (off_x, off_y)

        # Only resample the portion of the source image that's actually
        # visible, so a high zoom factor doesn't blow up memory/CPU on a
        # full-resolution resize.
        view_w_img = canvas_w / scale
        view_h_img = canvas_h / scale
        src_x0 = pan_x - view_w_img / 2.0
        src_y0 = pan_y - view_h_img / 2.0
        crop_x0 = max(0, int(math.floor(src_x0)))
        crop_y0 = max(0, int(math.floor(src_y0)))
        crop_x1 = min(w, int(math.ceil(src_x0 + view_w_img)))
        crop_y1 = min(h, int(math.ceil(src_y0 + view_h_img)))

        canvas_img = Image.new("RGB", (canvas_w, canvas_h), "black")
        if crop_x1 > crop_x0 and crop_y1 > crop_y0:
            cropped = rgb[crop_y0:crop_y1, crop_x0:crop_x1]
            disp_w = max(1, int(round((crop_x1 - crop_x0) * scale)))
            disp_h = max(1, int(round((crop_y1 - crop_y0) * scale)))
            resized = Image.fromarray(cropped).resize((disp_w, disp_h), Image.NEAREST)
            paste_x = int(round(crop_x0 * scale + off_x))
            paste_y = int(round(crop_y0 * scale + off_y))
            canvas_img.paste(resized, (paste_x, paste_y))

        force_smooth = self.app.smooth_all_var.get()
        smooth_amount_override = self.app.smooth_all_amount_var.get()
        for shape in self.frame_shapes.get(self.current_frame, []):
            qshapes.draw_shape(canvas_img, shape, scale=scale, offset=(off_x, off_y),
                                force_smooth=force_smooth, smooth_amount_override=smooth_amount_override)

        self._draw_draft(canvas_img, scale, (off_x, off_y))
        self._draw_rotation_handle(canvas_img, scale, (off_x, off_y))

        self._photo = ImageTk.PhotoImage(canvas_img)
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)

    def _draw_draft(self, img: Image.Image, scale: float, offset: Tuple[float, float]):
        off_x, off_y = offset
        draw = ImageDraw.Draw(img)

        if self._draft_type == "brush" and self._draft_points:
            temp = qshapes.make_brush(self._draft_points, self.app.brush_width, DRAFT_HIGHLIGHT,
                                       closed=False)
            qshapes.draw_shape(img, temp, scale=scale, offset=offset)
        elif self._draft_type == "ellipse" and self._draft_start is not None:
            end = self._draft_hover or self._draft_start
            cx, cy, rx, ry = qshapes.ellipse_from_corners(
                self._draft_start[0], self._draft_start[1], end[0], end[1])
            temp = qshapes.make_ellipse(cx, cy, rx, ry, DRAFT_HIGHLIGHT)
            qshapes.draw_shape(img, temp, scale=scale, offset=offset)
        elif self._draft_type == "rectangle" and self._draft_start is not None:
            end = self._draft_hover or self._draft_start
            temp = qshapes.make_rectangle(self._draft_start[0], self._draft_start[1], end[0], end[1],
                                           DRAFT_HIGHLIGHT)
            qshapes.draw_shape(img, temp, scale=scale, offset=offset)
        elif self._draft_type in PATH_TOOLS and self._draft_points:
            raw_points = self._draft_points
            if self._draft_hover is not None:
                raw_points = raw_points + [self._draft_hover]
            if self._draft_type == "polygon":
                smooth = self.app.polygon_smooth_var.get()
                amount = self.app.polygon_smooth_amount_var.get()
            elif self._draft_type == "polyline":
                smooth = self.app.polyline_smooth_var.get()
                amount = self.app.polyline_smooth_amount_var.get()
            else:
                smooth = False
                amount = 1.0
            tension = max(0.0, min(1.0, 1.0 - amount))
            stroke_points = (qshapes.catmull_rom_points(raw_points, tension=tension)
                              if smooth and len(raw_points) >= 2 else raw_points)
            pts_preview = [(x * scale + off_x, y * scale + off_y) for x, y in stroke_points]
            if len(pts_preview) >= 2:
                draw.line(pts_preview, fill=DRAFT_HIGHLIGHT, width=2, joint="curve")
            for x, y in self._draft_points:
                px, py = x * scale + off_x, y * scale + off_y
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=DRAFT_HIGHLIGHT)

    def _draw_rotation_handle(self, img: Image.Image, scale: float, offset: Tuple[float, float]):
        """A little line + knob from an ellipse's center to its boundary,
        shown only while it's being rotated (right-click-drag), so the turn
        is visually obvious."""
        if self._rotating is None:
            return
        shape = self._rotating[0]
        off_x, off_y = offset
        cx, cy = shape["cx"] * scale + off_x, shape["cy"] * scale + off_y
        ex, ey = qshapes.ellipse_point_at_angle(shape, 0.0)
        ex, ey = ex * scale + off_x, ey * scale + off_y
        draw = ImageDraw.Draw(img)
        draw.line([(cx, cy), (ex, ey)], fill=DRAFT_HIGHLIGHT, width=2)
        r = 4
        draw.ellipse([ex - r, ey - r, ex + r, ey + r], fill=DRAFT_HIGHLIGHT, outline=(0, 0, 0))


class AnnotatorApp:
    def __init__(self, root: tk.Tk, images_root: Path):
        self.root = root
        self.root.title("SegScribble")
        self.images_root = Path(images_root)
        self.samples: List[qdata.SampleRef] = qdata.discover_samples(self.images_root)
        self.current_sample: Optional[qdata.SampleRef] = None
        self.active_view: Optional[OrthoDrawView] = None
        self.review = qdata.ReviewStore()
        self.categories = qdata.CategoryConfig()
        self.armed_category: str = self.categories.names()[0] if self.categories.names() else ""

        self.tool_var = tk.StringVar(value="brush")
        self.brush_width_var = tk.IntVar(value=DEFAULT_BRUSH_WIDTH)
        self.space_held = False

        self.enabled_channels: List[bool] = []
        self.channel_greyscale: List[bool] = []
        self._channel_vars: List[tk.BooleanVar] = []
        self._channel_grey_vars: List[tk.BooleanVar] = []
        self._channel_brightness_vars: List[tk.DoubleVar] = []
        self._channel_labels: List[str] = []
        self._enh_wheel_exempt: List[tk.Widget] = []
        self._channel_checkbuttons: List[tk.Checkbutton] = []

        self.enh_gamma_on = tk.BooleanVar(value=False)
        self.enh_gamma_val = tk.DoubleVar(value=1.0)
        self.enh_contrast_on = tk.BooleanVar(value=False)
        self.enh_contrast_val = tk.DoubleVar(value=1.0)
        self.enh_equalize_on = tk.BooleanVar(value=False)
        self.enh_deconv_on = tk.BooleanVar(value=False)
        self.enh_deconv_iters = tk.IntVar(value=10)
        self.enh_deconv_sigma = tk.DoubleVar(value=2.0)
        self._tier1_cache: "OrderedDict[tuple, list]" = OrderedDict()

        self._dataset_nodes: Dict[str, str] = {}
        self._region_nodes: Dict[Tuple[str, str], str] = {}
        self._day_nodes: Dict[Tuple[str, str, str], str] = {}
        self._leaf_to_sample: Dict[str, qdata.SampleRef] = {}
        self._sample_to_leaf: Dict[str, str] = {}
        self._active_leaf_id: Optional[str] = None
        self._active_icon = _make_arrow_icon()
        self._summary_rows: Dict[str, str] = {}
        self._category_summary_rows: Dict[str, str] = {}
        self.category_row_widgets: Dict[str, Tuple[ttk.Button, str]] = {}

        self.theme_mgr = qtheme.ThemeManager(root)

        self._build_ui()
        self._populate_tree()
        self._bind_shortcuts()

        initial_theme = qtheme.DEFAULT_THEME
        self.theme_var.set(initial_theme)
        self.theme_mgr.apply(initial_theme)
        self._apply_tree_tag_colors(initial_theme)

        qdata.write_category_manifest(self.images_root, self.categories)

        if self.samples:
            self.load_sample(self.samples[0])
        self._update_summary()

        self.root.after(50, self._enforce_right_pane_min_width)
        self._paned.bind("<Configure>", lambda e: self._enforce_right_pane_min_width())

    def _enforce_right_pane_min_width(self, min_width: int = 300):
        """ttk.PanedWindow has no per-pane minsize option, so nudge the sash
        back whenever it would end up below the floor -- bound to the paned
        window's own <Configure> (not just a one-shot startup call) so this
        stays enforced continuously as the main window is resized, not only
        at launch. Never fights a user's own manual widening of the pane,
        since it only acts when the right column is already too narrow."""
        try:
            self._paned.update_idletasks()
            total = self._paned.winfo_width()
            if total <= min_width * 2:
                return
            sash_x = self._paned.sashpos(1)
            if total - sash_x < min_width:
                self._paned.sashpos(1, total - min_width)
        except Exception:
            pass

    def _enforce_views_pane_min_width(self, min_width: int = 60):
        """Same ttk.PanedWindow-has-no-minsize workaround as
        _enforce_right_pane_min_width, applied to the XY/XZ/YZ views so a
        sash can't be dragged all the way to 0px and become unreachable,
        while still letting the user make one pane much larger than the
        others (e.g. widening XY when XZ/YZ have no data)."""
        try:
            paned = self._views_paned
            paned.update_idletasks()
            total = paned.winfo_width()
            if total <= min_width * 3:
                return
            sash0 = paned.sashpos(0)
            if sash0 < min_width:
                paned.sashpos(0, min_width)
                sash0 = min_width
            sash1 = paned.sashpos(1)
            if sash1 - sash0 < min_width:
                paned.sashpos(1, sash0 + min_width)
                sash1 = sash0 + min_width
            if total - sash1 < min_width:
                paned.sashpos(1, total - min_width)
        except Exception:
            pass

    @property
    def tool(self) -> str:
        return self.tool_var.get()

    @property
    def brush_width(self) -> int:
        return max(1, self.brush_width_var.get())

    def set_active_view(self, view: OrthoDrawView):
        self.active_view = view

    def flash_status(self, text: str):
        self.status_var.set(text)

    def _plane_views(self):
        return (("xy", self.view_xy), ("xz", self.view_xz), ("yz", self.view_yz))

    # -- UI construction ----------------------------------------------------
    def _build_ui(self):
        banner = ttk.Frame(self.root)
        banner.pack(fill="x", side="top", padx=10, pady=(10, 6))
        ttk.Label(banner, text="SegScribble", font=("TkDefaultFont", 12, "bold"),
                  style="Banner.TLabel").pack(side="left", padx=(0, 16))
        ttk.Button(banner, text="Open folder",
                   command=self._choose_root).pack(side="left")

        self.theme_var = tk.StringVar(value=qtheme.DEFAULT_THEME)
        theme_combo = ttk.Combobox(
            banner, textvariable=self.theme_var, values=list(qtheme.THEMES.keys()),
            state="readonly", width=16,
        )
        theme_label = ttk.Label(banner, text="Theme:")
        self.ram_var = tk.StringVar(value="RAM: --%")
        ram_label = ttk.Label(banner, textvariable=self.ram_var)

        # pack(side="right") stacks widgets right-to-left in the order they're
        # packed (the last one packed ends up leftmost among the group), so
        # pack the combobox first to land it rightmost, then "Theme:" just to
        # its left, then RAM furthest left -- giving the desired left-to-right
        # reading order: RAM, Theme:, [dropdown].
        theme_combo.pack(side="right", padx=8)
        theme_label.pack(side="right", padx=(0, 4))
        ram_label.pack(side="right", padx=(0, 12))
        theme_combo.bind("<<ComboboxSelected>>", self._on_theme_change)
        self._update_ram_label()

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        process_tab = ttk.Frame(self.notebook)
        self.notebook.add(process_tab, text="Process Images")
        annotate_tab = ttk.Frame(self.notebook)
        self.notebook.add(annotate_tab, text="Annotate")
        self.annotate_tab = annotate_tab
        self.process_tab = process_tab

        paned = ttk.PanedWindow(annotate_tab, orient="horizontal")
        paned.pack(fill="both", expand=True)

        # -- left: dataset tree -------------------------------------------------
        left = ttk.Frame(paned)
        paned.add(left, weight=1)
        ttk.Label(left, text="Folder Tree", font=SECTION_TITLE_FONT).pack(anchor="w")
        tree_frame = ttk.Frame(left)
        tree_frame.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(tree_frame, show="tree")
        tree_vscroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_vscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_vscroll.grid(row=0, column=1, sticky="ns")
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)
        self.tree.tag_configure("reviewed", foreground="#2e7d32")
        self.tree.tag_configure("in_progress", foreground="#ef6c00")
        self.tree.bind("<Double-1>", self._on_tree_double_click)

        # -- center: toolbar + views + status --------------------------------
        center = ttk.Frame(paned)
        paned.add(center, weight=4)

        toolbar = ttk.Frame(center)
        toolbar.pack(fill="x", padx=4, pady=(4, 6))

        toolbar_row1 = ttk.Frame(toolbar)
        toolbar_row1.pack(side="top", fill="x")
        toolbar_row2 = ttk.Frame(toolbar)
        toolbar_row2.pack(side="top", fill="x", pady=(4, 0))

        ttk.Label(toolbar_row1, text="Tool:").pack(side="left", padx=(0, 4))
        self._polyline_radio = None
        self._polygon_radio = None
        for value, label in (("brush", "Brush (B)"), ("ellipse", "Ellipse (E)"),
                             ("rectangle", "Rectangle (R)")):
            rb = ttk.Radiobutton(toolbar_row1, text=label, value=value, variable=self.tool_var,
                                  command=self._on_tool_change)
            rb.pack(side="left", padx=(4, 0))

        for value, label in (("polygon", "Polygon (P)"), ("polyline", "Polyline (L)")):
            rb = ttk.Radiobutton(toolbar_row2, text=label, value=value, variable=self.tool_var,
                                  command=self._on_tool_change)
            rb.pack(side="left", padx=(4, 0))
            if value == "polyline":
                self._polyline_radio = rb
            elif value == "polygon":
                self._polygon_radio = rb

        # -- Smoothing controls: per-tool "Smooth" + level (Polygon/Polyline
        # only, shown/hidden in _on_tool_change) and the global "Smooth All"
        # override + its own level -- all grouped in row 2, alongside the
        # Polygon/Polyline radios they apply to.
        def _make_amount_slider(parent, owner_var_name: str) -> Tuple[tk.DoubleVar, tk.Scale, tk.Spinbox]:
            amount_var = tk.DoubleVar(value=1.0)
            scale = tk.Scale(parent, from_=0.0, to=1.0, resolution=0.05, orient=tk.HORIZONTAL,
                              variable=amount_var, length=80, showvalue=False,
                              command=lambda v: self._rerender_all())
            scale.bind("<MouseWheel>", lambda e: self._nudge_float_var(amount_var, 0.05, e, 0.0, 1.0))
            self.theme_mgr.register(scale)
            self._enh_wheel_exempt.append(scale)
            spin = tk.Spinbox(parent, from_=0.0, to=1.0, increment=0.05, width=4,
                               textvariable=amount_var, command=self._rerender_all)
            spin.bind("<Return>", lambda e: self._rerender_all())
            spin.bind("<MouseWheel>", lambda e: self._nudge_float_var(amount_var, 0.05, e, 0.0, 1.0))
            self.theme_mgr.register(spin)
            self._enh_wheel_exempt.append(spin)
            return amount_var, scale, spin

        self.polygon_smooth_var = tk.BooleanVar(value=False)
        self.polygon_smooth_check = ttk.Checkbutton(
            toolbar_row2, text="Smooth", variable=self.polygon_smooth_var)
        self.polygon_smooth_amount_var, self.polygon_smooth_scale, self.polygon_smooth_spin = \
            _make_amount_slider(toolbar_row2, "polygon")
        # Shown only while the Polygon tool is active (see _on_tool_change) -- not packed here.

        self.polyline_smooth_var = tk.BooleanVar(value=False)
        self.polyline_smooth_check = ttk.Checkbutton(
            toolbar_row2, text="Smooth", variable=self.polyline_smooth_var)
        self.polyline_smooth_amount_var, self.polyline_smooth_scale, self.polyline_smooth_spin = \
            _make_amount_slider(toolbar_row2, "polyline")
        # Shown only while the Polyline tool is active (see _on_tool_change) -- not packed here.

        self.smooth_all_var = tk.BooleanVar(value=False)
        self.smooth_all_amount_var, self.smooth_all_scale, self.smooth_all_spin = \
            _make_amount_slider(toolbar_row2, "smooth_all")
        smooth_all_check = ttk.Checkbutton(toolbar_row2, text="Smooth All (Polygons/Polylines)",
                                            variable=self.smooth_all_var, command=self._on_smooth_all_toggle)
        smooth_all_check.pack(side="left", padx=(8, 0), after=self._polyline_radio)
        self.smooth_all_scale.configure(command=lambda v: self._on_smooth_all_toggle())
        self.smooth_all_spin.configure(command=self._on_smooth_all_toggle)
        self.smooth_all_scale.pack(side="left", padx=(4, 0), after=smooth_all_check)
        self.smooth_all_spin.pack(side="left", padx=(4, 0), after=self.smooth_all_scale)

        ttk.Label(toolbar_row2, text="Brush/line width (px):").pack(side="left", padx=(16, 4))
        width_spin = tk.Spinbox(toolbar_row2, from_=1, to=500, width=5, textvariable=self.brush_width_var)
        width_spin.pack(side="left")
        self.theme_mgr.register(width_spin)

        ttk.Button(toolbar_row2, text="Reset Zoom", command=self._reset_zoom_all).pack(side="left", padx=(16, 4))
        ttk.Button(toolbar_row2, text="Undo", command=self._undo).pack(side="left", padx=(4, 4))
        ttk.Button(toolbar_row2, text="Clear slice", command=self._clear_slice).pack(side="left", padx=(0, 4))

        views_paned = ttk.PanedWindow(center, orient="horizontal")
        views_paned.pack(fill="both", expand=True, padx=2)
        self._views_paned = views_paned

        self.view_xy = OrthoDrawView(views_paned, "XY", self, "xy")
        self.view_xz = OrthoDrawView(views_paned, "XZ", self, "xz")
        self.view_yz = OrthoDrawView(views_paned, "YZ", self, "yz")
        for view in (self.view_xy, self.view_xz, self.view_yz):
            views_paned.add(view.frame, weight=1)

        self.root.after(50, self._enforce_views_pane_min_width)
        views_paned.bind("<Configure>", lambda e: self._enforce_views_pane_min_width())

        for view in (self.view_xy, self.view_xz, self.view_yz):
            self.theme_mgr.register(view.canvas)
            self.theme_mgr.register(view.slider)
            self.theme_mgr.register(view.frame_spin)

        self.status_var = tk.StringVar(value="No sample loaded")
        status_bar = ttk.Label(center, textvariable=self.status_var, style="Banner.TLabel")
        status_bar.pack(fill="x", padx=4, pady=(8, 4))

        nav_row = ttk.Frame(center)
        nav_row.pack(fill="x", padx=4, pady=(0, 10))
        ttk.Button(nav_row, text="<< Prev", command=self._go_prev).pack(side="left", padx=(0, 4))
        ttk.Button(nav_row, text="Next >>", command=self._go_next).pack(side="left", padx=(0, 4))
        ttk.Button(nav_row, text="Save for Later (Ctrl+S)",
                   command=self._on_save_for_later).pack(side="left", padx=(16, 4))
        ttk.Button(nav_row, text="Finish -> Next Sample (Enter)",
                   command=self._on_finish).pack(side="left", padx=(0, 4))
        ttk.Button(nav_row, text="Export Final Images",
                   command=self._on_export_final_images).pack(side="left", padx=(16, 4))

        # -- right: categories + mask types + channels + enhancements + summary --
        self._paned = paned
        right_outer = ttk.Frame(paned)
        paned.add(right_outer, weight=1)
        right_canvas = tk.Canvas(right_outer, highlightthickness=0, width=300,
                                  bg=qtheme.THEMES[qtheme.DEFAULT_THEME]["bg"])
        self._right_canvas = right_canvas
        right_scroll = ttk.Scrollbar(right_outer, orient="vertical", command=right_canvas.yview)
        right_canvas.configure(yscrollcommand=right_scroll.set)
        right_canvas.pack(side="left", fill="both", expand=True)
        right_scroll.pack(side="right", fill="y")
        right = ttk.Frame(right_canvas)
        right_window = right_canvas.create_window((0, 0), window=right, anchor="nw")
        right.bind("<Configure>", lambda e: right_canvas.configure(scrollregion=right_canvas.bbox("all")))
        right_canvas.bind("<Configure>", lambda e: right_canvas.itemconfig(right_window, width=e.width))

        ttk.Label(right, text="Annotation Categories",
                  font=SECTION_TITLE_FONT).pack(anchor="w", padx=(0, 4))
        self.category_frame = ttk.Frame(right)
        self.category_frame.pack(fill="x", padx=(0, 4))
        self._render_category_rows()
        ttk.Button(right, text="Add category...", command=self._add_category).pack(
            fill="x", padx=(0, 4), pady=(4, 0))
        cat_edit_row = ttk.Frame(right)
        cat_edit_row.pack(fill="x", padx=(0, 4), pady=(4, 0))
        ttk.Button(cat_edit_row, text="Rename selected...",
                   command=lambda: self._rename_category_ui(self.armed_category)).pack(
            side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(cat_edit_row, text="Delete selected",
                   command=lambda: self._delete_category_ui(self.armed_category)).pack(
            side="left", fill="x", expand=True)

        ttk.Label(right, text="Shapes to Mask",
                  font=SECTION_TITLE_FONT).pack(anchor="w", pady=(10, 0))
        self.mask_type_frame = ttk.Frame(right)
        self.mask_type_frame.pack(fill="x", padx=(0, 4))
        self._refresh_mask_type_panel()

        ttk.Label(right, text="Channels", font=SECTION_TITLE_FONT).pack(anchor="w", pady=(10, 0))
        self.channel_toggle_frame = ttk.Frame(right)
        self.channel_toggle_frame.pack(anchor="w", fill="x")

        self._build_enhancements_panel(right)

        ttk.Label(right, text="Dataset Summary", font=SECTION_TITLE_FONT).pack(anchor="w", pady=(10, 0))
        self.summary_tree = ttk.Treeview(
            right, columns=("plane", "tifs", "slices", "annots"), show="headings", height=3,
        )
        self.summary_tree.heading("plane", text="Plane")
        self.summary_tree.heading("tifs", text="Tifs done")
        self.summary_tree.heading("slices", text="Slices")
        self.summary_tree.heading("annots", text="# Annot.")
        for col, w in (("plane", 50), ("tifs", 65), ("slices", 55), ("annots", 60)):
            self.summary_tree.column(col, width=w, minwidth=w, anchor="center")
        self.summary_tree.pack(fill="x", padx=(0, 4), pady=(0, 6))
        for plane in qdata.PLANES:
            row_id = self.summary_tree.insert("", "end", values=(plane.upper(), "0/0", 0, 0))
            self._summary_rows[plane] = row_id

        ttk.Label(right, text="Per-Category Totals", font=SECTION_TITLE_FONT).pack(anchor="w", pady=(10, 0))
        self.category_summary_tree = ttk.Treeview(
            right, columns=("category", "slices", "annots"), show="headings", height=4,
        )
        self.category_summary_tree.heading("category", text="Category")
        self.category_summary_tree.heading("slices", text="Slices")
        self.category_summary_tree.heading("annots", text="# Annot.")
        for col, w in (("category", 110), ("slices", 60), ("annots", 60)):
            self.category_summary_tree.column(col, width=w, minwidth=w, anchor="center")
        self.category_summary_tree.pack(fill="x", padx=(0, 4), pady=(0, 10))

        def _on_right_mousewheel(event):
            if right.winfo_reqheight() <= right_canvas.winfo_height():
                return  # content already fits -- nothing to scroll
            right_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

        self._bind_mousewheel_recursive(right, _on_right_mousewheel, set(self._enh_wheel_exempt))

        self._build_process_tab(process_tab)

    def _bind_mousewheel_recursive(self, widget, handler, exempt: set):
        """Bind <MouseWheel> on `widget` and every descendant so scrolling
        anywhere in the right column scrolls its canvas -- Tk only delivers
        MouseWheel to the exact widget under the cursor, not to an ancestor,
        so each descendant needs its own binding. `exempt` skips widgets that
        already have their own wheel behavior (the gamma/contrast slider and
        number-box pairs)."""
        if widget not in exempt:
            widget.bind("<MouseWheel>", handler)
        for child in widget.winfo_children():
            self._bind_mousewheel_recursive(child, handler, exempt)

    # -- Process Images tab --------------------------------------------------
    def _build_process_tab(self, parent):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True, padx=10, pady=10)

        ttk.Label(frame, text="Generate xy/xz/yz samples from a raw z-stack",
                  font=SECTION_TITLE_FONT).pack(anchor="w")
        ttk.Label(frame, text="For every .tif found anywhere in the dataset folder "
                              "(previously-generated xy/xz/yz output folders are skipped), "
                              "picks a handful of random cross-sections per plane and writes them "
                              "out in the same xy/xz/yz sample format the Annotate tab reads. "
                              "Optionally crop each sample to a smaller, randomly-positioned pixel "
                              "region -- a crop size larger than a given source image's own "
                              "width/height is automatically reduced to fit, and noted in the log.",
                  wraplength=560, justify="left").pack(anchor="w", pady=(2, 8))

        folder_row = ttk.Frame(frame)
        folder_row.pack(fill="x", pady=(0, 4))
        ttk.Label(folder_row, text="Dataset folder:").pack(side="left")
        self.process_dataset_var = tk.StringVar(value=str(self.images_root))
        dataset_entry = ttk.Entry(folder_row, textvariable=self.process_dataset_var, width=55)
        dataset_entry.pack(side="left", padx=(4, 4), fill="x", expand=True)
        ttk.Button(folder_row, text="Browse...", command=self._choose_process_dataset_dir).pack(side="left")
        ttk.Button(folder_row, text="Read Metadata", command=self._on_read_metadata).pack(
            side="left", padx=(4, 0))

        metadata_box = ttk.LabelFrame(frame, text="Known Metadata Information")
        metadata_box.pack(fill="x", pady=(0, 8))
        self.metadata_text = tk.Text(metadata_box, height=6, state="disabled", wrap="word")
        self.metadata_text.pack(fill="x", padx=4, pady=4)
        self.theme_mgr.register(self.metadata_text)

        options_row = ttk.Frame(frame)
        options_row.pack(fill="x", pady=(0, 4))
        ttk.Label(options_row, text="Frames per plane:").pack(side="left")
        self.process_frames_var = tk.IntVar(value=qpreprocess.DEFAULT_FRAMES_PER_PLANE)
        frames_spin = tk.Spinbox(options_row, from_=1, to=200, width=5,
                                  textvariable=self.process_frames_var)
        frames_spin.pack(side="left", padx=(4, 16))
        self.theme_mgr.register(frames_spin)

        ttk.Label(options_row, text="Downsample:").pack(side="left")
        self.process_downsample_var = tk.IntVar(value=qpreprocess.DEFAULT_DOWNSAMPLE)
        downsample_spin = tk.Spinbox(options_row, from_=1, to=qpreprocess.MAX_DOWNSAMPLE, width=4,
                                      textvariable=self.process_downsample_var)
        downsample_spin.pack(side="left", padx=(4, 0))
        self.theme_mgr.register(downsample_spin)

        crop_row = ttk.Frame(frame)
        crop_row.pack(fill="x", pady=(0, 4))
        ttk.Label(crop_row, text="Crop X (px):").pack(side="left")
        self.process_crop_w_var = tk.StringVar(value="")
        crop_w_entry = ttk.Entry(crop_row, textvariable=self.process_crop_w_var, width=8)
        crop_w_entry.pack(side="left", padx=(4, 16))
        ttk.Label(crop_row, text="Crop Y (px):").pack(side="left")
        self.process_crop_h_var = tk.StringVar(value="")
        crop_h_entry = ttk.Entry(crop_row, textvariable=self.process_crop_h_var, width=8)
        crop_h_entry.pack(side="left", padx=(4, 16))
        ttk.Label(crop_row, text="Crop Z (px):").pack(side="left")
        self.process_crop_d_var = tk.StringVar(value="")
        crop_d_entry = ttk.Entry(crop_row, textvariable=self.process_crop_d_var, width=8)
        crop_d_entry.pack(side="left", padx=(4, 16))
        ttk.Label(crop_row, text="(blank = full size)").pack(side="left", padx=(0, 16))

        ttk.Label(crop_row, text="Crops per plane:").pack(side="left")
        self.process_crops_var = tk.IntVar(value=1)
        crops_spin = tk.Spinbox(crop_row, from_=1, to=50, width=4,
                                 textvariable=self.process_crops_var)
        crops_spin.pack(side="left", padx=(4, 0))
        self.theme_mgr.register(crops_spin)

        voxel_row = ttk.Frame(frame)
        voxel_row.pack(fill="x", pady=(0, 4))
        ttk.Label(voxel_row, text="Voxel size (µm) — X:").pack(side="left")
        self.process_voxel_x_var = tk.StringVar(value="")
        ttk.Entry(voxel_row, textvariable=self.process_voxel_x_var, width=10).pack(
            side="left", padx=(4, 16))
        ttk.Label(voxel_row, text="Y:").pack(side="left")
        self.process_voxel_y_var = tk.StringVar(value="")
        ttk.Entry(voxel_row, textvariable=self.process_voxel_y_var, width=10).pack(
            side="left", padx=(4, 16))
        ttk.Label(voxel_row, text="Z:").pack(side="left")
        self.process_voxel_z_var = tk.StringVar(value="")
        ttk.Entry(voxel_row, textvariable=self.process_voxel_z_var, width=10).pack(
            side="left", padx=(4, 16))
        ttk.Label(voxel_row, text="(blank = auto-detect from file metadata)").pack(side="left")

        run_row = ttk.Frame(frame)
        run_row.pack(fill="x", pady=(4, 8))
        self.process_run_button = ttk.Button(run_row, text="Run", command=self._on_run_process)
        self.process_run_button.pack(side="left")
        self.process_progress = ttk.Progressbar(run_row, mode="indeterminate", length=200)
        self.process_progress.pack(side="left", padx=(8, 0))

        ttk.Label(frame, text="Log", font=SECTION_TITLE_FONT).pack(anchor="w", pady=(8, 0))
        log_frame = ttk.Frame(frame)
        log_frame.pack(fill="both", expand=True)
        self.process_log = tk.Text(log_frame, height=16, state="disabled", wrap="word")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.process_log.yview)
        self.process_log.configure(yscrollcommand=log_scroll.set)
        self.process_log.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")
        self.theme_mgr.register(self.process_log)

        self._process_queue: "queue.Queue" = queue.Queue()

    def _unload_annotate_views(self):
        """Release any memory-mapped tif files the Annotate tab currently has
        open, so a batch run in this tab can freely overwrite them (Windows
        refuses to write to a file that's still memory-mapped elsewhere)."""
        for view in (self.view_xy, self.view_xz, self.view_yz):
            old_stack = view.stack
            if old_stack is not None:
                try:
                    old_stack._mmap.close()
                except Exception:
                    pass
            view.set_stack(None, None, None, None)
        self.current_sample = None
        self._active_leaf_id = None
        self._tier1_cache.clear()
        gc.collect()

    def _choose_process_dataset_dir(self):
        chosen = filedialog.askdirectory(
            title="Choose dataset folder", initialdir=self.process_dataset_var.get() or str(self.images_root))
        if chosen:
            self.process_dataset_var.set(chosen)
            self.images_root = Path(chosen)

    def _on_export_final_images(self):
        # Export reads annotations back from the on-disk GeoJSON (written by
        # Save for Later/Finish), not from a view's live in-memory shapes --
        # flush the currently-open sample's unsaved work first so drawing
        # and immediately exporting (without an explicit save) doesn't
        # silently export nothing for it.
        if self.current_sample is not None:
            self._save_current(mark_reviewed=False, silent=True)

        names = self.categories.names()
        if not names:
            messagebox.showinfo("No categories", "There are no categories to export.")
            return
        channel_labels = list(self._channel_labels)
        if not channel_labels:
            messagebox.showinfo("No channels", "Open a sample first so channels are known.")
            return
        self._show_export_channel_popup(names, channel_labels)

    def _show_export_channel_popup(self, names: List[str], channel_labels: List[str]):
        dialog = tk.Toplevel(self.root)
        dialog.update_idletasks()
        _set_app_icon(dialog)
        dialog.title("Export Final Images")
        dialog.transient(self.root)
        dialog.resizable(False, False)

        ttk.Label(dialog, text="Assign each category to a channel (unassigned categories are "
                               "skipped). A channel can only be assigned to one category.",
                  padding=(16, 16, 16, 8), wraplength=360, justify="left").pack()

        rows_frame = ttk.Frame(dialog)
        rows_frame.pack(padx=16, pady=(0, 8), fill="x")

        choice_values = ["(none)"] + channel_labels
        combo_vars: Dict[str, tk.StringVar] = {}
        for name in names:
            row = ttk.Frame(rows_frame)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=name, width=20, anchor="w").pack(side="left")
            var = tk.StringVar(value="(none)")
            combo = ttk.Combobox(row, textvariable=var, values=choice_values,
                                  state="readonly", width=14)
            combo.pack(side="left")
            combo_vars[name] = var

        button_row = ttk.Frame(dialog)
        button_row.pack(pady=(0, 16), padx=16)

        def do_export():
            selections = {name: var.get() for name, var in combo_vars.items()}
            assigned_labels = [v for v in selections.values() if v != "(none)"]
            if len(assigned_labels) != len(set(assigned_labels)):
                messagebox.showerror("Duplicate assignment",
                                      "Each channel can only be assigned to one category.")
                return
            category_channel_map = {
                name: (None if label == "(none)" else channel_labels.index(label))
                for name, label in selections.items()
            }
            dialog.destroy()
            self._choose_export_output_dir(category_channel_map)

        ttk.Button(button_row, text="Export", command=do_export).pack(side="left", padx=(0, 8))
        ttk.Button(button_row, text="Cancel", command=dialog.destroy).pack(side="left")

        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()

    def _choose_export_output_dir(self, category_channel_map: Dict[str, Optional[int]]):
        default_dir = str(self.images_root / "final_export")
        chosen = filedialog.askdirectory(title="Choose export output folder", initialdir=default_dir)
        if not chosen:
            return
        self._run_export_final_images(category_channel_map, Path(chosen))

    def _run_export_final_images(self, category_channel_map: Dict[str, Optional[int]], output_dir: Path):
        self.notebook.select(self.process_tab)
        self.process_run_button.config(state="disabled")
        self.process_progress.start(10)
        self._log_process_clear()
        self._log_process(f"Starting export to: {output_dir}")

        def worker():
            try:
                summary = qdata.export_final_images(
                    self.images_root, self.categories, category_channel_map, output_dir,
                    progress_cb=self._process_queue.put)
                self._process_queue.put(("__export_done__", summary))
            except Exception as e:
                self._process_queue.put(("__export_error__", str(e)))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, self._poll_process_queue)

    def _log_process(self, text: str):
        self.process_log.configure(state="normal")
        self.process_log.insert("end", text + "\n")
        self.process_log.see("end")
        self.process_log.configure(state="disabled")

    def _log_process_clear(self):
        self.process_log.configure(state="normal")
        self.process_log.delete("1.0", "end")
        self.process_log.configure(state="disabled")

    @staticmethod
    def _parse_crop_dim(s: str) -> Optional[int]:
        s = s.strip()
        if not s:
            return None
        try:
            v = int(s)
        except ValueError:
            return None
        return v if v > 0 else None

    @staticmethod
    def _parse_voxel_dim(s: str) -> Optional[float]:
        s = s.strip()
        if not s:
            return None
        try:
            v = float(s)
        except ValueError:
            return None
        return v if v > 0 else None

    def _on_read_metadata(self):
        dataset_dir = Path(self.process_dataset_var.get())
        summary = qpreprocess.read_metadata_summary(dataset_dir)
        self.metadata_text.configure(state="normal")
        self.metadata_text.delete("1.0", "end")
        self.metadata_text.insert("end", summary)
        self.metadata_text.configure(state="disabled")

    def _on_run_process(self):
        dataset_dir = Path(self.process_dataset_var.get())
        self.images_root = dataset_dir
        frames = max(1, self.process_frames_var.get())
        downsample = max(1, min(qpreprocess.MAX_DOWNSAMPLE, self.process_downsample_var.get()))
        crop_width = self._parse_crop_dim(self.process_crop_w_var.get())
        crop_height = self._parse_crop_dim(self.process_crop_h_var.get())
        crop_depth = self._parse_crop_dim(self.process_crop_d_var.get())
        crops_per_plane = max(1, self.process_crops_var.get())
        vx = self._parse_voxel_dim(self.process_voxel_x_var.get())
        vy = self._parse_voxel_dim(self.process_voxel_y_var.get())
        vz = self._parse_voxel_dim(self.process_voxel_z_var.get())
        voxel_size = (vx, vy, vz) if (vx is not None and vy is not None and vz is not None) else None
        if not dataset_dir.is_dir():
            messagebox.showerror("Error", f"Not a folder: {dataset_dir}")
            return
        if crops_per_plane > 1 and crop_width is None and crop_height is None and crop_depth is None:
            messagebox.showerror(
                "Crop Dimensions Not Specified",
                "Crops per plane is set to more than 1, but Crop X/Y/Z are all blank. "
                "With no crop size set, every crop variant would be an identical duplicate. "
                "Set at least one crop dimension, or set Crops per plane back to 1.")
            return

        # The Annotate tab may currently have a sample's tif files memory-mapped
        # open (e.g. the one that's auto-loaded on startup); on Windows, writing
        # to a memory-mapped file from elsewhere fails outright, so release the
        # Annotate tab's loaded views first -- harmless, the tree/sample list
        # itself is untouched and whatever was open can be reselected afterward.
        self._unload_annotate_views()

        self.process_run_button.config(state="disabled")
        self.process_progress.start(10)
        self._log_process_clear()
        crop_desc = f"{crop_width or 'full'}x{crop_height or 'full'}x{crop_depth or 'full'}"
        voxel_desc = f"manual X={vx} Y={vy} Z={vz} µm" if voxel_size else "auto-detect from file metadata"
        self._log_process(
            f"Starting: {dataset_dir}  (frames per plane = {frames}, downsample = {downsample}x, "
            f"crop = {crop_desc}, crops per plane = {crops_per_plane}, voxel size = {voxel_desc})")

        def worker():
            try:
                summary = qpreprocess.process_dataset_folder(
                    dataset_dir, frames, downsample, crop_width, crop_height, crops_per_plane,
                    voxel_size, progress_cb=self._process_queue.put, crop_depth=crop_depth)
                self._process_queue.put(("__done__", summary))
            except Exception as e:
                self._process_queue.put(("__error__", str(e)))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, self._poll_process_queue)

    def _poll_process_queue(self):
        try:
            while True:
                item = self._process_queue.get_nowait()
                if isinstance(item, tuple) and item[0] == "__done__":
                    self._on_process_finished(item[1])
                    return
                if isinstance(item, tuple) and item[0] == "__error__":
                    self._log_process(f"ERROR: {item[1]}")
                    self._on_process_finished(None)
                    return
                if isinstance(item, tuple) and item[0] == "__export_done__":
                    self._on_export_finished(item[1])
                    return
                if isinstance(item, tuple) and item[0] == "__export_error__":
                    self._log_process(f"ERROR: {item[1]}")
                    messagebox.showerror("Export failed",
                                          f"Export failed: {item[1]}\n\nSee the log for details.")
                    self._on_export_finished(None)
                    return
                self._log_process(str(item))
        except queue.Empty:
            pass
        self.root.after(100, self._poll_process_queue)

    def _on_export_finished(self, summary: Optional[dict]):
        self.process_progress.stop()
        self.process_run_button.config(state="normal")
        if summary is None:
            return
        self._log_process(f"Done. Exported={summary['exported']} "
                           f"Skipped categories={summary['skipped_categories']}")
        text = f"Exported {summary['exported']} img/mask pair(s)."
        if summary['skipped_categories']:
            text += f"\nSkipped (no channel assigned): {', '.join(summary['skipped_categories'])}"
        if summary['exported'] == 0:
            text += ("\n\nNo annotated frames were found for any assigned category. Make sure "
                     "the relevant samples have been drawn on and saved (Save for Later/Finish), "
                     "and that the category has at least one mask-eligible shape.")
        messagebox.showinfo("Export complete", text)

    def _on_process_finished(self, summary: Optional[dict]):
        self.process_progress.stop()
        self.process_run_button.config(state="normal")
        if summary is None:
            return
        self._log_process(f"Done. Processed={summary['processed']} Failed={summary['failed']}")
        self._show_processing_done_dialog(summary)

    def _show_processing_done_dialog(self, summary: dict):
        dialog = tk.Toplevel(self.root)
        dialog.update_idletasks()
        _set_app_icon(dialog)
        dialog.title("Processing complete")
        dialog.transient(self.root)
        dialog.resizable(False, False)

        text = f"Processed {summary['processed']} file(s)."
        if summary["failed"]:
            text += f" {summary['failed']} failed -- see the log for details."
        ttk.Label(dialog, text=text, padding=(16, 16, 16, 8)).pack()

        button_row = ttk.Frame(dialog)
        button_row.pack(pady=(0, 16), padx=16)

        def move_to_annotate():
            dialog.destroy()
            self._refresh_after_processing()

        ttk.Button(button_row, text="Move to Annotate", command=move_to_annotate).pack(
            side="left", padx=(0, 8))
        ttk.Button(button_row, text="Finish", command=dialog.destroy).pack(side="left")

        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()

    def _refresh_after_processing(self):
        self.samples = qdata.discover_samples(self.images_root)
        self._populate_tree()
        self._update_summary()
        self.notebook.select(self.annotate_tab)

    def _build_enhancements_panel(self, right):
        # self._enh_wheel_exempt is initialized in __init__ (toolbar smoothing
        # sliders built earlier in _build_ui already append to it).
        enh_box = ttk.LabelFrame(right, text="Enhancements (display only)")
        enh_box.pack(fill="x", pady=(10, 0), padx=(0, 4))

        gamma_row = ttk.Frame(enh_box)
        gamma_row.pack(fill="x", padx=6, pady=(6, 2))
        gamma_cb = tk.Checkbutton(gamma_row, text="Gamma", variable=self.enh_gamma_on,
                                   command=self._rerender_all)
        gamma_cb.pack(side="left")
        self.theme_mgr.register(gamma_cb)
        gamma_scale = tk.Scale(gamma_row, from_=0.1, to=3.0, resolution=0.05, orient=tk.HORIZONTAL,
                                variable=self.enh_gamma_val, length=110, showvalue=False,
                                command=lambda v: self._rerender_all())
        gamma_scale.pack(side="left", padx=(6, 0))
        gamma_scale.bind("<MouseWheel>", lambda e: self._nudge_float_var(self.enh_gamma_val, 0.05, e, 0.1, 3.0))
        self.theme_mgr.register(gamma_scale)
        self._enh_wheel_exempt.append(gamma_scale)
        gamma_spin = tk.Spinbox(gamma_row, from_=0.1, to=3.0, increment=0.05, width=5,
                                 textvariable=self.enh_gamma_val, command=self._rerender_all)
        gamma_spin.pack(side="left", padx=(4, 0))
        gamma_spin.bind("<Return>", lambda e: self._rerender_all())
        gamma_spin.bind("<MouseWheel>", lambda e: self._nudge_float_var(self.enh_gamma_val, 0.05, e, 0.1, 3.0))
        self.theme_mgr.register(gamma_spin)
        self._enh_wheel_exempt.append(gamma_spin)

        contrast_row = ttk.Frame(enh_box)
        contrast_row.pack(fill="x", padx=6, pady=2)
        contrast_cb = tk.Checkbutton(contrast_row, text="Contrast", variable=self.enh_contrast_on,
                                      command=self._rerender_all)
        contrast_cb.pack(side="left")
        self.theme_mgr.register(contrast_cb)
        contrast_scale = tk.Scale(contrast_row, from_=0.1, to=3.0, resolution=0.05, orient=tk.HORIZONTAL,
                                   variable=self.enh_contrast_val, length=110, showvalue=False,
                                   command=lambda v: self._rerender_all())
        contrast_scale.pack(side="left", padx=(6, 0))
        contrast_scale.bind("<MouseWheel>",
                             lambda e: self._nudge_float_var(self.enh_contrast_val, 0.05, e, 0.1, 3.0))
        self.theme_mgr.register(contrast_scale)
        self._enh_wheel_exempt.append(contrast_scale)
        contrast_spin = tk.Spinbox(contrast_row, from_=0.1, to=3.0, increment=0.05, width=5,
                                    textvariable=self.enh_contrast_val, command=self._rerender_all)
        contrast_spin.pack(side="left", padx=(4, 0))
        contrast_spin.bind("<Return>", lambda e: self._rerender_all())
        contrast_spin.bind("<MouseWheel>",
                            lambda e: self._nudge_float_var(self.enh_contrast_val, 0.05, e, 0.1, 3.0))
        self.theme_mgr.register(contrast_spin)
        self._enh_wheel_exempt.append(contrast_spin)

        eq_row = ttk.Frame(enh_box)
        eq_row.pack(fill="x", padx=6, pady=2)
        eq_cb = tk.Checkbutton(eq_row, text="Equalize (histogram)", variable=self.enh_equalize_on,
                                command=self._rerender_all)
        eq_cb.pack(side="left")
        self.theme_mgr.register(eq_cb)

        deconv_box = ttk.LabelFrame(enh_box, text="Richardson-Lucy Deconvolution")
        deconv_box.pack(fill="x", padx=6, pady=(4, 6))
        deconv_cb = tk.Checkbutton(deconv_box, text="Enabled", variable=self.enh_deconv_on,
                                    command=self._rerender_all)
        deconv_cb.pack(anchor="w", padx=6, pady=(4, 2))
        self.theme_mgr.register(deconv_cb)
        deconv_params = ttk.Frame(deconv_box)
        deconv_params.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Label(deconv_params, text="Iterations:").pack(side="left")
        iter_spin = tk.Spinbox(deconv_params, from_=1, to=50, width=4, textvariable=self.enh_deconv_iters,
                                command=self._rerender_all)
        iter_spin.pack(side="left", padx=(4, 0))
        self.theme_mgr.register(iter_spin)
        ttk.Label(deconv_params, text="PSF sigma:").pack(side="left", padx=(10, 0))
        sigma_spin = tk.Spinbox(deconv_params, from_=0.5, to=10.0, increment=0.5, width=5,
                                 textvariable=self.enh_deconv_sigma, command=self._rerender_all)
        sigma_spin.pack(side="left", padx=(4, 0))
        self.theme_mgr.register(sigma_spin)

    # -- theme ------------------------------------------------------------
    def _apply_tree_tag_colors(self, theme_name: str):
        t = qtheme.THEMES.get(theme_name, qtheme.THEMES[qtheme.DEFAULT_THEME])
        self.tree.tag_configure("unreviewed", foreground=t["fg"])

    def _on_theme_change(self, event=None):
        name = self.theme_var.get()
        self.theme_mgr.apply(name)
        self._apply_tree_tag_colors(name)
        t = qtheme.THEMES.get(name, qtheme.THEMES[qtheme.DEFAULT_THEME])
        self._right_canvas.configure(bg=t["bg"])

    def _update_ram_label(self):
        try:
            self.ram_var.set(f"RAM: {psutil.virtual_memory().percent:.0f}%")
        except Exception:
            pass
        self.root.after(2000, self._update_ram_label)

    # -- dataset tree ----------------------------------------------------
    def _status_tag(self, sample: qdata.SampleRef) -> str:
        if self.review.is_reviewed(sample):
            return "reviewed"
        if self.review.is_in_progress(sample):
            return "in_progress"
        return "unreviewed"

    def _leaf_kwargs(self, sample: qdata.SampleRef) -> dict:
        status = self._status_tag(sample)
        prefix = {"reviewed": "● ", "in_progress": "◐ ", "unreviewed": ""}[status]
        return {"text": f"{prefix}{sample.sample_id}", "tags": (status,)}

    def _populate_tree(self):
        self.tree.delete(*self.tree.get_children(""))
        self._dataset_nodes.clear()
        self._region_nodes.clear()
        self._day_nodes.clear()
        self._leaf_to_sample.clear()
        self._sample_to_leaf.clear()

        for sample in self.samples:
            dataset_id = self._dataset_nodes.get(sample.dataset)
            if dataset_id is None:
                dataset_id = self.tree.insert("", "end", text=sample.dataset, open=True)
                self._dataset_nodes[sample.dataset] = dataset_id

            region_key = (sample.dataset, sample.region)
            region_id = self._region_nodes.get(region_key)
            if region_id is None:
                region_id = self.tree.insert(dataset_id, "end", text=sample.region, open=True)
                self._region_nodes[region_key] = region_id

            day_key = (sample.dataset, sample.region, sample.day)
            day_id = self._day_nodes.get(day_key)
            if day_id is None:
                day_id = self.tree.insert(region_id, "end", text=sample.day, open=True)
                self._day_nodes[day_key] = day_id

            leaf_id = self.tree.insert(day_id, "end", **self._leaf_kwargs(sample))
            self._leaf_to_sample[leaf_id] = sample
            self._sample_to_leaf[sample.key] = leaf_id

    def _refresh_tree_status(self, sample: qdata.SampleRef):
        leaf_id = self._sample_to_leaf.get(sample.key)
        if leaf_id is None:
            return
        kwargs = self._leaf_kwargs(sample)
        self.tree.item(leaf_id, text=kwargs["text"], tags=kwargs["tags"])

    def _set_active_leaf(self, sample: qdata.SampleRef):
        if self._active_leaf_id is not None:
            try:
                self.tree.item(self._active_leaf_id, image="")
            except tk.TclError:
                pass
        leaf_id = self._sample_to_leaf.get(sample.key)
        if leaf_id is not None:
            self.tree.item(leaf_id, image=self._active_icon)
            self.tree.see(leaf_id)
        self._active_leaf_id = leaf_id

    def _on_tree_double_click(self, event):
        leaf_id = self.tree.identify_row(event.y)
        sample = self._leaf_to_sample.get(leaf_id)
        if sample is not None:
            self.load_sample(sample)

    # -- categories -----------------------------------------------------
    def _render_category_rows(self):
        for w in self.category_frame.winfo_children():
            w.destroy()
        self.category_row_widgets = {}
        for i, cat in enumerate(self.categories.categories):
            row = ttk.Frame(self.category_frame)
            row.pack(fill="x", pady=1)
            swatch = tk.Button(row, width=3, bg=qshapes.rgb_to_hex(cat["color"]),
                                command=lambda n=cat["name"]: self._change_category_color(n))
            swatch.is_color_swatch = True
            swatch.pack(side="left")
            plain_text = f"{i + 1}. {cat['name']}"
            label = ttk.Button(row, text=plain_text, command=lambda n=cat["name"]: self.arm_category(n))
            label.pack(side="left", fill="x", expand=True)
            label.bind("<Button-3>", lambda e, n=cat["name"]: self._show_category_menu(e, n))
            self.category_row_widgets[cat["name"]] = (label, plain_text)
        self._refresh_armed_highlight()

    def _refresh_armed_highlight(self):
        for name, (label, plain_text) in self.category_row_widgets.items():
            armed = name == self.armed_category
            label.configure(text=f"▶ {plain_text}" if armed else plain_text,
                             style="Armed.TButton" if armed else "TButton")

    def arm_category(self, name: str):
        self.armed_category = name
        self._refresh_armed_highlight()
        self._refresh_mask_type_panel()

    def _arm_by_index(self, i: int):
        names = self.categories.names()
        if 1 <= i <= len(names):
            self.arm_category(names[i - 1])

    def show_reassign_menu(self, view: OrthoDrawView, shape: dict, event):
        """Right-click on an already-drawn shape (that isn't an ellipse-edge
        rotate hit) pops this -- lets the shape be moved to a different
        category without redrawing it."""
        names = self.categories.names()
        if not names:
            return
        current = shape.get("category")
        menu = tk.Menu(self.root, tearoff=0)
        for name in names:
            label = f"Reassign to {name}" + ("  (current)" if name == current else "")
            menu.add_command(label=label, command=lambda n=name: self._reassign_shape(view, shape, n))
        menu.tk_popup(event.x_root, event.y_root)

    def show_view_context_menu(self, view: OrthoDrawView, event):
        """Right-click on empty canvas space (no ellipse edge or shape hit)
        pops this -- quick access to clearing just this pane's current
        frame, or resetting zoom on all three panes."""
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Clear slice", command=view.clear_frame)
        menu.add_command(label="Reset Zoom", command=self._reset_zoom_all)
        menu.tk_popup(event.x_root, event.y_root)

    def _reassign_shape(self, view: OrthoDrawView, shape: dict, new_category: str):
        shape["category"] = new_category
        shape["category_slug"] = self.categories.slug_of(new_category)
        shape["color"] = list(self.categories.color_of(new_category))
        view.dirty = True
        view._do_render()

    def _show_category_menu(self, event, name: str):
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Rename...", command=lambda: self._rename_category_ui(name))
        menu.add_command(label="Delete", command=lambda: self._delete_category_ui(name))
        menu.tk_popup(event.x_root, event.y_root)

    def _change_category_color(self, name: str):
        current = self.categories.color_of(name)
        picked = colorchooser.askcolor(color=qshapes.rgb_to_hex(current), title=f"Color for {name}")
        if not picked or not picked[0]:
            return
        rgb = tuple(int(c) for c in picked[0])
        self.categories.set_color(name, rgb)
        for view in (self.view_xy, self.view_xz, self.view_yz):
            changed = False
            for shapes_list in view.frame_shapes.values():
                for shape in shapes_list:
                    if shape.get("category") == name:
                        shape["color"] = list(rgb)
                        changed = True
            if changed:
                view.dirty = True
                view._do_render()
        self._render_category_rows()
        qdata.write_category_manifest(self.images_root, self.categories)

    def _add_category(self):
        name = simpledialog.askstring("Add category", "Category name:")
        if not name:
            return
        picked = colorchooser.askcolor(title=f"Color for {name}")
        if not picked or not picked[0]:
            return
        rgb = tuple(int(c) for c in picked[0])
        try:
            self.categories.add_category(name, rgb)
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return
        self._render_category_rows()
        if not self.armed_category:
            self.arm_category(name)
        else:
            self._refresh_mask_type_panel()
        qdata.write_category_manifest(self.images_root, self.categories)

    def _rename_category_ui(self, name: str):
        if not name:
            return
        new_name = simpledialog.askstring("Rename category", f"New name for '{name}':", initialvalue=name)
        if not new_name or new_name == name:
            return
        try:
            old_slug, new_slug = self.categories.rename_category(name, new_name)
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return
        files_updated, folders_renamed = qdata.rename_category_everywhere(
            name, new_name, old_slug, new_slug, self.samples)
        for plane, view in self._plane_views():
            for shapes_list in view.frame_shapes.values():
                for shape in shapes_list:
                    if shape.get("category") == name or shape.get("category_slug") == old_slug:
                        shape["category"] = new_name
                        shape["category_slug"] = new_slug
        if self.armed_category == name:
            self.armed_category = new_name
        self._render_category_rows()
        self._refresh_mask_type_panel()
        self._update_summary()
        qdata.write_category_manifest(self.images_root, self.categories)
        messagebox.showinfo("Renamed", f"Renamed '{name}' to '{new_name}' "
                                        f"({files_updated} file(s), {folders_renamed} folder(s) updated).")

    def _delete_category_ui(self, name: str):
        if not name:
            return
        slug = self.categories.slug_of(name)
        usage = qdata.category_usage(slug, self.samples) if slug else {}
        if usage:
            detail = "\n".join(f"  {key}: {count} shape(s)" for key, count in usage.items())
            messagebox.showerror(
                "Category in use",
                f"Can't delete '{name}' -- it's still used by:\n{detail}\n\n"
                "Rename it instead, or remove those shapes first.",
            )
            return
        if not messagebox.askyesno("Delete category", f"Delete category '{name}'?"):
            return
        self.categories.remove_category(name)
        if self.armed_category == name:
            names = self.categories.names()
            self.armed_category = names[0] if names else ""
        self._render_category_rows()
        self._refresh_mask_type_panel()
        qdata.write_category_manifest(self.images_root, self.categories)

    # -- mask-eligible shape types, configured per armed category ------------
    def _refresh_mask_type_panel(self):
        for w in self.mask_type_frame.winfo_children():
            w.destroy()
        if not self.armed_category:
            ttk.Label(self.mask_type_frame, text="(no category armed)").pack(anchor="w")
            return
        mask_types = self.categories.mask_types_of(self.armed_category)
        row1 = ttk.Frame(self.mask_type_frame)
        row1.pack(fill="x", anchor="w")
        row2 = ttk.Frame(self.mask_type_frame)
        row2.pack(fill="x", anchor="w")
        for shape_type, label, row in (
            ("brush", "Brush", row1), ("ellipse", "Ellipse", row1), ("polygon", "Polygon", row1),
            ("rectangle", "Rectangle", row2), ("polyline", "Polyline", row2),
        ):
            var = tk.BooleanVar(value=bool(mask_types.get(shape_type, False)))
            cb = tk.Checkbutton(row, text=label, variable=var,
                                 command=lambda st=shape_type, v=var: self._on_mask_type_toggle(st, v))
            cb.pack(side="left", padx=(0, 8))
            self.theme_mgr.register(cb)

    def _on_mask_type_toggle(self, shape_type: str, var: tk.BooleanVar):
        if not self.armed_category:
            return
        self.categories.set_mask_type(self.armed_category, shape_type, var.get())
        qdata.write_category_manifest(self.images_root, self.categories)

    # -- sample loading ----------------------------------------------------
    def _choose_root(self):
        chosen = filedialog.askdirectory(title="Choose Example_images folder",
                                          initialdir=str(self.images_root))
        if not chosen:
            return
        self.images_root = Path(chosen)
        self.process_dataset_var.set(str(self.images_root))
        self.samples = qdata.discover_samples(self.images_root)
        self._populate_tree()
        if self.samples:
            self.load_sample(self.samples[0])
        else:
            messagebox.showinfo("No samples found", "No *_sample.tif files were found under that folder.")
        qdata.write_category_manifest(self.images_root, self.categories)
        self._update_summary()

    def _any_dirty(self) -> bool:
        return any(v.dirty for v in (self.view_xy, self.view_xz, self.view_yz))

    def load_sample(self, sample: qdata.SampleRef):
        if self.current_sample is not None and self.current_sample.key != sample.key and self._any_dirty():
            self._save_current(mark_reviewed=False, silent=True)

        self.current_sample = sample
        max_channels = 1
        channel_labels = None
        for plane, view in self._plane_views():
            tif_path = sample.tif_paths.get(plane)
            if tif_path is None:
                message = f"No {plane.upper()} view available for {sample.label}"
                view.set_stack(None, None, None, None, message=message)
                continue
            stack = qdata.load_stack(tif_path)
            positions = qdata.load_positions(tif_path)
            frame_shapes = qdata.load_annotations(tif_path)
            view.set_stack(stack, positions, frame_shapes, tif_path)
            if stack.ndim == 4:
                max_channels = max(max_channels, stack.shape[-1])
            if channel_labels is None:
                channel_labels = qdata.load_channel_labels(tif_path)

        self._tier1_cache.clear()
        self._rebuild_channel_toggles(max_channels, channel_labels)
        self._set_active_leaf(sample)
        self.status_var.set(f"Loaded: {sample.label}")

    # -- toolbar actions ------------------------------------------------
    def _on_tool_change(self):
        for view in (self.view_xy, self.view_xz, self.view_yz):
            view._cancel_draft()
            view._do_render()
        if self.tool_var.get() == "polyline":
            self.polyline_smooth_check.pack(side="left", padx=(8, 0), after=self._polyline_radio)
            self.polyline_smooth_scale.pack(side="left", padx=(4, 0), after=self.polyline_smooth_check)
            self.polyline_smooth_spin.pack(side="left", padx=(4, 0), after=self.polyline_smooth_scale)
        else:
            self.polyline_smooth_check.pack_forget()
            self.polyline_smooth_scale.pack_forget()
            self.polyline_smooth_spin.pack_forget()
        if self.tool_var.get() == "polygon":
            self.polygon_smooth_check.pack(side="left", padx=(8, 0), after=self._polyline_radio)
            self.polygon_smooth_scale.pack(side="left", padx=(4, 0), after=self.polygon_smooth_check)
            self.polygon_smooth_spin.pack(side="left", padx=(4, 0), after=self.polygon_smooth_scale)
        else:
            self.polygon_smooth_check.pack_forget()
            self.polygon_smooth_scale.pack_forget()
            self.polygon_smooth_spin.pack_forget()

    def _on_smooth_all_toggle(self):
        for view in (self.view_xy, self.view_xz, self.view_yz):
            view._do_render()

    def _undo(self):
        if self.active_view is not None:
            self.active_view.undo_last_shape()

    def _clear_slice(self):
        if self.active_view is not None:
            self.active_view.clear_frame()

    def _reset_zoom_all(self):
        for view in (self.view_xy, self.view_xz, self.view_yz):
            view.reset_zoom()

    def _nudge_pan(self, dx: int, dy: int, step: int = 40):
        view = self.active_view
        if view is None or view._pan is None:
            return
        view._pan = (view._pan[0] + dx * step / view._scale,
                     view._pan[1] + dy * step / view._scale)
        view._do_render()

    # -- save / finish workflow -------------------------------------------
    def _auto_close_open_brush_strokes(self):
        for view in (self.view_xy, self.view_xz, self.view_yz):
            qshapes.close_open_brush_strokes(view.frame_shapes)

    def _save_current(self, mark_reviewed: bool, silent: bool = False) -> bool:
        sample = self.current_sample
        if sample is None:
            return False
        if mark_reviewed:
            self._auto_close_open_brush_strokes()
            for view in (self.view_xy, self.view_xz, self.view_yz):
                view._do_render()

        saved_any = False
        for plane, view in self._plane_views():
            if view.tif_path is None or not any(view.frame_shapes.values()):
                continue
            qdata.save_annotations(view.tif_path, plane, view.image_shape, view.frame_shapes,
                                    self.categories, force_smooth=self.smooth_all_var.get(),
                                    smooth_amount=self.smooth_all_amount_var.get())
            view.dirty = False
            saved_any = True

        if mark_reviewed:
            self.review.mark_reviewed(sample)
        elif saved_any:
            self.review.mark_saved(sample)

        self._refresh_tree_status(sample)
        self._update_summary()
        if not silent:
            verb = "Finished" if mark_reviewed else "Saved for later"
            self.status_var.set(f"{verb}: {sample.label}")
        return saved_any

    def _on_save_for_later(self):
        if self.current_sample is None:
            return
        self._save_current(mark_reviewed=False, silent=False)

    def _on_finish(self):
        self._finish_and_next()

    def _finish_and_next(self):
        if self.current_sample is None:
            return
        finished_sample = self.current_sample
        self._save_current(mark_reviewed=True, silent=True)
        self.status_var.set(f"Finished: {finished_sample.label}")
        self._advance_to_next_unreviewed()

    def _go_next(self):
        if not self.samples or self.current_sample is None:
            return
        idx = next((i for i, s in enumerate(self.samples) if s.key == self.current_sample.key), 0)
        self.load_sample(self.samples[(idx + 1) % len(self.samples)])

    def _go_prev(self):
        if not self.samples or self.current_sample is None:
            return
        idx = next((i for i, s in enumerate(self.samples) if s.key == self.current_sample.key), 0)
        self.load_sample(self.samples[(idx - 1) % len(self.samples)])

    def _advance_to_next_unreviewed(self):
        if not self.samples:
            return
        idx = next((i for i, s in enumerate(self.samples) if s.key == self.current_sample.key), 0)
        for offset in range(1, len(self.samples) + 1):
            candidate = self.samples[(idx + offset) % len(self.samples)]
            if not self.review.is_reviewed(candidate):
                self.load_sample(candidate)
                return
        messagebox.showinfo("All done", "Every sample has been marked Finished.")

    # -- dataset-wide summary ----------------------------------------------
    def _update_summary(self):
        stats = {p: {"tifs_total": 0, "tifs_done": 0, "slices": 0, "annotations": 0}
                 for p in qdata.PLANES}
        cat_stats: Dict[str, Dict[str, int]] = {
            name: {"slices": 0, "annotations": 0} for name in self.categories.names()
        }
        cat_slice_seen: Dict[str, set] = {name: set() for name in self.categories.names()}

        for sample in self.samples:
            reviewed = self.review.is_reviewed(sample)
            for plane in qdata.PLANES:
                tif_path = sample.tif_paths.get(plane)
                if tif_path is None:
                    continue
                s = stats[plane]
                s["tifs_total"] += 1
                if reviewed:
                    s["tifs_done"] += 1
                frames = qdata.load_annotations(tif_path)
                s["slices"] += sum(1 for shapes_list in frames.values() if shapes_list)
                s["annotations"] += sum(len(shapes_list) for shapes_list in frames.values())
                for frame_idx, shapes_list in frames.items():
                    for shape in shapes_list:
                        cat = shape.get("category")
                        if cat not in cat_stats:
                            continue
                        cat_stats[cat]["annotations"] += 1
                        cat_slice_seen[cat].add((sample.key, plane, frame_idx))

        for plane in qdata.PLANES:
            s = stats[plane]
            row_id = self._summary_rows.get(plane)
            if row_id is not None:
                self.summary_tree.item(row_id, values=(
                    plane.upper(), f"{s['tifs_done']}/{s['tifs_total']}", s["slices"], s["annotations"],
                ))

        self.category_summary_tree.delete(*self.category_summary_tree.get_children(""))
        self._category_summary_rows = {}
        for name in self.categories.names():
            row_id = self.category_summary_tree.insert(
                "", "end", values=(name, len(cat_slice_seen.get(name, ())), cat_stats[name]["annotations"]))
            self._category_summary_rows[name] = row_id

    # -- channels -----------------------------------------------------------
    def _rebuild_channel_toggles(self, n_channels: int, labels: Optional[List[Optional[str]]] = None):
        for w in self.channel_toggle_frame.winfo_children():
            w.destroy()
        self.enabled_channels = [True] * n_channels
        self.channel_greyscale = [False] * n_channels
        self._channel_labels = [(labels[c] if labels and c < len(labels) and labels[c] else f"Ch {c}")
                                 for c in range(n_channels)]
        self._channel_vars = []
        self._channel_grey_vars = []
        self._channel_brightness_vars = []
        self._channel_checkbuttons = []
        for c in range(n_channels):
            row = ttk.Frame(self.channel_toggle_frame)
            row.pack(anchor="w", fill="x")
            row.bind("<Button-3>", lambda e, c=c: self._show_channel_context_menu(c, e))

            enabled_var = tk.BooleanVar(value=True)
            enabled_cb = tk.Checkbutton(row, text=self._channel_labels[c], variable=enabled_var,
                                         command=lambda c=c, v=enabled_var: self._on_channel_toggle(c, v))
            enabled_cb.pack(side="left")
            enabled_cb.bind("<Button-3>", lambda e, c=c: self._show_channel_context_menu(c, e))
            self.theme_mgr.register(enabled_cb)
            self._channel_vars.append(enabled_var)
            self._channel_checkbuttons.append(enabled_cb)

            grey_var = tk.BooleanVar(value=False)
            grey_cb = tk.Checkbutton(row, text="Greyscale", variable=grey_var,
                                      command=lambda c=c, v=grey_var: self._on_channel_greyscale_toggle(c, v))
            grey_cb.pack(side="left", padx=(8, 0))
            grey_cb.bind("<Button-3>", lambda e, c=c: self._show_channel_context_menu(c, e))
            self.theme_mgr.register(grey_cb)
            self._channel_grey_vars.append(grey_var)

            brightness_var = tk.DoubleVar(value=1.0)
            brightness_scale = tk.Scale(row, from_=0.0, to=3.0, resolution=0.05, orient=tk.HORIZONTAL,
                                         variable=brightness_var, length=80, showvalue=True,
                                         command=lambda v, c=c: self._rerender_all())
            brightness_scale.pack(side="left", padx=(8, 0))
            brightness_scale.bind("<MouseWheel>", lambda e, c=c: self._nudge_float_var(
                self._channel_brightness_vars[c], 0.05, e, 0.0, 3.0))
            self.theme_mgr.register(brightness_scale)
            self._enh_wheel_exempt.append(brightness_scale)
            self._channel_brightness_vars.append(brightness_var)

            rename_btn = ttk.Button(row, text="✎", width=2,
                                     command=lambda c=c: self._show_rename_channel_dialog(c))
            rename_btn.pack(side="left", padx=(8, 0))
        self._rerender_all()

    def _on_channel_toggle(self, c: int, var: tk.BooleanVar):
        self.enabled_channels[c] = var.get()
        self._rerender_all()

    def _on_channel_greyscale_toggle(self, c: int, var: tk.BooleanVar):
        self.channel_greyscale[c] = var.get()
        self._rerender_all()

    def _show_channel_context_menu(self, c: int, event):
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Rename...", command=lambda: self._show_rename_channel_dialog(c))
        menu.tk_popup(event.x_root, event.y_root)

    def _show_rename_channel_dialog(self, c: int):
        current = self._channel_labels[c]
        dialog = tk.Toplevel(self.root)
        dialog.update_idletasks()
        _set_app_icon(dialog)
        dialog.title("Channel label")
        dialog.transient(self.root)
        dialog.resizable(False, False)

        ttk.Label(dialog, text="Label:").pack(padx=16, pady=(16, 4), anchor="w")
        name_var = tk.StringVar(value=current)
        entry = ttk.Entry(dialog, textvariable=name_var, width=30)
        entry.pack(padx=16, pady=(0, 8), fill="x")
        entry.select_range(0, "end")
        entry.focus_set()

        global_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(dialog, text="Global channel rename", variable=global_var).pack(
            padx=16, pady=(0, 8), anchor="w")

        button_row = ttk.Frame(dialog)
        button_row.pack(pady=(0, 16), padx=16)

        def do_rename():
            new_label = name_var.get().strip()
            apply_globally = global_var.get()
            dialog.destroy()
            if not new_label:
                return
            self._apply_channel_rename(c, new_label, apply_globally)

        ttk.Button(button_row, text="Rename", command=do_rename).pack(side="left", padx=(0, 8))
        ttk.Button(button_row, text="Cancel", command=dialog.destroy).pack(side="left")

        dialog.bind("<Return>", lambda e: do_rename())
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()

    def _apply_channel_rename(self, c: int, new_label: str, apply_globally: bool):
        self._channel_labels[c] = new_label
        self._channel_checkbuttons[c].config(text=new_label)
        for plane, view in self._plane_views():
            if view.tif_path is not None:
                qdata.save_channel_labels(view.tif_path, self._channel_labels)

        if apply_globally:
            updated, skipped = qdata.rename_channel_everywhere(c, new_label, self.samples)
            msg = f"Updated {updated} plane file(s)."
            if skipped:
                msg += f" Skipped {skipped} file(s) with fewer than {c + 1} channel(s)."
            messagebox.showinfo("Applied to all samples", msg)

    def _rerender_all(self):
        for view in (self.view_xy, self.view_xz, self.view_yz):
            view._do_render()

    def _nudge_float_var(self, var: tk.DoubleVar, step: float, event, lo: float, hi: float):
        delta = step if event.delta > 0 else -step
        new_val = max(lo, min(hi, round(var.get() + delta, 3)))
        var.set(new_val)
        self._rerender_all()

    # -- display composition: channel mix + enhancements (two-tier cache) ---
    def _tier1_key(self, cache_key):
        return (cache_key, tuple(self.enabled_channels), tuple(self.channel_greyscale),
                self.enh_equalize_on.get(), self.enh_deconv_on.get(),
                self.enh_deconv_iters.get(), round(self.enh_deconv_sigma.get(), 2))

    def compose_frame(self, frame: np.ndarray, cache_key: Optional[tuple] = None) -> np.ndarray:
        """Composite a raw frame into an (H, W, 3) uint8 display image:
        per-channel enable/disable + greyscale, deconvolution, histogram
        equalization, gamma, and contrast -- all display-only, never alters
        what gets burned into a saved annot.tif/mask.tif. Deconvolution and
        equalization (the expensive tier) are cached per (cache_key, channel
        state, those two settings) so dragging the cheap gamma/contrast
        sliders never re-triggers them."""
        a = np.asarray(frame)
        if a.ndim == 2:
            a = a[:, :, None]
        channels = a.shape[2]
        if not self.enabled_channels or len(self.enabled_channels) != channels:
            return to_uint8_gray(frame)

        tier1_key = self._tier1_key(cache_key) if cache_key is not None else None
        processed = self._tier1_cache.get(tier1_key) if tier1_key is not None else None
        if processed is None:
            processed = []
            for c in range(channels):
                if not self.enabled_channels[c]:
                    processed.append(None)
                    continue
                chan = a[:, :, c].astype(np.float32)
                lo, hi = float(chan.min()), float(chan.max())
                chan = (chan - lo) / (hi - lo) if hi > lo else np.zeros_like(chan)
                if self.enh_deconv_on.get():
                    try:
                        psf = _gaussian_psf(self.enh_deconv_sigma.get())
                        chan = restoration.richardson_lucy(
                            chan, psf, num_iter=max(1, self.enh_deconv_iters.get()), clip=True)
                    except Exception:
                        pass
                if self.enh_equalize_on.get():
                    try:
                        chan = exposure.equalize_hist(chan)
                    except Exception:
                        pass
                processed.append(np.clip(chan, 0.0, 1.0).astype(np.float32))
            if tier1_key is not None:
                self._tier1_cache[tier1_key] = processed
                self._tier1_cache.move_to_end(tier1_key)
                while len(self._tier1_cache) > TIER1_CACHE_MAX:
                    self._tier1_cache.popitem(last=False)

        gamma_on = self.enh_gamma_on.get()
        gamma_val = max(0.05, self.enh_gamma_val.get())
        contrast_on = self.enh_contrast_on.get()
        contrast_val = self.enh_contrast_val.get()

        out = np.zeros((a.shape[0], a.shape[1], 3), dtype=np.float32)
        any_enabled = False
        for c in range(channels):
            chan = processed[c]
            if chan is None:
                continue
            any_enabled = True
            if gamma_on:
                chan = np.power(chan, 1.0 / gamma_val)
            if contrast_on:
                chan = np.clip((chan - 0.5) * contrast_val + 0.5, 0.0, 1.0)
            if c < len(self._channel_brightness_vars):
                chan = np.clip(chan * self._channel_brightness_vars[c].get(), 0.0, 1.0)
            greyscale = c < len(self.channel_greyscale) and self.channel_greyscale[c]
            color = (255, 255, 255) if greyscale else CHANNEL_PALETTE[c % len(CHANNEL_PALETTE)]
            color_arr = np.array(color, dtype=np.float32) / 255.0
            out += (chan * 255.0)[:, :, None] * color_arr[None, None, :]
        if not any_enabled:
            return np.zeros((a.shape[0], a.shape[1], 3), dtype=np.uint8)
        return np.clip(out, 0, 255).astype(np.uint8)

    # -- keyboard shortcuts --------------------------------------------------
    def _bind_shortcuts(self):
        def guarded(handler):
            return lambda e: handler() if _shortcuts_enabled(self.root) else None

        for key, tool in (("b", "brush"), ("e", "ellipse"), ("p", "polygon"),
                           ("r", "rectangle"), ("l", "polyline")):
            self.root.bind(key, guarded(lambda t=tool: self._set_tool(t)))
            self.root.bind(key.upper(), guarded(lambda t=tool: self._set_tool(t)))

        for i in range(1, 10):
            self.root.bind(str(i), guarded(lambda i=i: self._arm_by_index(i)))

        for key, (dx, dy) in (("w", (0, -1)), ("s", (0, 1)), ("a", (-1, 0)), ("d", (1, 0))):
            self.root.bind(key, guarded(lambda dx=dx, dy=dy: self._nudge_pan(dx, dy)))
            self.root.bind(key.upper(), guarded(lambda dx=dx, dy=dy: self._nudge_pan(dx, dy)))

        self.root.bind("<Return>", guarded(self._finish_and_next))
        self.root.bind("<Control-s>", lambda e: self._on_save_for_later())
        self.root.bind("<Control-z>", lambda e: self._undo())
        self.root.bind("<KeyPress-space>", lambda e: self._set_space_held(True))
        self.root.bind("<KeyRelease-space>", lambda e: self._set_space_held(False))

    def _set_tool(self, name: str):
        self.tool_var.set(name)
        self._on_tool_change()

    def _set_space_held(self, held: bool):
        if held == self.space_held:
            return
        self.space_held = held
        for view in (self.view_xy, self.view_xz, self.view_yz):
            view.set_pan_cursor(held)
