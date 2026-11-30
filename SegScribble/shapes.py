"""Vector annotation shapes: brush strokes, ellipses, polygons, rectangles,
and polylines.

Shapes are plain JSON-serializable dicts (no custom classes) so they can be
written straight to/read straight from the GeoJSON annotation file (see
geojson_io.py). All coordinates and widths are stored in *source image pixel
space*, never display/canvas space, so a shape rasterizes the same way
regardless of what zoom level the annotator window happened to be at when it
was drawn.

Every shape carries a frozen `category` (the name of the category that was
armed when it was drawn -- changing that category's color later does not
retroactively recolor already-drawn shapes, matching seg_check's mark/category
behavior). Whether a shape type contributes to a category's training mask is
configured once per (category, shape type) on `CategoryConfig.mask_types`
(see data.py) -- not per individual shape -- and passed into
`rasterize_category_mask` at mask-generation time.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

CLOSE_GAP_PX = 10  # min(distance) to call a brush stroke's ends "closed"
DASH_ON_PX = 3
DASH_OFF_PX = 2

# Per-channel pseudo-color, cycling if there are more channels than colors --
# shared by the live Annotate view (app.py's compose_frame) and the saved
# _annot.tif/_annotfill.tif preview (data.py's _to_uint8_rgb_frame) so the
# two can never drift out of sync with each other.
CHANNEL_PALETTE = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 0, 255), (0, 255, 255), (255, 255, 0),
    (255, 255, 255),
]


def rgb_to_hex(rgb) -> str:
    r, g, b = (int(c) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def composite_all_channels_to_uint8_rgb(frame: np.ndarray) -> np.ndarray:
    """Composite every channel of `frame` into one (H, W, 3) uint8 RGB
    preview: per-channel min-max normalize to [0,1], multiply by that
    channel's CHANNEL_PALETTE color (cycling if there are more channels
    than palette entries), sum, and clip -- the same algorithm the live
    Annotate tab's own channel compositing uses (app.py's compose_frame),
    minus its optional display-only enhancements (gamma/contrast/
    deconvolution/equalization), so every channel is represented instead
    of only the first 3."""
    a = np.asarray(frame)
    if a.ndim == 2:
        a = a[:, :, None]
    out = np.zeros((a.shape[0], a.shape[1], 3), dtype=np.float32)
    for c in range(a.shape[2]):
        chan = a[:, :, c].astype(np.float32)
        lo, hi = float(chan.min()), float(chan.max())
        chan = (chan - lo) / (hi - lo) if hi > lo else np.zeros_like(chan)
        color = np.array(CHANNEL_PALETTE[c % len(CHANNEL_PALETTE)], dtype=np.float32) / 255.0
        out += (chan * 255.0)[:, :, None] * color[None, None, :]
    return np.clip(out, 0, 255).astype(np.uint8)


def is_brush_closed(points: List[Tuple[float, float]], width_px: float) -> bool:
    if len(points) < 3:
        return False
    (x0, y0), (x1, y1) = points[0], points[-1]
    return math.hypot(x1 - x0, y1 - y0) <= max(CLOSE_GAP_PX, width_px)


def make_brush(points, width_px: int, color: Tuple[int, int, int], category: Optional[str] = None,
               closed: bool = None, closed_via_neighbor: bool = False) -> dict:
    pts = [[float(x), float(y)] for x, y in points]
    if closed is None:
        closed = is_brush_closed(pts, width_px)
    return {"type": "brush", "points": pts, "width_px": int(width_px),
            "color": list(color), "closed": bool(closed), "category": category,
            "closed_via_neighbor": bool(closed_via_neighbor)}


def make_ellipse(cx: float, cy: float, rx: float, ry: float, color: Tuple[int, int, int],
                  category: Optional[str] = None, rotation: float = 0.0) -> dict:
    return {"type": "ellipse", "cx": float(cx), "cy": float(cy),
            "rx": float(rx), "ry": float(ry), "color": list(color), "rotation": float(rotation),
            "category": category}


def make_polygon(points, color: Tuple[int, int, int], category: Optional[str] = None,
                  smooth: bool = False, smooth_amount: float = 1.0) -> dict:
    return {"type": "polygon", "points": [[float(x), float(y)] for x, y in points],
            "color": list(color), "category": category, "smooth": bool(smooth),
            "smooth_amount": float(smooth_amount)}


def make_rectangle(x0: float, y0: float, x1: float, y1: float, color: Tuple[int, int, int],
                    category: Optional[str] = None) -> dict:
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    return {"type": "rectangle", "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "color": list(color), "category": category}


def make_polyline(points, color: Tuple[int, int, int], category: Optional[str] = None,
                   width_px: int = 2, smooth: bool = False, smooth_amount: float = 1.0) -> dict:
    return {"type": "polyline", "points": [[float(x), float(y)] for x, y in points],
            "width_px": int(width_px), "color": list(color), "category": category,
            "smooth": bool(smooth), "smooth_amount": float(smooth_amount)}


def catmull_rom_points(points, samples_per_segment: int = 12, tension: float = 0.0) -> List[Tuple[float, float]]:
    """Resample a polyline as a Cardinal/Catmull-Rom spline that passes through
    every original point -- used to render a smoothed curve without altering
    the stored control points (so node-dragging keeps editing the real nodes,
    not samples of the curve). `tension` in [0, 1]: 0 is the standard
    (loosest, most-rounded) Catmull-Rom curve; 1 scales tangents to zero, so
    the curve hugs the straight-line path between points much more closely
    (more faithful to the original clicked shape)."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < 3:
        return pts
    padded = [pts[0]] + pts + [pts[-1]]
    scale = (1.0 - tension) * 0.5
    result: List[Tuple[float, float]] = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        m1x, m1y = scale * (p2[0] - p0[0]), scale * (p2[1] - p0[1])
        m2x, m2y = scale * (p3[0] - p1[0]), scale * (p3[1] - p1[1])
        for step in range(samples_per_segment):
            t = step / samples_per_segment
            t2, t3 = t * t, t * t * t
            h00, h10 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t
            h01, h11 = -2 * t3 + 3 * t2, t3 - t2
            x = h00 * p1[0] + h10 * m1x + h01 * p2[0] + h11 * m2x
            y = h00 * p1[1] + h10 * m1y + h01 * p2[1] + h11 * m2y
            result.append((x, y))
    result.append(pts[-1])
    return result


def catmull_rom_points_closed(points, samples_per_segment: int = 12,
                               tension: float = 0.0) -> List[Tuple[float, float]]:
    """Cyclic Catmull-Rom/Cardinal spline for a *closed* ring (e.g. a
    polygon): unlike `catmull_rom_points`, neighbors wrap around via modulo
    indexing (no padding/duplicating the endpoints), so the curve blends
    smoothly across the seam between the last and first node too. See
    `catmull_rom_points` for what `tension` does."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    n = len(pts)
    if n < 3:
        return pts
    scale = (1.0 - tension) * 0.5
    result: List[Tuple[float, float]] = []
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i % n], pts[(i + 1) % n], pts[(i + 2) % n]
        m1x, m1y = scale * (p2[0] - p0[0]), scale * (p2[1] - p0[1])
        m2x, m2y = scale * (p3[0] - p1[0]), scale * (p3[1] - p1[1])
        for step in range(samples_per_segment):
            t = step / samples_per_segment
            t2, t3 = t * t, t * t * t
            h00, h10 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t
            h01, h11 = -2 * t3 + 3 * t2, t3 - t2
            x = h00 * p1[0] + h10 * m1x + h01 * p2[0] + h11 * m2x
            y = h00 * p1[1] + h10 * m1y + h01 * p2[1] + h11 * m2y
            result.append((x, y))
    return result


def ellipse_from_corners(x0: float, y0: float, x1: float, y1: float) -> Tuple[float, float, float, float]:
    """Given two opposite corners of a bounding box, return (cx, cy, rx, ry)."""
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx, ry = abs(x1 - x0) / 2.0, abs(y1 - y0) / 2.0
    return cx, cy, rx, ry


def ellipse_point_at_angle(shape: dict, angle_deg: float) -> Tuple[float, float]:
    """A point on `shape`'s (possibly rotated) boundary, for rotation-handle
    math and for sampling a ring of boundary points for GeoJSON export."""
    a = math.radians(angle_deg)
    x, y = shape["rx"] * math.cos(a), shape["ry"] * math.sin(a)
    rot = math.radians(shape.get("rotation", 0.0))
    rx = x * math.cos(rot) - y * math.sin(rot)
    ry = x * math.sin(rot) + y * math.cos(rot)
    return shape["cx"] + rx, shape["cy"] + ry


def point_near_ellipse_edge(shape: dict, x: float, y: float, tolerance: float) -> bool:
    """Hit-test a point (image-pixel space) against this (possibly rotated)
    ellipse's outline, for right-click-drag rotation."""
    rot = math.radians(shape.get("rotation", 0.0))
    dx, dy = x - shape["cx"], y - shape["cy"]
    # Un-rotate the point into the ellipse's own axis-aligned frame.
    ux = dx * math.cos(-rot) - dy * math.sin(-rot)
    uy = dx * math.sin(-rot) + dy * math.cos(-rot)
    rx, ry = max(1e-6, shape["rx"]), max(1e-6, shape["ry"])
    # Normalized radius (1.0 = exactly on the boundary).
    normalized = math.hypot(ux / rx, uy / ry)
    # Convert the pixel tolerance to a rough normalized-radius tolerance.
    avg_r = (rx + ry) / 2.0
    tol_norm = tolerance / max(1.0, avg_r)
    return abs(normalized - 1.0) <= tol_norm


def _point_in_polygon(points: List[Tuple[float, float]], x: float, y: float) -> bool:
    """Standard ray-casting point-in-polygon test."""
    inside = False
    n = len(points)
    x0, y0 = points[-1]
    for i in range(n):
        x1, y1 = points[i]
        if ((y1 > y) != (y0 > y)) and (x < (x0 - x1) * (y - y1) / (y0 - y1 + 1e-12) + x1):
            inside = not inside
        x0, y0 = x1, y1
    return inside


def _point_to_segment_distance(px, py, x0, y0, x1, y1) -> float:
    dx, dy = x1 - x0, y1 - y0
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-12:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / seg_len_sq))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def point_in_filled_shape(shape: dict, x: float, y: float, tolerance: float = 0.0) -> bool:
    """True if (x, y) falls inside `shape`'s filled interior (or within
    `tolerance` of its path, for line-like shapes with no interior) --
    used to detect a brush stroke whose ends are anchored against an
    already-drawn neighbor rather than its own start, so a shared border
    between two touching annotations doesn't need an artificial closing
    line drawn between the new stroke's two loose ends."""
    kind = shape.get("type")
    if kind == "ellipse":
        rot = math.radians(shape.get("rotation", 0.0))
        dx, dy = x - shape["cx"], y - shape["cy"]
        ux = dx * math.cos(-rot) - dy * math.sin(-rot)
        uy = dx * math.sin(-rot) + dy * math.cos(-rot)
        rx, ry = max(1e-6, shape["rx"]), max(1e-6, shape["ry"])
        # Absolute-pixel distance to the boundary along this point's own ray
        # from center (polar ellipse-radius formula) -- NOT normalized by rx/ry,
        # so `tolerance` means the same number of actual pixels regardless of
        # how large or small this particular ellipse is (a normalized check
        # would make the same pixel tolerance blow up to several radii for a
        # small shape and shrink to nearly nothing for a large one).
        dist = math.hypot(ux, uy)
        theta = math.atan2(uy, ux)
        denom = math.hypot(ry * math.cos(theta), rx * math.sin(theta))
        r_boundary = (rx * ry) / max(1e-6, denom)
        return dist <= r_boundary + tolerance
    if kind == "rectangle":
        return (shape["x0"] - tolerance) <= x <= (shape["x1"] + tolerance) and \
               (shape["y0"] - tolerance) <= y <= (shape["y1"] + tolerance)
    if kind in ("polygon", "brush") and (kind == "polygon" or shape.get("closed")):
        pts = [tuple(p) for p in shape["points"]]
        if len(pts) >= 3 and _point_in_polygon(pts, x, y):
            return True
        if tolerance > 0 and len(pts) >= 2:
            ring = pts + [pts[0]]
            return any(_point_to_segment_distance(x, y, *a, *b) <= tolerance
                       for a, b in zip(ring, ring[1:]))
        return False
    # polyline, or an open (not-yet-closed) brush stroke: distance to its path
    pts = [tuple(p) for p in shape.get("points", [])]
    if len(pts) < 2:
        return bool(pts) and math.hypot(x - pts[0][0], y - pts[0][1]) <= tolerance
    half_width = shape.get("width_px", 0) / 2.0
    reach = max(half_width, tolerance)
    return any(_point_to_segment_distance(x, y, *a, *b) <= reach for a, b in zip(pts, pts[1:]))


# Shape types with a real, traceable boundary ring -- used when a brush stroke
# needs to borrow a neighbor's actual edge instead of being closed with a
# straight artificial chord (see bridge_arc / app.py's neighbor-closing logic).
RING_CAPABLE_TYPES = ("ellipse", "rectangle", "polygon", "brush")


def shape_boundary_ring(shape: dict, n_ellipse_samples: int = 72) -> List[Tuple[float, float]]:
    """A closed ring of boundary points for a shape with a real interior --
    ellipse (sampled, accounts for rotation), rectangle (its 4 corners),
    polygon/closed-brush (its own points as-is). Returns [] for shape types
    with no real interior to trace (polyline, an open brush stroke)."""
    kind = shape.get("type")
    if kind == "ellipse":
        return [ellipse_point_at_angle(shape, 360.0 * i / n_ellipse_samples)
                for i in range(n_ellipse_samples)]
    if kind == "rectangle":
        x0, y0, x1, y1 = shape["x0"], shape["y0"], shape["x1"], shape["y1"]
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if kind == "polygon":
        return [tuple(p) for p in shape.get("points", [])]
    if kind == "brush" and shape.get("closed"):
        return [tuple(p) for p in shape.get("points", [])]
    return []


def _nearest_ring_index(ring: List[Tuple[float, float]], x: float, y: float) -> int:
    best_i, best_d = 0, float("inf")
    for i, (px, py) in enumerate(ring):
        d = (px - x) ** 2 + (py - y) ** 2
        if d < best_d:
            best_d, best_i = d, i
    return best_i


def bridge_arc(ring: List[Tuple[float, float]], i_from: int, i_to: int) -> List[Tuple[float, float]]:
    """Points walking `ring` from index `i_from` to `i_to`, choosing whichever
    direction (forward or backward around the ring) visits fewer points -- a
    simple, good-enough proxy for "the shorter way around" without needing
    true arc-length math."""
    n = len(ring)
    if n == 0:
        return []
    fwd = [(i_from + k) % n for k in range(0, (i_to - i_from) % n + 1)]
    bwd = [(i_from - k) % n for k in range(0, (i_from - i_to) % n + 1)]
    chosen = fwd if len(fwd) <= len(bwd) else bwd
    return [ring[i] for i in chosen]


def bridge_brush_to_neighbor(shape: dict, neighbor: dict, tolerance: float) -> bool:
    """If `shape` (an open brush stroke) has both ends near `neighbor`'s
    boundary, splice `neighbor`'s actual boundary points between `shape`'s
    end and start (the shorter way around) and mark `shape` genuinely
    closed -- so the "missing" edge traces the real neighbor border instead
    of a straight artificial chord. Returns True if the bridge was made."""
    ring = shape_boundary_ring(neighbor)
    if not ring:
        return False
    pts = shape.get("points") or []
    if len(pts) < 2:
        return False
    start_x, start_y = pts[0]
    end_x, end_y = pts[-1]
    if not (point_in_filled_shape(neighbor, start_x, start_y, tolerance) and
            point_in_filled_shape(neighbor, end_x, end_y, tolerance)):
        return False
    i_end = _nearest_ring_index(ring, end_x, end_y)
    i_start = _nearest_ring_index(ring, start_x, start_y)
    arc = bridge_arc(ring, i_end, i_start)
    shape["points"] = pts + [list(p) for p in arc]
    shape["closed"] = True
    shape["closed_via_neighbor"] = False  # a real splice now, not a flagged open-path degrade
    return True


def close_open_brush_strokes(frames_shapes: Dict[int, List[dict]]) -> bool:
    """Auto-close every still-open brush stroke across every frame in
    `frames_shapes`, in place: bridge to a ring-capable neighbor first, then
    fall back to flagging it closed if it merely touches a neighbor on both
    ends, then as a last resort snap a straight closing line between the
    stroke's own two loose ends -- every open stroke ends up `closed=True`
    one way or another. This is the exact algorithm used when a sample is
    "Finished" in the Annotate tab, extracted here so it can also be applied
    to any `frames_shapes` dict loaded from disk (not just a live
    OrthoDrawView's), which matters because `rasterize_category_mask` only
    counts a brush shape toward the mask if it's closed -- a sample only
    ever saved via "Save for Later" (never "Finished") otherwise has every
    brush stroke permanently excluded from its mask output.

    Returns True if anything was actually changed."""
    changed = False
    for shapes_list in frames_shapes.values():
        for shp in shapes_list:
            if shp.get("type") != "brush" or shp.get("closed", False):
                continue
            others = [s for s in shapes_list if s is not shp]
            tolerance = max(CLOSE_GAP_PX, shp.get("width_px", 1)) * 2

            bridged = False
            for other in others:
                if other.get("type") not in RING_CAPABLE_TYPES:
                    continue
                if bridge_brush_to_neighbor(shp, other, tolerance):
                    bridged = True
                    changed = True
                    break
            if bridged:
                continue

            pts = shp.get("points") or []
            start_touch = bool(pts) and any(
                point_in_filled_shape(s, pts[0][0], pts[0][1], tolerance) for s in others)
            end_touch = bool(pts) and any(
                point_in_filled_shape(s, pts[-1][0], pts[-1][1], tolerance) for s in others)
            if start_touch and end_touch:
                shp["closed"] = True
                shp["closed_via_neighbor"] = True
                changed = True
                continue
            # Fall back to the original behavior: snap a straight closing
            # line between the stroke's own two loose ends.
            if pts and pts[0] != pts[-1]:
                pts.append(list(pts[0]))
            shp["closed"] = True
            changed = True
    return changed


def _dashed_points(points: List[Tuple[float, float]], on_px: float, off_px: float):
    """Yield (seg_start, seg_end) pairs covering only the 'on' portions of the
    polyline, walking it at constant arc-length."""
    if len(points) < 2:
        return
    on = True
    remaining = on_px
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        seg_len = math.hypot(x1 - x0, y1 - y0)
        pos = 0.0
        while pos < seg_len:
            step = min(remaining, seg_len - pos)
            t0 = pos / seg_len if seg_len else 0.0
            t1 = (pos + step) / seg_len if seg_len else 0.0
            if on:
                yield (
                    (x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0),
                    (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1),
                )
            pos += step
            remaining -= step
            if remaining <= 1e-9:
                on = not on
                remaining = on_px if on else off_px


def draw_shape(img: Image.Image, shape: dict, scale: float = 1.0,
               offset: Tuple[float, float] = (0.0, 0.0), fill: bool = False,
               mono: bool = False, mono_value: int = 255,
               force_smooth: bool = False, smooth_amount_override: float = 1.0) -> None:
    """Render one shape (committed or in-progress) onto `img` (a PIL Image),
    mapping source image pixel coordinates to display/output coordinates via
    `scale`/`offset`. Pass scale=1, offset=(0, 0) to burn a shape in at
    native resolution.

    `fill`: draw polygon/ellipse/closed-brush filled instead of outlined
    (rectangles, polylines, and open brush strokes are never filled).
    `mono`: draw in a single-band value (`mono_value`, default 255) for an
    "L"-mode image instead of this shape's own RGB color -- used by
    `rasterize_category_mask` for both the integer label stamp (an object ID)
    and, via the default 255, plain single-color masks.
    `force_smooth`: render a polygon/polyline's curve smoothed even if its
    own `smooth` field is off -- a non-destructive display/output override
    ("Smooth All"), never written back onto the shape itself. When set,
    `smooth_amount_override` (0-1) is used in place of the shape's own
    `smooth_amount`.
    """
    off_x, off_y = offset
    color = mono_value if mono else tuple(int(c) for c in shape.get("color", (255, 255, 0)))
    kind = shape["type"]
    draw = ImageDraw.Draw(img)

    if kind == "brush":
        pts = [(p[0] * scale + off_x, p[1] * scale + off_y) for p in shape["points"]]
        width = max(1, int(round(shape.get("width_px", 1) * scale)))
        closed = bool(shape.get("closed", False))
        if len(pts) == 1:
            x, y = pts[0]
            r = width / 2.0
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)
        elif len(pts) > 1:
            if closed and fill:
                draw.polygon(pts, fill=color)
            elif closed:
                # A stroke closed by touching a neighbor (rather than its own
                # start) is drawn as an open path -- the "missing" edge is
                # exactly where the neighboring shape's own boundary already
                # renders, so a straight connecting chord here would be a
                # visible, incorrect shortcut rather than the real shared
                # border between the two annotations.
                outline_pts = pts if shape.get("closed_via_neighbor") else pts + [pts[0]]
                draw.line(outline_pts, fill=color, width=width, joint="curve")
                r = width / 2.0
                for x, y in pts:
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=color)
            else:
                dash_on = max(3.0, DASH_ON_PX * scale)
                dash_off = max(2.0, DASH_OFF_PX * scale)
                for seg_start, seg_end in _dashed_points(pts, dash_on, dash_off):
                    draw.line([seg_start, seg_end], fill=color, width=width)

    elif kind == "ellipse":
        cx, cy = shape["cx"] * scale + off_x, shape["cy"] * scale + off_y
        rx, ry = shape["rx"] * scale, shape["ry"] * scale
        rotation = shape.get("rotation", 0.0)
        if abs(rotation) < 1e-6:
            if fill:
                draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=color)
            else:
                draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=color, width=2)
        else:
            pad = 4
            layer_w, layer_h = int(rx * 2 + pad * 2) + 1, int(ry * 2 + pad * 2) + 1
            bbox = [pad, pad, pad + rx * 2, pad + ry * 2]
            if mono:
                layer = Image.new("L", (layer_w, layer_h), 0)
                ImageDraw.Draw(layer).ellipse(bbox, fill=color)
                resample = Image.NEAREST
            else:
                layer = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
                layer_draw = ImageDraw.Draw(layer)
                if fill:
                    layer_draw.ellipse(bbox, fill=(*color, 255))
                else:
                    layer_draw.ellipse(bbox, outline=(*color, 255), width=2)
                resample = Image.BICUBIC
            rotated = layer.rotate(-rotation, resample=resample, expand=True)
            paste_x = int(round(cx - rotated.width / 2.0))
            paste_y = int(round(cy - rotated.height / 2.0))
            img.paste(rotated, (paste_x, paste_y), rotated)

    elif kind == "polygon":
        raw_points = shape["points"]
        smooth_poly = bool(shape.get("smooth")) or force_smooth
        amount = smooth_amount_override if force_smooth else shape.get("smooth_amount", 1.0)
        tension = max(0.0, min(1.0, 1.0 - amount))
        stroke_points = (catmull_rom_points_closed(raw_points, tension=tension)
                          if smooth_poly and len(raw_points) >= 3 else raw_points)
        pts = [(p[0] * scale + off_x, p[1] * scale + off_y) for p in stroke_points]
        node_pts = [(p[0] * scale + off_x, p[1] * scale + off_y) for p in raw_points]
        if fill and len(pts) >= 3:
            draw.polygon(pts, fill=color)
        else:
            if len(pts) >= 2:
                draw.line(pts + [pts[0]], fill=color, width=2, joint="curve")
            for x, y in node_pts:
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=color)

    elif kind == "rectangle":
        x0, y0 = shape["x0"] * scale + off_x, shape["y0"] * scale + off_y
        x1, y1 = shape["x1"] * scale + off_x, shape["y1"] * scale + off_y
        if fill:
            draw.rectangle([x0, y0, x1, y1], fill=color)
        else:
            draw.rectangle([x0, y0, x1, y1], outline=color, width=2)

    elif kind == "polyline":
        raw_points = shape["points"]
        smooth_line = bool(shape.get("smooth")) or force_smooth
        amount = smooth_amount_override if force_smooth else shape.get("smooth_amount", 1.0)
        tension = max(0.0, min(1.0, 1.0 - amount))
        stroke_points = catmull_rom_points(raw_points, tension=tension) if smooth_line else raw_points
        pts = [(p[0] * scale + off_x, p[1] * scale + off_y) for p in stroke_points]
        node_pts = [(p[0] * scale + off_x, p[1] * scale + off_y) for p in raw_points]
        width = max(1, int(round(shape.get("width_px", 1) * scale)))
        if len(pts) == 1:
            x, y = pts[0]
            r = width / 2.0
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)
        elif len(pts) > 1:
            draw.line(pts, fill=color, width=width, joint="curve")
        r = width / 2.0
        for x, y in node_pts:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

    else:
        raise ValueError(f"Unknown shape type: {kind!r}")


# A short set of control points sampled from the real matplotlib "viridis"
# colormap (dark purple -> blue -> teal -> green -> yellow), linearly
# interpolated in RGB space. Not a bit-exact reproduction of matplotlib's
# internal LUT, but visually faithful -- avoids adding matplotlib as a new
# dependency just for one colormap when scikit-image/scipy already cover
# everything else this tool needs.
_VIRIDIS_STOPS = [
    (0.000, (68, 1, 84)),
    (0.125, (72, 40, 120)),
    (0.250, (62, 74, 137)),
    (0.375, (49, 104, 142)),
    (0.500, (38, 130, 142)),
    (0.625, (31, 158, 137)),
    (0.750, (53, 183, 121)),
    (0.875, (109, 205, 89)),
    (1.000, (253, 231, 37)),
]


def viridis_rgb(t: float) -> Tuple[int, int, int]:
    """Sample the approximated viridis colormap at t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    for (t0, c0), (t1, c1) in zip(_VIRIDIS_STOPS, _VIRIDIS_STOPS[1:]):
        if t0 <= t <= t1:
            frac = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return tuple(int(round(c0[k] + (c1[k] - c0[k]) * frac)) for k in range(3))
    return _VIRIDIS_STOPS[-1][1]


def rasterize_category_mask(shapes: List[dict], h: int, w: int,
                             mask_types: dict, force_smooth: bool = False,
                             smooth_amount_override: float = 1.0) -> Tuple[np.ndarray, np.ndarray, int]:
    """Build two aligned rasters from one frame's shapes already filtered to
    one category, using that category's `mask_types` dict
    (CategoryConfig.mask_types_of) to decide which shape types contribute:
    - brush: filled, only if also closed (an open stroke has no interior
      regardless of the toggle).
    - ellipse / polygon: filled.
    - rectangle: filled solid (the whole bounding box becomes mask, a
      trivial bbox-to-mask conversion) when enabled.
    - polyline: its stroke (at width_px) is drawn into the mask when
      enabled -- there's no interior to fill, so this traces the line itself.

    Returns `(label_arr, color_arr, n)`:
    - `label_arr`: (H, W) uint16 true integer object-ID mask -- background 0,
      each shape stamped with its own sequential ID starting at 1. This is
      the trainable artifact; the pixel value *is* the object ID, nothing to
      decode. IDs are assigned by stamping a 0/255 boolean stencil per shape
      directly into a numpy array (not as a PIL fill *value*), so there is no
      255-instance ceiling regardless of how many annotations exist in a
      frame -- uint16 alone already covers up to 65535 per frame.
    - `color_arr`: (H, W, 3) uint8 viridis-colored rendering of the same
      instances (background `viridis_rgb(0.0)`, shape i at
      `viridis_rgb(i / (n + 1))`, never colliding with the background) --
      purely a human-viewable QA preview, not meant for training.
    - `n`: instance count, so the caller can skip writing empty mask files
      without re-scanning pixels.
    """
    eligible = []
    for shape in shapes:
        kind = shape.get("type")
        if not mask_types.get(kind, False):
            continue
        if kind == "brush" and not shape.get("closed"):
            continue
        eligible.append(shape)

    n = len(eligible)

    label_arr = np.zeros((h, w), dtype=np.uint16)
    for i, shape in enumerate(eligible, start=1):
        stencil_img = Image.new("L", (w, h), 0)
        draw_shape(stencil_img, shape, scale=1.0, offset=(0.0, 0.0), fill=True, mono=True, mono_value=255,
                   force_smooth=force_smooth, smooth_amount_override=smooth_amount_override)
        stencil = np.array(stencil_img, dtype=np.uint8) > 0
        label_arr[stencil] = i

    color_img = Image.new("RGB", (w, h), viridis_rgb(0.0))
    for i, shape in enumerate(eligible, start=1):
        instance_shape = dict(shape)
        instance_shape["color"] = list(viridis_rgb(i / (n + 1)))
        draw_shape(color_img, instance_shape, scale=1.0, offset=(0.0, 0.0), fill=True, mono=False,
                   force_smooth=force_smooth, smooth_amount_override=smooth_amount_override)
    color_arr = np.array(color_img, dtype=np.uint8)

    return label_arr, color_arr, n


def shape_bbox(shape: dict) -> Tuple[float, float, float, float]:
    """Approximate (x0, y0, x1, y1) bounding box for a shape, in source image
    pixel space -- used for the "reassign category" right-click hit-test,
    where pixel-perfect geometry isn't necessary."""
    kind = shape.get("type")
    if kind == "rectangle":
        return shape["x0"], shape["y0"], shape["x1"], shape["y1"]
    if kind == "ellipse":
        r = max(shape["rx"], shape["ry"])  # generous bound, ignores rotation for simplicity
        return shape["cx"] - r, shape["cy"] - r, shape["cx"] + r, shape["cy"] + r
    pts = shape.get("points") or []
    if not pts:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = shape.get("width_px", 0) / 2.0
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def point_in_shape_bbox(shape: dict, x: float, y: float, tolerance: float = 4.0) -> bool:
    x0, y0, x1, y1 = shape_bbox(shape)
    return (x0 - tolerance) <= x <= (x1 + tolerance) and (y0 - tolerance) <= y <= (y1 + tolerance)
