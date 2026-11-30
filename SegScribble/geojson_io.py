"""GeoJSON read/write for SegScribble's vector shapes.

One GeoJSON FeatureCollection per plane tif, covering every category and
every frame of that stack, is the canonical, complete vector record.
Per-category mask/visual tif outputs (see data.py) are *derived* from this
file, not the other way around -- this is the single source of truth re-read
on reopening a sample.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from . import shapes as qshapes

_RING_STEPS = 48  # points sampled around an ellipse's boundary for its Polygon ring


def shape_to_feature(shape: dict, frame_index: int) -> dict:
    kind = shape["type"]
    props = {
        "frame_index": frame_index,
        "shape_type": kind,
        "category": shape.get("category"),
        "category_slug": shape.get("category_slug"),
        "color": shape.get("color"),
    }

    if kind == "brush":
        props["closed"] = bool(shape.get("closed", False))
        props["closed_via_neighbor"] = bool(shape.get("closed_via_neighbor", False))
        props["width_px"] = shape.get("width_px")
        pts = [tuple(p) for p in shape["points"]]
        if shape.get("closed") and len(pts) >= 3:
            geometry = {"type": "Polygon", "coordinates": [pts + [pts[0]]]}
        else:
            geometry = {"type": "LineString", "coordinates": pts}

    elif kind == "polyline":
        props["width_px"] = shape.get("width_px")
        props["smooth"] = bool(shape.get("smooth", False))
        props["smooth_amount"] = float(shape.get("smooth_amount", 1.0))
        geometry = {"type": "LineString", "coordinates": [tuple(p) for p in shape["points"]]}

    elif kind == "polygon":
        props["smooth"] = bool(shape.get("smooth", False))
        props["smooth_amount"] = float(shape.get("smooth_amount", 1.0))
        pts = [tuple(p) for p in shape["points"]]
        geometry = {"type": "Polygon", "coordinates": [pts + [pts[0]]]}

    elif kind == "rectangle":
        x0, y0, x1, y1 = shape["x0"], shape["y0"], shape["x1"], shape["y1"]
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        geometry = {"type": "Polygon", "coordinates": [ring]}

    elif kind == "ellipse":
        props["rotation"] = shape.get("rotation", 0.0)
        props["cx"], props["cy"] = shape["cx"], shape["cy"]
        props["rx"], props["ry"] = shape["rx"], shape["ry"]
        ring = [qshapes.ellipse_point_at_angle(shape, 360.0 * i / _RING_STEPS)
                for i in range(_RING_STEPS)]
        ring.append(ring[0])
        geometry = {"type": "Polygon", "coordinates": [ring]}

    else:
        raise ValueError(f"Unknown shape type: {kind!r}")

    return {"type": "Feature", "geometry": geometry, "properties": props}


def feature_to_shape(feature: dict) -> dict:
    props = feature.get("properties", {})
    geometry = feature.get("geometry", {})
    kind = props.get("shape_type")
    color = tuple(props.get("color") or (255, 255, 0))
    category = props.get("category")
    category_slug = props.get("category_slug")

    if kind == "brush":
        coords = geometry["coordinates"]
        pts = coords[0][:-1] if geometry.get("type") == "Polygon" else coords
        shape = qshapes.make_brush(pts, props.get("width_px", 1), color, category,
                                    closed=props.get("closed", False),
                                    closed_via_neighbor=props.get("closed_via_neighbor", False))
    elif kind == "polyline":
        shape = qshapes.make_polyline(geometry["coordinates"], color, category,
                                       width_px=props.get("width_px", 2),
                                       smooth=props.get("smooth", False),
                                       smooth_amount=props.get("smooth_amount", 1.0))
    elif kind == "polygon":
        pts = geometry["coordinates"][0][:-1]
        shape = qshapes.make_polygon(pts, color, category, smooth=props.get("smooth", False),
                                      smooth_amount=props.get("smooth_amount", 1.0))
    elif kind == "rectangle":
        ring = geometry["coordinates"][0]
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        shape = qshapes.make_rectangle(min(xs), min(ys), max(xs), max(ys), color, category)
    elif kind == "ellipse":
        shape = qshapes.make_ellipse(props["cx"], props["cy"], props["rx"], props["ry"], color,
                                      category, rotation=props.get("rotation", 0.0))
    else:
        raise ValueError(f"Unknown shape_type in feature properties: {kind!r}")

    shape["category_slug"] = category_slug
    return shape


def write_geojson(path: Path, frames_shapes: Dict[int, List[dict]]) -> None:
    features = []
    for frame_index, shapes_list in sorted(frames_shapes.items()):
        for shape in shapes_list:
            features.append(shape_to_feature(shape, frame_index))
    payload = {"type": "FeatureCollection", "features": features}
    Path(path).write_text(json.dumps(payload, indent=2))


def read_geojson(path: Path) -> Dict[int, List[dict]]:
    data = json.loads(Path(path).read_text())
    frames_shapes: Dict[int, List[dict]] = {}
    for feature in data.get("features", []):
        frame_index = int(feature.get("properties", {}).get("frame_index", 0))
        frames_shapes.setdefault(frame_index, []).append(feature_to_shape(feature))
    return frames_shapes
