"""Data layer for SegScribble.

Handles discovering xy/xz/yz sample triplets under Example_images, loading
the per-plane TIFF stacks (memmapped, same pattern as seg_check), parsing the
companion *_pos.csv files, category management (named, colored, slugged
annotation classes), and reading/writing the per-tif GeoJSON plus the
per-category "annotated" outputs (visual tif + mask tif).
"""
from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tifffile
from PIL import Image

from . import geojson_io
from . import shapes as qshapes

PLANES = ("xy", "xz", "yz")

_NAME_RE = re.compile(r"^(?P<base>.+)_(?P<plane>xy|xz|yz)_sample\.tif$", re.IGNORECASE)

ANNOTATED_DIRNAME = "annotated"

APP_DIR = Path(__file__).resolve().parent
REVIEW_STATE_PATH = APP_DIR / "review_state.json"
CATEGORY_CONFIG_PATH = APP_DIR / "categories.json"
CATEGORY_MANIFEST_NAME = "categories_manifest.json"

DEFAULT_CATEGORIES = [
    {"name": "Annotation 1", "color": [220, 0, 0]},
]

# Per (category, shape-type) mask eligibility, configured once per category
# rather than per drawn shape. Brush/ellipse/polygon are naturally fillable
# regions, so they default on; rectangle defaults off ("for later use in
# bbox"); polyline has no fillable interior either, so it defaults off
# alongside rectangle -- both are still toggleable per category.
DEFAULT_MASK_TYPES = {
    "brush": True, "ellipse": True, "polygon": True, "rectangle": False, "polyline": False,
}


@dataclass
class SampleRef:
    dataset: str
    region: str
    day: str
    sample_id: str
    tif_paths: Dict[str, Optional[Path]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.region} / {self.day} / {self.sample_id}"

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.region}/{self.day}/{self.sample_id}"


def _plane_sibling_path(tif_path: Path, from_plane: str, to_plane: str) -> Path:
    """Swap one path segment named `from_plane` for `to_plane`, and the
    matching suffix in the filename, to find a sibling plane's tif."""
    parts = list(tif_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == from_plane:
            parts[i] = to_plane
            break
    new_name = tif_path.name.replace(f"_{from_plane}_sample.tif", f"_{to_plane}_sample.tif")
    parts[-1] = new_name
    return Path(*parts)


def discover_samples(root: Path) -> List[SampleRef]:
    """Walk `root` for *_xy_sample.tif / *_xz_sample.tif / *_yz_sample.tif
    files and group them into one SampleRef per (region, day, sample_id),
    locating sibling planes by swapping the plane path segment + filename
    suffix. A sample is included if at least one plane file exists.
    """
    root = Path(root)
    if not root.is_dir():
        return []

    seen: Dict[str, SampleRef] = {}
    for tif_path in sorted(root.rglob("*_sample.tif")):
        m = _NAME_RE.match(tif_path.name)
        if not m:
            continue
        plane = m.group("plane").lower()
        base = m.group("base")

        # dataset = path segment just above the plane folder; region/day = the
        # two segments between the plane folder and the file, matching the
        # observed Example_images/<dataset>/<plane>/<region>/<day>/<file> layout.
        parts = tif_path.parts
        try:
            plane_idx = next(i for i, p in enumerate(parts) if p.lower() == plane)
        except StopIteration:
            continue
        dataset = parts[plane_idx - 1] if plane_idx >= 1 else ""
        rel_after_plane = parts[plane_idx + 1:-1]
        region = rel_after_plane[0] if len(rel_after_plane) >= 1 else ""
        day = rel_after_plane[1] if len(rel_after_plane) >= 2 else ""

        key = f"{dataset}/{region}/{day}/{base}"
        ref = seen.get(key)
        if ref is None:
            ref = SampleRef(dataset=dataset, region=region, day=day, sample_id=base,
                             tif_paths={p: None for p in PLANES})
            seen[key] = ref
        ref.tif_paths[plane] = tif_path

        for other_plane in PLANES:
            if other_plane == plane or ref.tif_paths.get(other_plane):
                continue
            candidate = _plane_sibling_path(tif_path, plane, other_plane)
            if candidate.exists():
                ref.tif_paths[other_plane] = candidate

    return sorted(seen.values(), key=lambda r: r.key)


def load_stack(path: Path) -> np.ndarray:
    """Memmap-with-fallback TIFF load, always returned as (N, H, W[, C])."""
    try:
        arr = tifffile.memmap(str(path))
    except Exception:
        arr = tifffile.imread(str(path))
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    return arr


def load_positions(tif_path: Path) -> Optional[List[int]]:
    csv_path = tif_path.with_name(tif_path.name.replace("_sample.tif", "_sample_pos.csv"))
    if not csv_path.exists():
        return None
    try:
        positions = []
        with open(csv_path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for row in reader:
                if len(row) < 2:
                    continue
                positions.append(int(float(row[1])))
        return positions
    except Exception:
        return None


def channel_labels_json_path_for(tif_path: Path) -> Path:
    return tif_path.with_name(tif_path.name.replace("_sample.tif", "_sample_channels.json"))


def load_channel_labels(tif_path: Path) -> Optional[List[Optional[str]]]:
    path = channel_labels_json_path_for(tif_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def save_channel_labels(tif_path: Path, labels: List[Optional[str]]) -> None:
    channel_labels_json_path_for(tif_path).write_text(json.dumps(labels))


def rename_channel_everywhere(c: int, new_label: str, samples) -> Tuple[int, int]:
    """Set channel index `c`'s label to `new_label` in every sample/plane tif
    in `samples` that actually has at least c+1 channels (others are left
    untouched). Returns (files_updated, files_skipped_too_few_channels)."""
    updated = 0
    skipped = 0
    for tif_path in _all_plane_tifs(samples):
        try:
            arr = load_stack(tif_path)
            n_channels = arr.shape[-1] if arr.ndim == 4 else 1
        except Exception:
            skipped += 1
            continue
        if c >= n_channels:
            skipped += 1
            continue
        labels = load_channel_labels(tif_path) or [None] * n_channels
        if len(labels) < n_channels:
            labels = labels + [None] * (n_channels - len(labels))
        labels[c] = new_label
        save_channel_labels(tif_path, labels)
        updated += 1
    return updated, skipped


# ---------------------------------------------------------------------------
# Categories: ordered, named, colored, slugged annotation classes
# ---------------------------------------------------------------------------

def _slugify(name: str, existing: Optional[set] = None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "category"
    if not existing:
        return slug
    candidate = slug
    i = 2
    while candidate in existing:
        candidate = f"{slug}_{i}"
        i += 1
    return candidate


class CategoryConfig:
    """Ordered list of {"name", "color", "slug"} dicts, persisted to a flat
    JSON file -- same storage shape/read-write-through pattern as seg_check's
    CategoryConfig (seg_check/data.py:269-321), extended with a filesystem-safe
    `slug` used to name each category's output subfolder.
    """

    def __init__(self, path: Path = CATEGORY_CONFIG_PATH):
        self.path = path
        self.categories: List[dict] = self._load()

    def _load(self) -> List[dict]:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                slugs = set()
                for c in data:
                    c.setdefault("slug", _slugify(c["name"], slugs))
                    slugs.add(c["slug"])
                    c.setdefault("mask_types", dict(DEFAULT_MASK_TYPES))
                return data
            except Exception:
                pass
        slugs = set()
        cats = []
        for c in DEFAULT_CATEGORIES:
            slug = _slugify(c["name"], slugs)
            slugs.add(slug)
            cats.append({"name": c["name"], "color": list(c["color"]), "slug": slug,
                         "mask_types": dict(DEFAULT_MASK_TYPES)})
        return cats

    def save(self) -> None:
        self.path.write_text(json.dumps(self.categories, indent=2))

    def names(self) -> List[str]:
        return [c["name"] for c in self.categories]

    def slugs(self) -> List[str]:
        return [c["slug"] for c in self.categories]

    def color_of(self, name: str) -> Tuple[int, int, int]:
        for c in self.categories:
            if c["name"] == name:
                return tuple(c["color"])
        return (255, 255, 255)

    def slug_of(self, name: str) -> Optional[str]:
        for c in self.categories:
            if c["name"] == name:
                return c["slug"]
        return None

    def set_color(self, name: str, color: Tuple[int, int, int]) -> None:
        for c in self.categories:
            if c["name"] == name:
                c["color"] = list(color)
                self.save()
                return

    def add_category(self, name: str, color: Tuple[int, int, int]) -> str:
        if name in self.names():
            raise ValueError(f"Category '{name}' already exists")
        slug = _slugify(name, set(self.slugs()))
        self.categories.append({"name": name, "color": list(color), "slug": slug,
                                 "mask_types": dict(DEFAULT_MASK_TYPES)})
        self.save()
        return slug

    def mask_types_of(self, name: str) -> dict:
        for c in self.categories:
            if c["name"] == name:
                return c.setdefault("mask_types", dict(DEFAULT_MASK_TYPES))
        return dict(DEFAULT_MASK_TYPES)

    def set_mask_type(self, name: str, shape_type: str, enabled: bool) -> None:
        for c in self.categories:
            if c["name"] == name:
                c.setdefault("mask_types", dict(DEFAULT_MASK_TYPES))[shape_type] = bool(enabled)
                self.save()
                return

    def remove_category(self, name: str) -> None:
        self.categories = [c for c in self.categories if c["name"] != name]
        self.save()

    def rename_category(self, old_name: str, new_name: str) -> Tuple[str, str]:
        """Returns (old_slug, new_slug)."""
        if new_name in self.names():
            raise ValueError(f"Category '{new_name}' already exists")
        for c in self.categories:
            if c["name"] == old_name:
                old_slug = c["slug"]
                new_slug = _slugify(new_name, set(self.slugs()) - {old_slug})
                c["name"] = new_name
                c["slug"] = new_slug
                self.save()
                return old_slug, new_slug
        raise ValueError(f"Category '{old_name}' not found")


def write_category_manifest(images_root: Path, categories: CategoryConfig) -> None:
    manifest = [{"name": c["name"], "slug": c["slug"], "color": c["color"],
                 "mask_types": c.get("mask_types", dict(DEFAULT_MASK_TYPES))}
                for c in categories.categories]
    Path(images_root, CATEGORY_MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# Annotation output: GeoJSON (canonical) + per-category "annotated" folder
# ---------------------------------------------------------------------------

def annotated_dir_for(tif_path: Path) -> Path:
    return tif_path.parent / ANNOTATED_DIRNAME


def _fit_stem_for_path(parent_dir: Path, stem: str, suffix: str, margin: int = 40) -> str:
    """Shorten `stem` (keeping its tail, which carries the most specific
    part of a sample's name -- e.g. "_crop1_xy_sample" -- over whatever
    came from the original raw filename) so that
    parent_dir / f"{result}{suffix}" stays safely under Windows' 260-char
    MAX_PATH. Each category-folder file lives in its own sample-specific
    subfolder already, so a shortened stem can never collide with a
    different sample's files -- there's nothing else in that folder. A
    normal, short stem is returned unchanged."""
    budget = 260 - margin - len(str(parent_dir)) - 1 - len(suffix)
    if budget <= 0:
        return ""
    return stem if len(stem) <= budget else stem[-budget:]


def geojson_path_for(tif_path: Path) -> Path:
    parent = annotated_dir_for(tif_path)
    stem = _fit_stem_for_path(parent, tif_path.stem, ".geojson")
    return parent / f"{stem}.geojson"


def category_dir_for(tif_path: Path, slug: str) -> Path:
    return annotated_dir_for(tif_path) / slug


def category_annot_tif_path_for(tif_path: Path, slug: str) -> Path:
    parent = category_dir_for(tif_path, slug)
    stem = _fit_stem_for_path(parent, tif_path.stem, "_annot.tif")
    return parent / f"{stem}_annot.tif"


def category_annotfill_tif_path_for(tif_path: Path, slug: str) -> Path:
    parent = category_dir_for(tif_path, slug)
    stem = _fit_stem_for_path(parent, tif_path.stem, "_annotfill.tif")
    return parent / f"{stem}_annotfill.tif"


def category_mask_tif_path_for(tif_path: Path, slug: str) -> Path:
    parent = category_dir_for(tif_path, slug)
    stem = _fit_stem_for_path(parent, tif_path.stem, "_mask.tif")
    return parent / f"{stem}_mask.tif"


def category_mask_viridis_tif_path_for(tif_path: Path, slug: str) -> Path:
    parent = category_dir_for(tif_path, slug)
    stem = _fit_stem_for_path(parent, tif_path.stem, "_mask_viridis.tif")
    return parent / f"{stem}_mask_viridis.tif"


def load_annotations(tif_path: Path) -> Dict[int, List[dict]]:
    """Load this plane's shapes (every category) from its GeoJSON, keyed by
    frame index. Returns {} if nothing has been saved yet."""
    path = geojson_path_for(tif_path)
    if not path.exists():
        return {}
    try:
        return geojson_io.read_geojson(path)
    except Exception:
        return {}


def _normalize_to_uint8(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(a)
    return a.astype(np.uint8)


def _to_uint8_rgb_frame(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame)
    if a.ndim == 2:
        a = a[:, :, None]
    c = a.shape[2]
    if c == 1:
        # Grayscale/brightfield: replicate to a neutral (non-tinted) RGB
        # preview -- the common case, kept exactly as before.
        return np.ascontiguousarray(_normalize_to_uint8(np.repeat(a, 3, axis=2)))
    if c == 3:
        # Already RGB-shaped (true color, or a 3-marker fluorescence image):
        # use the channels directly, kept exactly as before.
        return np.ascontiguousarray(_normalize_to_uint8(a[:, :, :3]))
    # 2 channels, or 4+: there's no single unambiguous direct-RGB mapping,
    # so composite every channel via the same per-channel pseudo-color
    # scheme the live Annotate view uses, instead of either crashing (PIL
    # can't fill a 2-band "LA" image with a 3-tuple RGB color) or silently
    # dropping every channel past the first 3.
    return np.ascontiguousarray(qshapes.composite_all_channels_to_uint8_rgb(a))


def _render_category_annotated_stack(stack: np.ndarray, category_frames: Dict[int, List[dict]],
                                      fill: bool, force_smooth: bool = False,
                                      smooth_amount: float = 1.0) -> np.ndarray:
    """Full stack, RGB-converted, with this category's shapes burned in --
    outlined (fill=False, the original "annotated version" look) or filled
    (fill=True) -- shows every shape regardless of that shape type's
    mask-eligibility setting, since this is a visual reference, not the
    training mask."""
    n = stack.shape[0]
    out_frames = []
    for i in range(n):
        rgb = _to_uint8_rgb_frame(stack[i])
        frame_shapes = category_frames.get(i)
        if frame_shapes:
            img = Image.fromarray(rgb)
            for shape in frame_shapes:
                qshapes.draw_shape(img, shape, scale=1.0, offset=(0.0, 0.0), fill=fill,
                                    force_smooth=force_smooth, smooth_amount_override=smooth_amount)
            rgb = np.asarray(img)
        out_frames.append(rgb)
    return np.stack(out_frames, axis=0)


def _render_category_mask_stack(stack_shape: Tuple[int, int, int], category_frames: Dict[int, List[dict]],
                                 mask_types: dict, force_smooth: bool = False,
                                 smooth_amount: float = 1.0) -> Tuple[np.ndarray, np.ndarray, bool]:
    n, h, w = stack_shape
    label_frames = []
    color_frames = []
    any_instance = False
    for i in range(n):
        label_frame, color_frame, count = qshapes.rasterize_category_mask(
            category_frames.get(i, []), h, w, mask_types, force_smooth=force_smooth,
            smooth_amount_override=smooth_amount)
        any_instance = any_instance or count > 0
        label_frames.append(label_frame)
        color_frames.append(color_frame)
    return np.stack(label_frames, axis=0), np.stack(color_frames, axis=0), any_instance


def save_annotations(tif_path: Path, plane: str, image_shape, frames_shapes: Dict[int, List[dict]],
                      categories: CategoryConfig, force_smooth: bool = False,
                      smooth_amount: float = 1.0) -> None:
    """Write the canonical GeoJSON (every shape, every category) plus, for
    every category with at least one shape, three outputs under
    annotated/<slug>/ next to this plane's source tif:
    - <stem>_annot.tif: the real image with this category's shapes
      outlined (the original "annotated version" look).
    - <stem>_annotfill.tif: the same, but filled.
    - <stem>_mask.tif: a true integer object-ID label mask (0 = background,
      1/2/3/... = each instance) -- the trainable artifact.
    - <stem>_mask_viridis.tif: a viridis-colored rendering of the same
      instances, for human visual QA only.
    (The last two are only written if the category has at least one
    mask-eligible shape.)
    """
    annotated_dir_for(tif_path).mkdir(parents=True, exist_ok=True)
    geojson_io.write_geojson(geojson_path_for(tif_path), frames_shapes)

    by_category: Dict[str, Dict[int, List[dict]]] = {}
    for frame_idx, shapes_list in frames_shapes.items():
        for shape in shapes_list:
            name = shape.get("category")
            if not name:
                continue
            by_category.setdefault(name, {}).setdefault(frame_idx, []).append(shape)

    if not by_category:
        return

    stack = load_stack(tif_path)
    h, w = int(image_shape[0]), int(image_shape[1])
    n = stack.shape[0]

    for name, category_frames in by_category.items():
        slug = categories.slug_of(name) or _slugify(name)
        out_dir = category_dir_for(tif_path, slug)
        out_dir.mkdir(parents=True, exist_ok=True)

        outlined_stack = _render_category_annotated_stack(stack, category_frames, fill=False,
                                                           force_smooth=force_smooth,
                                                           smooth_amount=smooth_amount)
        tifffile.imwrite(str(category_annot_tif_path_for(tif_path, slug)), outlined_stack)

        filled_stack = _render_category_annotated_stack(stack, category_frames, fill=True,
                                                          force_smooth=force_smooth,
                                                          smooth_amount=smooth_amount)
        tifffile.imwrite(str(category_annotfill_tif_path_for(tif_path, slug)), filled_stack)

        mask_types = categories.mask_types_of(name)
        label_stack, color_stack, any_instance = _render_category_mask_stack(
            (n, h, w), category_frames, mask_types, force_smooth=force_smooth,
            smooth_amount=smooth_amount)
        if any_instance:
            tifffile.imwrite(str(category_mask_tif_path_for(tif_path, slug)), label_stack)
            tifffile.imwrite(str(category_mask_viridis_tif_path_for(tif_path, slug)), color_stack)


# ---------------------------------------------------------------------------
# "Export Final Images": step1-style flat <counter>_<name>_img.tif /
# _masks.tif pairs, one per (sample, plane, frame, category) with a
# non-empty mask, built from this tool's own rich annotation data instead of
# step1's colored-outline-pixel reverse-engineering. Shares its naming
# convention with functional_script/export_img_mask_pairs.py so output from
# either source drops straight into functional_script/train_from_exports.py.
# ---------------------------------------------------------------------------

def compress_path(path, root=None) -> str:
    """Turn a file path into a single flat, filesystem-safe name component,
    usable identically on Windows, macOS, and Linux: strip the extension,
    replace every path separator (both '/' and '\\') with '-', and drop a
    Windows drive-letter colon.

    When `root` is given, the path is first made relative to it (falling
    back to the path as-is if it isn't actually under `root`) -- dropping
    the long, constant OS/project-install prefix (e.g.
    "C:\\Users\\...\\Example_images\\") that's identical for every file in
    the dataset and was found to push real, deeply-nested paths past
    Windows' 260-character MAX_PATH limit, causing every export write to
    fail with a silent-looking FileNotFoundError. Nothing meaningful is lost
    by dropping it -- it never distinguished one sample from another."""
    s = Path(path)
    if root is not None:
        try:
            s = s.resolve().relative_to(Path(root).resolve())
        except ValueError:
            pass
    stem = os.path.splitext(str(s))[0]
    stem = stem.replace(":", "")
    stem = stem.replace("\\", "-").replace("/", "-")
    return stem


def _fit_compressed_name(output_dir: Path, compressed: str, margin: int = 40, max_len: int = 60) -> str:
    """Truncate `compressed` (keeping its tail -- the most specific part,
    e.g. the sample name -- over its generic leading folder names) so that
    any filename built as f"{output_dir}/{counter:06d}_{compressed}{suffix}"
    stays safely under Windows' 260-char MAX_PATH, no matter how deep
    `output_dir` is. Uniqueness never depends on `compressed` -- the 6-digit
    counter already guarantees it -- so shortening it is always safe.
    `compress_path`'s relative-to-root trimming reduces a *fixed* amount of
    overhead but can't guarantee compliance on its own when `images_root`
    or the chosen output folder happen to be deep; this computes the actual
    remaining budget at write time instead of assuming a fixed prefix.

    `margin` is a safety buffer kept under the real 260-char limit (so later
    additions -- an extra path segment, a longer category name -- don't
    immediately reopen the danger zone), and `max_len` caps the result even
    when the computed budget would allow something longer, so filenames stay
    consistently short and readable rather than "technically compliant but
    still long whenever there happens to be room to spare."""
    longest_suffix = "_masks.tif"  # longer than "_img.tif"; sizing for the worse case covers both
    budget = 260 - margin - len(str(output_dir)) - 1 - len("000000_") - len(longest_suffix)
    budget = min(budget, max_len)
    if budget <= 0:
        return ""
    return compressed if len(compressed) <= budget else compressed[-budget:]


_INVALID_FOLDER_CHARS = '\\/:*?"<>|'


def _sanitize_folder_name(name: str) -> str:
    """Replace any character that's invalid in a Windows folder name with
    '_', otherwise preserve `name` exactly as entered -- category names are
    free-typed by the user and almost never contain any of these, but this
    guards against a crash if one ever does."""
    return "".join("_" if c in _INVALID_FOLDER_CHARS else c for c in name).strip() or "category"


def _single_channel_to_uint8_rgb(frame: np.ndarray, channel_idx: int) -> np.ndarray:
    """Like `_to_uint8_rgb_frame`, but built from exactly one channel of a
    multi-channel frame, replicated to 3 channels -- the generic analogue of
    step1's hardcoded "take only the blue channel" extraction."""
    a = np.asarray(frame)
    if a.ndim == 2:
        single = a
    else:
        single = a[:, :, min(channel_idx, a.shape[2] - 1)]
    return _to_uint8_rgb_frame(single)


def export_final_images(images_root: Path, categories: CategoryConfig,
                         category_channel_map: Dict[str, int], output_dir: Path,
                         progress_cb=None) -> Dict:
    """For every sample/plane in `images_root`, for every category that has
    an entry in `category_channel_map` and is used anywhere in that
    sample/plane's annotations (categories without a channel assignment, or
    never drawn in this sample/plane at all, are skipped): write one
    "<counter:06d>_<compressed-sample-tif-path>_img.tif" (that frame's raw
    data at the assigned channel only, replicated to 3 channels) and matching
    "..._masks.tif" (that category's integer instance-label mask for that
    frame -- all-zero/background if the category has no shapes on this
    particular frame) for **every frame in the sample**, not just the
    annotated ones -- so a sample with N total frames always produces
    exactly N pairs per exported category, regardless of how many of those
    frames actually have an annotation.

    Each category gets its own subfolder inside `output_dir`, named after
    the category (e.g. "Annotation 1/"), further split into "xy/"/"xz/"/
    "yz/" plane subfolders, so any one `<category>/<plane>/` folder alone is
    a complete, self-contained training set -- each with its own counter
    starting at 0, not a value shared across categories or planes. Also
    writes one aggregated `export_manifest.csv` at the top of `output_dir`
    (counter, sample, plane, frame, category, channel) for traceability,
    without the img/masks filenames themselves carrying that information.

    Returns {"exported": int, "skipped_categories": [str, ...]}."""
    log = progress_cb or (lambda msg: None)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    assigned = {name: ch for name, ch in category_channel_map.items() if ch is not None}
    skipped = [name for name in categories.names() if name not in assigned]
    for name in skipped:
        log(f"Skipping category '{name}' (no channel assigned)")

    total_exported = 0
    counters: Dict[Tuple[str, str], int] = {}
    manifest_path = output_dir / "export_manifest.csv"
    with open(manifest_path, "w", newline="") as mf:
        writer = csv.writer(mf)
        writer.writerow(["counter", "sample", "plane", "frame", "category", "channel"])

        samples = discover_samples(images_root)
        for sample in samples:
            for plane in PLANES:
                tif_path = sample.tif_paths.get(plane)
                if tif_path is None:
                    continue
                frames_shapes = load_annotations(tif_path)
                if not frames_shapes:
                    continue

                by_category: Dict[str, Dict[int, List[dict]]] = {}
                for frame_idx, shapes_list in frames_shapes.items():
                    for shape in shapes_list:
                        name = shape.get("category")
                        if name:
                            by_category.setdefault(name, {}).setdefault(frame_idx, []).append(shape)

                relevant = {name: frames for name, frames in by_category.items() if name in assigned}
                if not relevant:
                    continue

                stack = load_stack(tif_path)
                h, w = stack.shape[1], stack.shape[2]

                # A sample only ever saved via "Save for Later" (never
                # "Finished") keeps every brush stroke open/unclosed, which
                # `rasterize_category_mask` treats as having no interior --
                # close them here too (same algorithm "Finish" uses) so a
                # sample's export isn't silently empty just because it was
                # never explicitly Finished, and persist the fix back to
                # this sample's own GeoJSON/annotated outputs.
                if qshapes.close_open_brush_strokes(frames_shapes):
                    save_annotations(tif_path, plane, (h, w), frames_shapes, categories)

                log(f"Exporting {sample.label} / {plane} ...")

                compressed = compress_path(tif_path, root=images_root)

                for name, category_frames in relevant.items():
                    channel_idx = assigned[name]
                    mask_types = categories.mask_types_of(name)
                    plane_dir = output_dir / _sanitize_folder_name(name) / plane
                    plane_dir.mkdir(parents=True, exist_ok=True)

                    fitted = _fit_compressed_name(plane_dir, compressed)
                    if fitted != compressed:
                        log(f"  note: shortened export filename to fit Windows' path length "
                            f"limit for {sample.label} / {plane} / {name}")

                    for frame_idx in range(stack.shape[0]):
                        shapes_list = category_frames.get(frame_idx, [])
                        label_arr, _color_arr, n = qshapes.rasterize_category_mask(
                            shapes_list, h, w, mask_types)

                        img_rgb = _single_channel_to_uint8_rgb(stack[frame_idx], channel_idx)
                        counter_key = (name, plane)
                        plane_counter = counters.get(counter_key, 0)
                        base = plane_dir / f"{plane_counter:06d}_{fitted}"
                        tifffile.imwrite(str(base) + "_img.tif", img_rgb)
                        tifffile.imwrite(str(base) + "_masks.tif", label_arr)
                        writer.writerow([plane_counter, sample.label, plane, frame_idx, name, channel_idx])
                        counters[counter_key] = plane_counter + 1
                        total_exported += 1

    log(f"Finished: exported {total_exported} img/mask pair(s).")
    return {"exported": total_exported, "skipped_categories": skipped}


# ---------------------------------------------------------------------------
# Category rename/delete cascades across the whole dataset
# ---------------------------------------------------------------------------

def _all_plane_tifs(samples) -> List[Path]:
    paths = []
    for sample in samples:
        for plane in PLANES:
            p = sample.tif_paths.get(plane)
            if p is not None:
                paths.append(p)
    return paths


def category_usage(slug: str, samples) -> Dict[str, int]:
    """sample.key -> count of saved shapes tagged with this category slug,
    for every sample that has at least one. Used to block deleting a
    category that's still referenced somewhere in the dataset."""
    usage: Dict[str, int] = {}
    for sample in samples:
        count = 0
        for plane in PLANES:
            tif_path = sample.tif_paths.get(plane)
            if tif_path is None:
                continue
            path = geojson_path_for(tif_path)
            if not path.exists():
                continue
            try:
                frames = geojson_io.read_geojson(path)
            except Exception:
                continue
            for shapes_list in frames.values():
                count += sum(1 for s in shapes_list if s.get("category_slug") == slug)
        if count:
            usage[sample.key] = count
    return usage


def rename_category_everywhere(old_name: str, new_name: str, old_slug: str, new_slug: str,
                                samples) -> Tuple[int, int]:
    """Rewrite old_name/old_slug -> new_name/new_slug in every sample's saved
    GeoJSON, and rename each annotated/<old_slug>/ folder to annotated/<new_slug>/.
    Returns (files_updated, folders_renamed)."""
    files_updated = 0
    folders_renamed = 0
    for tif_path in _all_plane_tifs(samples):
        path = geojson_path_for(tif_path)
        if path.exists():
            try:
                frames = geojson_io.read_geojson(path)
            except Exception:
                frames = None
            if frames is not None:
                changed = False
                for shapes_list in frames.values():
                    for shape in shapes_list:
                        if shape.get("category_slug") == old_slug or shape.get("category") == old_name:
                            shape["category"] = new_name
                            shape["category_slug"] = new_slug
                            changed = True
                if changed:
                    geojson_io.write_geojson(path, frames)
                    files_updated += 1

        if old_slug != new_slug:
            old_dir = category_dir_for(tif_path, old_slug)
            new_dir = category_dir_for(tif_path, new_slug)
            if old_dir.exists() and not new_dir.exists():
                old_dir.rename(new_dir)
                folders_renamed += 1

    return files_updated, folders_renamed


# ---------------------------------------------------------------------------
# Review progress persistence, mirroring seg_check's AppState/MarkStore
# ---------------------------------------------------------------------------

class ReviewStore:
    """Tracks per-sample review progress (reviewed / saved-for-later) plus a
    few last-session settings, in one JSON file next to this module -- the
    same read/write-through pattern as seg_check's AppState/MarkStore."""

    def __init__(self):
        self.data: dict = {}
        self._load()

    def _load(self):
        if REVIEW_STATE_PATH.exists():
            try:
                self.data = json.loads(REVIEW_STATE_PATH.read_text())
            except Exception:
                self.data = {}
        self.data.setdefault("last_root", None)
        self.data.setdefault("last_sample_key", None)
        self.data.setdefault("theme", None)
        self.data.setdefault("samples", {})

    def save(self):
        REVIEW_STATE_PATH.write_text(json.dumps(self.data, indent=2))

    # -- last-session settings -------------------------------------------------
    @property
    def last_root(self) -> Optional[str]:
        return self.data.get("last_root")

    @last_root.setter
    def last_root(self, value: Optional[str]):
        self.data["last_root"] = value
        self.save()

    @property
    def last_sample_key(self) -> Optional[str]:
        return self.data.get("last_sample_key")

    @last_sample_key.setter
    def last_sample_key(self, value: Optional[str]):
        self.data["last_sample_key"] = value
        self.save()

    @property
    def theme(self) -> Optional[str]:
        return self.data.get("theme")

    @theme.setter
    def theme(self, value: Optional[str]):
        self.data["theme"] = value
        self.save()

    # -- per-sample review status -------------------------------------------------
    def _entry(self, sample: "SampleRef") -> dict:
        return self.data["samples"].get(sample.key, {})

    def is_reviewed(self, sample: "SampleRef") -> bool:
        return bool(self._entry(sample).get("reviewed", False))

    def is_in_progress(self, sample: "SampleRef") -> bool:
        entry = self._entry(sample)
        return bool(entry.get("saved_at")) and not entry.get("reviewed", False)

    def mark_saved(self, sample: "SampleRef"):
        entry = self.data["samples"].setdefault(sample.key, {})
        entry["saved_at"] = datetime.now(timezone.utc).isoformat()
        self.save()

    def mark_reviewed(self, sample: "SampleRef"):
        entry = self.data["samples"].setdefault(sample.key, {})
        entry["reviewed"] = True
        entry["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        entry.setdefault("saved_at", entry["reviewed_at"])
        self.save()
