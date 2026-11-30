"""Preprocessing: turn a raw, full-resolution, possibly multi-channel z-stack
TIFF into the small xy/xz/yz sample-stack format the annotator consumes
(see data.py's discover_samples/load_stack/load_positions).

A source volume of any axis order tifffile reports (e.g. "ZCYX", "ZYXC",
plain "ZYX") is first normalized to a canonical (Z, Y, X, C) view, then for
each plane a handful of random cross-sections are sampled and written out as
a small stack plus a companion "_pos.csv" recording which source position
each frame came from -- exactly the format already produced by whatever
generated the existing Example_images sample sets.
"""
from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import tifffile
from skimage.transform import resize as _skimage_resize

PLANES = ("xy", "xz", "yz")
DEFAULT_FRAMES_PER_PLANE = 10
DEFAULT_DOWNSAMPLE = 1
MAX_DOWNSAMPLE = 6


def load_volume_zyxc(path: Path) -> np.ndarray:
    """Load a TIFF and return it as a (Z, Y, X, C) array (memmapped where
    possible), regardless of the source's native axis order. Adds a trailing
    size-1 channel axis if the source has none."""
    with tifffile.TiffFile(str(path)) as tf:
        axes = tf.series[0].axes.upper()

    try:
        arr = tifffile.memmap(str(path))
    except Exception:
        arr = tifffile.imread(str(path))

    if len(axes) != arr.ndim:
        # Fallback: can't trust the axes string against the actual array
        # shape (unusual files) -- assume it's already (Z, Y, X[, C]).
        if arr.ndim == 3:
            arr = arr[:, :, :, np.newaxis]
        return arr

    # Squeeze out any axis that isn't one of Z/Y/X/C (e.g. a stray size-1 "T")
    # by indexing its first position, then reorder what's left to Z,Y,X,C.
    keep = [i for i, a in enumerate(axes) if a in ("Z", "Y", "X", "C")]
    drop = [i for i, a in enumerate(axes) if a not in ("Z", "Y", "X", "C")]
    if drop:
        indexer = [0 if i in drop else slice(None) for i in range(arr.ndim)]
        arr = arr[tuple(indexer)]
        axes = "".join(axes[i] for i in keep)

    if "C" not in axes:
        arr = arr[..., np.newaxis]
        axes = axes + "C"

    if "Z" not in axes:
        # Plain 2D (or already-squeezed single-slice) source: synthesize a
        # size-1 Z axis so every caller can still treat this as (Z, Y, X, C)
        # -- with Z == 1 signaling "no real z-stack" -- instead of this
        # indexing below raising on "Z".
        arr = arr[np.newaxis, ...]
        axes = "Z" + axes

    order = [axes.index(a) for a in "ZYXC"]
    return np.transpose(arr, order)


def compute_z_scale(path: Path) -> float:
    """How many XY-pixel-widths one Z-step physically spans, derived from
    ImageJ's "spacing" metadata (the Z-step, in some physical unit) and the
    XResolution tag (pixels per that same unit, assuming square XY pixels --
    the standard microscopy convention). Returns 1.0 (no correction) if
    either piece of metadata is missing or unusable, so an uncalibrated file
    just keeps today's uncorrected behavior instead of erroring or guessing.
    """
    try:
        with tifffile.TiffFile(str(path)) as tf:
            ij = tf.imagej_metadata or {}
            spacing = ij.get("spacing")
            xres_tag = tf.pages[0].tags.get("XResolution")
            if not spacing or xres_tag is None:
                return 1.0
            num, den = xres_tag.value
            if not den:
                return 1.0
            pixels_per_unit = num / den
            ratio = float(spacing) * pixels_per_unit
            return ratio if ratio > 0 else 1.0
    except Exception:
        return 1.0


def read_metadata_summary(dataset_dir: Path) -> str:
    """Inspect the first raw .tif found under `dataset_dir` (the same
    scan/exclusion rule `process_dataset_folder` uses, so this reports on a
    file that would actually be processed) and summarize its image size,
    whether it has a real Z-stack or is flat/2D, and whether X/Y pixel size
    and Z step calibration are present in its metadata -- a read-only
    diagnostic aid for deciding whether the manual Voxel size fields are
    needed (see generate_samples_for_tif's `voxel_size` parameter)."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        return f"Not a folder: {dataset_dir}"

    tif_paths = sorted(
        p for p in dataset_dir.rglob("*.tif")
        if p.relative_to(dataset_dir).parts[0] not in PLANES
    )
    if not tif_paths:
        return "No .tif files found under this folder."

    src_path = tif_paths[0]
    lines = [f"File read: {src_path.name}"]

    try:
        vol = load_volume_zyxc(src_path)
        z_n, y_n, x_n, c_n = vol.shape
        lines.append(f"Image size (pixels): {x_n} x {y_n}, {c_n} channel(s)")
        if z_n <= 1:
            lines.append("Z-planes: 1 (flat / 2D, no Z-stack)")
        else:
            lines.append(f"Z-planes: {z_n}")
    except Exception as e:
        lines.append(f"Could not read image data: {e}")
        return "\n".join(lines)

    try:
        with tifffile.TiffFile(str(src_path)) as tf:
            ij = tf.imagej_metadata or {}
            spacing = ij.get("spacing")
            unit = ij.get("unit") or "(unit unknown)"
            xres_tag = tf.pages[0].tags.get("XResolution")
            yres_tag = tf.pages[0].tags.get("YResolution")

            def px_size(tag):
                if tag is None:
                    return None
                num, den = tag.value
                if not num or not den:
                    return None
                # A ratio of exactly 1 (e.g. the common (1, 1) pair) is
                # libtiff/tifffile's own uncalibrated-save default, not a
                # real pixel size -- note: this is a heuristic, not a formal
                # guarantee (confirmed directly that `ResolutionUnit` can't
                # be used for this instead, since tifffile itself writes
                # ResolutionUnit=NONE even for genuinely-calibrated files
                # saved without an explicit resolutionunit= argument), but a
                # real microscopy pixel size coincidentally landing on
                # exactly 1.0 is implausible enough to treat as a safe signal.
                if num == den:
                    return None
                return den / num  # physical units per pixel

            x_size = px_size(xres_tag)
            y_size = px_size(yres_tag)

            lines.append("")
            if spacing or x_size or y_size:
                lines.append("Voxel calibration found in file metadata:")
                lines.append(f"  X pixel size: {x_size:.6g} {unit}" if x_size else "  X pixel size: not found")
                lines.append(f"  Y pixel size: {y_size:.6g} {unit}" if y_size else "  Y pixel size: not found")
                lines.append(f"  Z step (spacing): {spacing} {unit}" if spacing else "  Z step (spacing): not found")
            else:
                lines.append("No voxel calibration metadata found in this file -- enter X/Y/Z "
                              "voxel size manually below if isotropic correction is needed.")
    except Exception as e:
        lines.append(f"Could not read metadata: {e}")

    return "\n".join(lines)


def read_channel_labels(path: Path, n_channels: int) -> List[Optional[str]]:
    """Best-effort per-channel label/wavelength detection from the source
    TIFF's metadata (e.g. "405", "488", "DAPI", ...). Tries ImageJ's
    "Labels" entry (per-slice labels that often cycle through channel names
    -- deduped in order, kept only if that yields exactly `n_channels`
    distinct names) and OME-XML channel names, in that order. Returns a list
    of `n_channels` entries, each `None` where nothing usable was found --
    never raises, so an uncalibrated/unusual file just falls back to the
    caller's own "Ch N" labeling."""
    try:
        with tifffile.TiffFile(str(path)) as tf:
            ij = tf.imagej_metadata or {}
            labels = ij.get("Labels")
            if labels:
                uniq: List[str] = []
                for label in labels:
                    if label not in uniq:
                        uniq.append(label)
                    if len(uniq) >= n_channels:
                        break
                if len(uniq) == n_channels:
                    return uniq

            ome = getattr(tf, "ome_metadata", None)
            if ome:
                import re
                names = re.findall(r'<Channel\b[^>]*\bName="([^"]+)"', ome)
                if len(names) >= n_channels:
                    return names[:n_channels]
    except Exception:
        pass
    return [None] * n_channels


def _resize_frame(frame: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Resize a (H, W, C) frame's first two axes to `target_shape` (rounded,
    floored at 1px), preserving dtype and channel count. A no-op (returns
    `frame` unchanged) when the target already matches, so frames that don't
    need correction/downsampling never round-trip through an interpolation."""
    h, w = frame.shape[:2]
    th, tw = max(1, round(target_shape[0])), max(1, round(target_shape[1]))
    if (th, tw) == (h, w):
        return frame
    anti_alias = th < h or tw < w
    out = _skimage_resize(frame, (th, tw, frame.shape[2]), order=1, mode="edge",
                           preserve_range=True, anti_aliasing=anti_alias)
    return out.astype(frame.dtype)


def pick_random_positions(n_available: int, count: int, rng: Optional[random.Random] = None) -> List[int]:
    rng = rng or random.Random()
    if n_available <= count:
        return list(range(n_available))
    return sorted(rng.sample(range(n_available), count))


def _write_pos_csv(path: Path, plane: str, positions: List[int],
                    crop_x0: Optional[List[int]] = None,
                    crop_y0: Optional[List[int]] = None,
                    crop_z0: Optional[List[int]] = None) -> None:
    header = f",pos_{plane}"
    if crop_x0 is not None and crop_y0 is not None:
        header += ",crop_x0,crop_y0"
        if crop_z0 is not None:
            header += ",crop_z0"
            rows = [f"{i},{p},{crop_x0[i]},{crop_y0[i]},{crop_z0[i]}" for i, p in enumerate(positions)]
        else:
            rows = [f"{i},{p},{crop_x0[i]},{crop_y0[i]}" for i, p in enumerate(positions)]
    else:
        rows = [f"{i},{p}" for i, p in enumerate(positions)]
    path.write_text("\n".join([header] + rows))


def _write_channel_labels_json(path: Path, labels: List[Optional[str]]) -> None:
    path.write_text(json.dumps(labels))


# A literal folder with this name is just a raw-file container (the old
# user-configurable "sub-folder name" convention from before the Process
# Images tab scanned the dataset folder directly) -- never a meaningful
# region, so it's ignored when deriving region/day. This keeps a file's
# computed output path stable (and therefore overwritten on reprocessing,
# not duplicated into a new tree entry) regardless of whether the scan root
# passed in happens to be the dataset folder itself or this subfolder.
_PASSTHROUGH_FOLDER_NAMES = {"sub_sample"}


def _region_day_for(src_path: Path, sub_sample_root: Path, dataset_name: str) -> Tuple[str, str]:
    """Mirror the source file's own location under the scanned sub-folder
    when it's organized as <sub_sample_root>/<region>/<day>/<file>.tif;
    degrade gracefully with fewer intervening folders so every sample still
    gets a real, unique region/day rather than a blank tree node."""
    rel_parts = src_path.resolve().relative_to(sub_sample_root.resolve()).parts[:-1]
    rel_parts = tuple(p for p in rel_parts if p not in _PASSTHROUGH_FOLDER_NAMES)
    stem = src_path.stem
    if len(rel_parts) >= 2:
        return rel_parts[-2], rel_parts[-1]
    if len(rel_parts) == 1:
        return rel_parts[0], stem
    return dataset_name, stem


def _random_crop_1axis(frame: np.ndarray, axis: int, avail: int, want: Optional[int],
                        rng: random.Random) -> Tuple[np.ndarray, int, int]:
    """Crop `frame` along `axis` to `want` pixels, randomly positioned within
    the `avail` pixels actually present on that axis. A no-op (returns
    `frame`/`avail`/offset 0 unchanged) when `want` is None or already >=
    `avail`, so leaving the crop fields blank reproduces today's behavior
    exactly -- offset 0 accurately describes "spans the whole axis" in that
    case, not a special-cased sentinel."""
    if want is None or want >= avail:
        return frame, avail, 0
    start = rng.randint(0, avail - want)
    indexer = [slice(None)] * frame.ndim
    indexer[axis] = slice(start, start + want)
    return frame[tuple(indexer)], want, start


def generate_samples_for_tif(src_path: Path, dataset_dir: Path, sub_sample_root: Path,
                              frames_per_plane: int = DEFAULT_FRAMES_PER_PLANE,
                              downsample: int = DEFAULT_DOWNSAMPLE,
                              crop_width: Optional[int] = None,
                              crop_height: Optional[int] = None,
                              crops_per_plane: int = 1,
                              voxel_size: Optional[Tuple[float, float, float]] = None,
                              rng: Optional[random.Random] = None,
                              crop_depth: Optional[int] = None) -> Dict:
    """Load `src_path`, sample each plane, and write
    <dataset_dir>/<plane>/<region>/<day>/<name>_<plane>_sample.tif (+ _pos.csv).

    `xz`/`yz` frames have their thin (Z) axis resampled by `compute_z_scale`
    so they're isotropic (a raw index-for-index copy is typically several
    times too compressed in Z relative to X/Y for real microscopy z-steps).
    `downsample` (1-6) uniformly shrinks every output frame's spatial axes
    (composed with the isotropic correction in one resize for xz/yz, so
    proportions stay correct) -- 1 means no downsampling at all.

    `crop_width`/`crop_height` (in source pixels, before downsampling), when
    given, restrict each sampled frame's lateral field of view to a randomly
    positioned sub-region of that size -- a fresh random position is picked
    for every sampled frame. A requested size larger than this file's actual
    width/height is clamped to the file's own size (noted in the returned
    summary's "notes" list) rather than erroring.

    `crop_depth`, when given, is in the same *post-isotropic-correction*
    pixel units as `crop_width`/`crop_height` -- not a raw Z-slice count --
    so setting all three to e.g. 256 produces a genuinely cubic crop across
    X, Y, and Z rather than a thin Z strip. Internally it's converted to a
    raw slice count (`crop_depth / z_scale`), that many Z-slices are cropped
    at a random position (same mechanism as X/Y), and the usual isotropic
    resize brings the result back to the requested pixel size. Only applies
    to `xz`/`yz` (a single `xy` slice has no Z axis to crop); left blank,
    the full source Z depth is used, exactly as before this parameter
    existed.

    `crops_per_plane` (>= 1) produces that many independent *separate output
    files* per plane -- e.g. 2 produces "<name>_crop1_<plane>_sample.tif" and
    "<name>_crop2_<plane>_sample.tif" -- each with its own independently
    randomized crop placement per frame. The sampled Z (or Y/X) positions
    themselves are picked once per plane and reused identically across every
    crop variant, so frame i of every variant always comes from the same
    source position -- only the crop window (and resulting pixel content)
    differs between variants. With the default crops_per_plane=1, output
    naming/paths are unchanged (no "_cropN" suffix).

    Returns a small summary dict ({"runs": [{"name", "outputs"}, ...], ...})
    for logging."""
    rng = rng or random.Random()
    downsample = max(1, int(downsample))
    crops_per_plane = max(1, int(crops_per_plane))
    vol = load_volume_zyxc(src_path)
    z_n, y_n, x_n, _c_n = vol.shape
    region, day = _region_day_for(src_path, sub_sample_root, dataset_dir.name)
    base_name = src_path.stem
    if voxel_size is not None:
        vx, vy, vz = voxel_size
        z_scale_x = vz / vx if vx > 0 else 1.0  # used for the "xz" plane (wide axis = X)
        z_scale_y = vz / vy if vy > 0 else 1.0  # used for the "yz" plane (wide axis = Y)
    else:
        z_scale_x = z_scale_y = compute_z_scale(src_path)
    channel_labels = read_channel_labels(src_path, _c_n)

    notes: List[str] = []
    eff_crop_w = None
    if crop_width:
        eff_crop_w = min(crop_width, x_n)
        if eff_crop_w < crop_width:
            notes.append(f"crop width {crop_width} exceeds source width {x_n} "
                         f"for {src_path.name}; using {eff_crop_w}")
    eff_crop_h = None
    if crop_height:
        eff_crop_h = min(crop_height, y_n)
        if eff_crop_h < crop_height:
            notes.append(f"crop height {crop_height} exceeds source height {y_n} "
                         f"for {src_path.name}; using {eff_crop_h}")

    def _crop_depth_to_raw_z(z_scale: float) -> Optional[int]:
        if not crop_depth:
            return None
        raw = round(crop_depth / z_scale) if z_scale > 0 else crop_depth
        eff = min(raw, z_n)
        if eff < raw:
            notes.append(f"crop depth {crop_depth} exceeds source Z extent "
                         f"for {src_path.name}; using {eff} raw slice(s)")
        return eff

    eff_crop_z_x = _crop_depth_to_raw_z(z_scale_x)
    eff_crop_z_y = _crop_depth_to_raw_z(z_scale_y)
    has_crop = eff_crop_w is not None or eff_crop_h is not None or crop_depth is not None

    planes = (("xy", z_n), ("xz", y_n), ("yz", x_n))
    if z_n <= 1:
        # No real z-stack (plain 2D source, or a single-slice stack) --
        # xz/yz cross-sections would be a useless 1-pixel-wide sliver, so
        # only generate the xy plane (still honoring downsample/crop).
        planes = (("xy", z_n),)

    names = [base_name if crops_per_plane == 1 else f"{base_name}_crop{i + 1}"
             for i in range(crops_per_plane)]
    runs_outputs: List[Dict] = [dict() for _ in range(crops_per_plane)]

    for plane, axis_n in planes:
        # Picked once per plane and reused for every crop variant below, so
        # frame i of each variant always comes from the same source position.
        positions = pick_random_positions(axis_n, frames_per_plane, rng)
        for crop_idx in range(crops_per_plane):
            frames = []
            crop_x0s: List[int] = []
            crop_y0s: List[int] = []
            crop_z0s: List[int] = []
            z_cropped = False
            for pos in positions:
                if plane == "xy":
                    frame = np.asarray(vol[pos, :, :, :])
                    frame, used_h, y0 = _random_crop_1axis(frame, 0, y_n, eff_crop_h, rng)
                    frame, used_w, x0 = _random_crop_1axis(frame, 1, x_n, eff_crop_w, rng)
                    z0 = 0
                    target = (used_h / downsample, used_w / downsample)
                elif plane == "xz":
                    frame = np.asarray(vol[:, pos, :, :])
                    frame, used_w, x0 = _random_crop_1axis(frame, 1, x_n, eff_crop_w, rng)
                    frame, used_z, z0 = _random_crop_1axis(frame, 0, z_n, eff_crop_z_x, rng)
                    y0 = 0
                    z_cropped = z_cropped or eff_crop_z_x is not None
                    target = (used_z * z_scale_x / downsample, used_w / downsample)
                else:
                    frame = np.asarray(vol[:, :, pos, :])
                    frame, used_h, y0 = _random_crop_1axis(frame, 1, y_n, eff_crop_h, rng)
                    frame, used_z, z0 = _random_crop_1axis(frame, 0, z_n, eff_crop_z_y, rng)
                    x0 = 0
                    z_cropped = z_cropped or eff_crop_z_y is not None
                    target = (used_z * z_scale_y / downsample, used_h / downsample)
                frames.append(_resize_frame(frame, target))
                crop_x0s.append(x0)
                crop_y0s.append(y0)
                crop_z0s.append(z0)
            stack = np.stack(frames, axis=0)

            name = names[crop_idx]
            out_dir = dataset_dir / plane / region / day
            out_dir.mkdir(parents=True, exist_ok=True)
            tif_path = out_dir / f"{name}_{plane}_sample.tif"
            tifffile.imwrite(str(tif_path), stack)
            _write_pos_csv(out_dir / f"{name}_{plane}_sample_pos.csv", plane, positions,
                            crop_x0s if has_crop else None, crop_y0s if has_crop else None,
                            crop_z0s if z_cropped else None)
            _write_channel_labels_json(out_dir / f"{name}_{plane}_sample_channels.json", channel_labels)
            runs_outputs[crop_idx][plane] = {"path": str(tif_path), "shape": stack.shape,
                                              "positions": positions}

    runs = [{"name": names[i], "outputs": runs_outputs[i]} for i in range(crops_per_plane)]
    return {"source": str(src_path), "region": region, "day": day, "runs": runs, "notes": notes}


def process_dataset_folder(dataset_dir: Path,
                            frames_per_plane: int = DEFAULT_FRAMES_PER_PLANE,
                            downsample: int = DEFAULT_DOWNSAMPLE,
                            crop_width: Optional[int] = None,
                            crop_height: Optional[int] = None,
                            crops_per_plane: int = 1,
                            voxel_size: Optional[Tuple[float, float, float]] = None,
                            progress_cb: Optional[Callable[[str], None]] = None,
                            crop_depth: Optional[int] = None) -> Dict:
    """Recursively process every *.tif found anywhere under `dataset_dir`,
    treating `dataset_dir` itself as both the scan root for raw source files
    and the root the {xy,xz,yz} sample folders are written into. Files
    already under one of those output plane folders (from a previous run)
    are skipped, so re-running on the same folder doesn't re-ingest its own
    output as new source data. One bad file doesn't abort the batch. Returns
    {"processed": int, "failed": int, "errors": [(path, message), ...]}."""
    log = progress_cb or (lambda msg: None)

    if not dataset_dir.is_dir():
        log(f"No such folder: {dataset_dir}")
        return {"processed": 0, "failed": 0, "errors": [(str(dataset_dir), "folder not found")]}

    tif_paths = sorted(
        p for p in dataset_dir.rglob("*.tif")
        if p.relative_to(dataset_dir).parts[0] not in PLANES
    )
    processed = 0
    errors = []
    log(f"Found {len(tif_paths)} .tif file(s) under {dataset_dir}")
    for src_path in tif_paths:
        try:
            log(f"Processing {src_path.name} ...")
            try:
                summary = generate_samples_for_tif(src_path, dataset_dir, dataset_dir,
                                                    frames_per_plane, downsample,
                                                    crop_width, crop_height, crops_per_plane,
                                                    voxel_size, crop_depth=crop_depth)
            except (OSError, PermissionError):
                # Likely a transient Windows file lock (e.g. the Annotate
                # tab had this same file memory-mapped a moment ago) rather
                # than a genuinely bad source file -- force a GC sweep to
                # release any lingering reference and retry once before
                # giving up.
                gc.collect()
                time.sleep(0.2)
                summary = generate_samples_for_tif(src_path, dataset_dir, dataset_dir,
                                                    frames_per_plane, downsample,
                                                    crop_width, crop_height, crops_per_plane,
                                                    voxel_size, crop_depth=crop_depth)
            processed += 1
            for note in summary.get("notes", []):
                log(f"  note: {note}")
            n_runs = len(summary.get("runs", []))
            if n_runs > 1:
                log(f"  generated {n_runs} crop variant(s)")
            log(f"  done: {src_path.name}")
        except Exception as e:
            errors.append((str(src_path), str(e)))
            log(f"  FAILED: {src_path.name} -- {e}")

    log(f"Finished: {processed} processed, {len(errors)} failed.")
    return {"processed": processed, "failed": len(errors), "errors": errors}
