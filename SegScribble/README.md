<img width="3339" height="739" alt="segscribble_text_white" src="https://github.com/user-attachments/assets/5ef881f3-6b0a-4753-b391-5d4e613fe6f8" />

# SegScribble

SegScribble is a Tkinter desktop tool for drawing semantic-segmentation training 
labels on 3D microscopy image stacks, viewed as three synchronized orthogonal 
panels (XY / XZ / YZ), without hand-annotating in an external tool.

A tutorial for using this tool can be found here:
[SegScribble_User_Guide.pdf](../SegScribble_User_Guide.pdf)

**Drawing and annotation.** Each panel shows an independently
zoomable/pannable slice stack loaded from a matched `xy`/`xz`/`yz` sample
triplet. Five shape tools — brush, ellipse, polygon, rectangle, and polyline
— mark structures (click to add a node, double-click to close/finish).
Annotations are organized into named, colored categories (semantic
classes): select a category to arm it, and every new shape freezes that
category's current color. Polygons and polylines can each be smoothed — a
per-shape Smooth checkbox + amount slider, plus a global "Smooth All"
toggle — which draws a Catmull-Rom curve through the shape's control points
for display and export without altering the stored node positions, so
nodes stay exactly where you placed them and remain individually
draggable. The smoothing choice (on/off + amount) is saved per shape in the
GeoJSON and restored exactly on reopening.

**Dataset workflow.** A left-hand dataset tree and a review workflow (Save
for Later / Finish → Next Sample) let you work through many samples in one
session. Annotations are saved per sample as GeoJSON, plus rasterized
mask/visual TIFF outputs per category, ready for a downstream ML training
pipeline.

**Building samples from raw data.** The Process tab turns a raw z-stack
TIFF into the XY/XZ/YZ sample triplets the annotator works on. "Read
Metadata" inspects the first raw TIFF in a dataset folder and reports its
size, channel count, whether it's a real 3D stack, and whether the file
carries calibrated X/Y pixel size and Z-step metadata; if a raw file has no
usable calibration, you can enter the voxel size (X/Y/Z, in the same units)
by hand, used to compute the Z-scale applied when building the XZ/YZ
views. Crop X/Y/Z fields take a smaller, randomly-positioned crop out of
each axis (Crop Z is in the same post-isotropic-correction pixel units as
X/Y, so setting all three equal gives a genuinely cubic crop).

**Navigating and editing.** Each panel zooms and pans independently, and
W/A/S/D pan the active view. Right-clicking empty canvas space opens a
quick menu (Clear slice / Reset Zoom). Right-clicking a channel row opens a
rename dialog with an optional "Global channel rename" checkbox to apply
the new label to that channel across every sample in the dataset, not just
the current one. A per-channel brightness slider sits alongside the gamma/
contrast controls, and the app window uses a custom icon (falling back
silently to Tk's default if the icon files are missing).

This tool shares its UI mechanisms (category panel, review workflow, theme
system) with the `seg_check` module in the
[SuperNova](https://github.com/BIA-Lab-Team/SuperNova) repository;
`theme.py` here is a vendored copy of its Tk theming code, so SegScribble
has no dependency on `seg_check`.

## Setup

Requires Python 3.10–3.12 with Tkinter (the standard python.org installer for
Windows includes Tkinter by default; the Microsoft Store Python package does
not reliably work for this — install from https://www.python.org/downloads/
if you don't already have a working `python`/`py` on PATH).

The launchers in the repo root (`run_segscribble.bat` / `run_segscribble.sh`)
do the setup below automatically on first run. To do it by hand, from the
repo root:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`numpy` is pinned to `<2` in `requirements.txt` to stay
compatible with [u-Segment3D](https://github.com/DanuserLab/u-segment3D), in
case you want both installed in the same environment.

## Running

Always pass the dataset root explicitly:

```bash
python -m SegScribble path\to\Example_images_root
```

`path\to\Example_images_root` is the folder that directly contains your
`<sample>_xy_sample.tif` / `_xz_sample.tif` / `_yz_sample.tif` triplets (or
their parent dataset-tree folders). If you run `python -m SegScribble` with
no argument, it falls back to a default two directories above the
`SegScribble` package folder — this only resolves to something useful in a
specific installed-app layout, so always pass the path explicitly as shown
above (the launchers default to the bundled `example_data` folder).

## Layout

```
SegScribble/
  app.py           Tkinter GUI (AnnotatorApp): the three-panel drawing UI
  data.py          dataset discovery, category config, GeoJSON + mask I/O
  shapes.py        annotation shape types (brush/ellipse/polygon/rectangle/polyline), rasterization, Catmull-Rom smoothing
  geojson_io.py    GeoJSON serialization for annotation shapes
  preprocess.py    builds the xy/xz/yz sample stacks from a raw z-stack TIFF, metadata/voxel-size reporting
  theme.py         Tk color themes (vendored from seg_check/theme.py)
  main.py          entry point (creates the Tk root and AnnotatorApp)
  __main__.py      enables `python -m SegScribble`
  assets/          app icon (icon.ico / icon.png)
```
