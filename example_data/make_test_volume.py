"""Generate a small synthetic 2-channel 3D cell volume for trying out SegScribble.

Output: an ImageJ hyperstack TIFF (ZCYX, uint16), 40 x 256 x 256 voxels, channels
"nuclei" and "membrane", calibrated at 0.5 x 0.5 um (XY) and 2.0 um (Z).

Usage:  python make_test_volume.py out.tif
"""
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_cells.tif")
out.parent.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

Z, Y, X = 40, 256, 256
dz, dxy = 2.0, 0.5  # um
zz, yy, xx = np.meshgrid(np.arange(Z) * dz, np.arange(Y) * dxy, np.arange(X) * dxy, indexing="ij")

labels = np.zeros((Z, Y, X), np.uint16)
nuclei = np.zeros((Z, Y, X), np.float32)
n_cells = 30
for i in range(1, n_cells + 1):
    c = rng.uniform([10, 12, 12], [Z * dz - 10, Y * dxy - 12, X * dxy - 12])
    r = rng.uniform([7, 7, 7], [11, 12, 12])  # cell radii (um), z, y, x
    d = ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2
    labels[(d <= 1) & (labels == 0)] = i
    nuclei += np.where(d <= 0.35, 1.0, 0.0)  # nucleus = inner ~60% radius

# Membrane channel: boundaries of the cell labels
edges = (ndi.maximum_filter(labels, 3) != ndi.minimum_filter(labels, 3)) & (ndi.maximum_filter(labels, 3) > 0)
membrane = edges.astype(np.float32)


def finish(img, sigma, peak, bg):
    img = ndi.gaussian_filter(img, sigma) * peak + bg
    img = rng.poisson(np.clip(img, 0, None)).astype(np.float32)
    img += rng.normal(0, 20, img.shape)
    return np.clip(img, 0, 65535).astype(np.uint16)


ch_nuc = finish(nuclei, (0.7, 1.5, 1.5), 3000, 200)
ch_mem = finish(membrane, (0.7, 1.2, 1.2), 4000, 150)
vol = np.stack([ch_nuc, ch_mem], axis=1)  # ZCYX

tifffile.imwrite(
    str(out), vol, imagej=True,
    resolution=(1 / dxy, 1 / dxy),
    metadata={"axes": "ZCYX", "spacing": dz, "unit": "um", "Labels": ["nuclei", "membrane"]},
)
print(f"wrote {out}  shape={vol.shape} dtype={vol.dtype}  ({out.stat().st_size / 1e6:.1f} MB)")
