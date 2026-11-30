# SegScribble

A desktop tool for drawing semantic-segmentation training labels on 3D microscopy image stacks,
shown as three synchronized orthogonal views (XY / XZ / YZ). Labels are saved per sample as GeoJSON,
plus mask TIFFs for each category, ready for an ML training pipeline.

![SegScribble's Annotate tab: nuclei and cell outlines drawn on the XY, XZ and YZ views of a 3D stack](docs/images/annotate.png)

*Annotate tab: smoothed polygons for two categories (nuclei in cyan, cell outlines in orange) on
the three orthogonal views of the bundled example volume.*

![SegScribble's Process Images tab, showing the voxel calibration read from a raw z-stack](docs/images/process.png)

*Process Images tab: reads a raw z-stack's size, channels and voxel calibration, then builds the
XY/XZ/YZ samples to annotate.*

The full walkthrough is in **[SegScribble_User_Guide.pdf](SegScribble_User_Guide.pdf)**. A feature
overview is in [SegScribble/README.md](SegScribble/README.md).

## Authors

- Felix Y. Zhou (felix.y.zhou@vanderbilt.edu)
- Monica Brown (monica.e.brown@vanderbilt.edu)

## Requirements

- **Python 3.10, 3.11 or 3.12** with Tkinter. (Python 3.13+ won't work yet: the tool pins `numpy<2`.)
  - Windows: use the installer from <https://www.python.org/downloads/>, not the Microsoft Store version.
  - macOS: the python.org installer includes Tkinter.
  - Linux: also install your distribution's Tk package, e.g. `sudo apt install python3-tk`.
- About 300 MB of disk space for the Python packages.

## Quick start

**Windows:** double-click `run_segscribble.bat`.

**macOS / Linux:** in a terminal in this folder, run:

```bash
chmod +x run_segscribble.sh
./run_segscribble.sh
```

The first run creates a private Python environment in `.venv` and installs the dependencies, which
takes a minute or two. Later runs start immediately. With no argument, the app opens the bundled
`example_data` folder.

To open your own data, pass the dataset folder:

```
run_segscribble.bat D:\path\to\my_dataset          (Windows)
./run_segscribble.sh /path/to/my_dataset           (macOS / Linux)
```

## Try it on the example volume

`example_data/synthetic_cells.tif` is a small synthetic volume: 40 × 256 × 256 voxels, two channels
(nuclei and membrane), calibrated at 0.5 µm XY and 2.0 µm Z.

1. Launch SegScribble (it opens `example_data` by default).
2. In the **Process Images** tab, click **Read Metadata** to check the file's size and calibration,
   then click **Run** to build the samples. This writes `xy/`, `xz/` and `yz/` folders into
   `example_data`.
3. In the **Annotate** tab, select **synthetic_cells** in the dataset tree, pick a category and
   start drawing.

`example_data/make_test_volume.py` is the script that made the volume, in case you want to
regenerate or vary it.

## Your own data

Put raw z-stack TIFFs (single- or multi-channel) anywhere under a dataset folder, open that folder,
and build samples in the **Process Images** tab. If a file has no voxel-size metadata, enter the
X/Y/Z voxel size by hand there, so the XZ/YZ views are scaled correctly.

## Manual install (instead of the launcher)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
python -m SegScribble path/to/dataset_folder
```

Run the last command from this folder, the one that contains the `SegScribble/` package. With conda,
create an environment with `python=3.11`, then do the same `pip install` and run.

## Troubleshooting

- **"Could not find Python 3.10, 3.11 or 3.12":** install Python 3.12 from python.org and run the
  launcher again.
- **Setup failed partway:** delete the `.venv` folder and run the launcher again.
- **Category list:** the app saves your categories to `SegScribble/categories.json` beside the code.
  Delete that file to reset them.

## License

Copyright (C) 2026 Felix Y. Zhou and Monica Brown

SegScribble is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version. It is distributed in the hope that it will be
useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.
