# FAST-GC QGIS Plugin

A QGIS Processing provider and toolbar for FAST-GC: ground classification,
DEM/DSM/CHM, terrain & hydrology, forest structure, and individual-tree
products (FAST_ITD, FAST_TREECLOUDS, FAST_TREEWAVE) over ALS, ULS, and TLS
point clouds.

The plugin is a thin, pure-Python front end: it builds `fastgc` command
lines and runs them. The actual processing (the heavy numpy/scipy/laspy/
rasterio/geopandas work) runs in a separate Python environment via the
published [`fastgc`](https://pypi.org/project/fastgc/) PyPI package, which
the plugin can install for you on first use. See the main
[README](../README.md) for the engine's own CLI reference, product
descriptions, and command syntax (including the new
[FAST_TREEWAVE section](../README.md#fast_treewave----point-cloud-native-individual-tree-detection)).

## 1. Installing the plugin

**From this repository (current release source):**

1. Download [`fastgc_qgis-0.3.0.zip`](fastgc_qgis-0.3.0.zip) from this
   folder (or build it yourself: zip the `fastgc_qgis/` folder here so that
   `fastgc_qgis/metadata.txt` sits at the top level of the archive).
2. In QGIS: **Plugins → Manage and Install Plugins… → Install from ZIP**,
   pick the downloaded file, and click **Install Plugin**.
3. Enable **FAST-GC** in the plugin list if it isn't already checked.
4. The first time you run a FAST-GC tool, the plugin looks for the `fastgc`
   engine. If it isn't found, it offers to install it automatically into a
   dedicated environment (a visible message-bar notice and progress bar;
   nothing happens silently). This needs a Python 3.12--3.14 available on
   your system and an internet connection to reach PyPI.

**From the official QGIS Plugin Repository**, once published there:
**Plugins → Manage and Install Plugins…**, search for **FAST-GC**, and click
**Install Plugin**.

**Requirements:** QGIS 3.22+ (Qt5 or Qt6 build; QGIS 4.x is supported).
The plugin itself needs no extra Python packages in QGIS's own
environment — only the separate `fastgc` engine environment does.

## 2. Troubleshooting

**"Couldn't load plugin 'fastgc_qgis'" / an error during `initGui()`**
Make sure you installed the ZIP exactly as downloaded, without manually
editing or partially extracting it. If the traceback mentions a missing Qt
attribute, update QGIS — the plugin targets both Qt5 and Qt6 QGIS builds,
and a very old or unusual build may lack an enum it expects.

**The engine won't install automatically**
Open **View → Panels → Log Messages**, select the **FAST-GC** tab, and
look for the install log. Common causes: no Python 3.12--3.14 found on
your system (install one and set it under the plugin's settings as
`python_path`), or no network access to PyPI (install `fastgc` yourself
into a Python 3.12--3.14 virtual environment, then point the plugin's
`python_path` setting at that environment's `fastgc`/`python` executable).

**A tool's output doesn't update / a run seems stuck**
Check the FAST-GC console/log panel for the actual `fastgc` command and
its output — every tool shows the exact command line it runs. Large
datasets can take a long time; the progress bar and worker count shown
there reflect real engine progress, not the plugin UI.

**The Inspect tool shows "needs numpy in QGIS's own Python"**
This is the one tool that renders directly inside QGIS's own Python
(everything else runs in the separate `fastgc` engine environment).
Nearly every QGIS install already has numpy; if yours doesn't, install it
with QGIS's own Python (e.g. the OSGeo4W shell on Windows:
`python -m pip install numpy`).

**FAST_TREEWAVE runs but doesn't use the new engine CLI path**
This only matters if you're comparing behaviour against an engine version:
the plugin checks the installed `fastgc --version` and uses the real
`--products FAST_TREEWAVE` CLI automatically once it's **0.3.0 or newer**;
on an older engine it transparently falls back to its own bundled script.
Update the engine (the plugin's install/update tool, or
`pip install --upgrade fastgc` in its environment) to get the native path.

**Still stuck?** Open an issue with the exact error message and the
logged `fastgc` command line: <https://github.com/nadeemfareed/FAST-GC/issues>

## 3. Toolbar, tools, and feature guide

Every FAST-GC task has its own toolbar icon and Processing/menu entry
(Ground classification, FAST-GIS sampling, Terrain & hydrology, Forest
structure, Tree segmentation, Inspect, and more). For an always-up-to-date,
in-app walkthrough of every tool, click the **Help (quick guide)** toolbar
icon inside the plugin — it summarises each tool, its inputs, and what it
produces, generated from the same option definitions the tools themselves
use, so it never drifts out of sync with the installed version.

For the underlying products, their file naming, and what each one means,
see the main repository README's
[FAST-GC Product Families](../README.md#fast-gc-product-families) section.
