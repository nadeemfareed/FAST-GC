# FAST-GC for QGIS and CloudCompare

Two thin front ends over **one shared core** (`src/fastgc_gis`, standard library only):

| Piece | What it does |
|---|---|
| `fastgc_gis.schema` | Single declarative description of every `fastgc` option and of the user-facing tools. Everything else is generated from it. |
| `fastgc_gis.command` / `runner` | Values → `fastgc` argv, validation, subprocess with live log, progress parsing, cancel. |
| `fastgc_gis.environment` | Finds `fastgc`, or creates a private venv and `pip install fastgc` from PyPI (needs Python 3.12–3.14 on the machine). |
| `fastgc_gis.outputs` | Finds results via fastgc's own `FASTGC_VIEW_MANIFEST.json`, plus a product-folder scan (vector hydrology etc.). |
| `fastgc_gis.dialog` | One Qt dialog (generated from the schema) used by both hosts. |
| `qgis_plugin/fastgc_qgis` | Processing provider (toolbox, batch, modeler, `qgis_process`) + menu dialog. Results load into the project. |
| `src/fastgc_cloudcompare` | CloudCompare Python plugin: one tool, ground classification without tiling (ALS / ULS / TLS chosen in the dialog). Exports the selected cloud to LAS with its global shift, runs FAST-GC, loads the ground-classified cloud and optionally the height-normalised cloud back. |

fastgc is always run as a subprocess in its own environment, so QGIS' and CloudCompare's embedded Pythons
(often older than 3.12) don't matter, and the AGPL engine stays a separate program.

## Tools (mirrors one `fastgc` command)
1. **Ground classification** (main tool; `--workflow tile-run-merge`): input LAS/LAZ file or folder, output root folder,
   sensor (ALS / ULS / TLS), tile size, buffer, then optional *additional products* from the point cloud
   (DEM, DSM, normalised cloud, CHM with tick-box CHM methods, grid resolution). FAST-GC creates and fills the sub-folders.
2. **Terrain and hydrology**, 3. **Forest structure**, 4. **Individual tree detection**: separate tools that link
   automatically to the latest ground-classification run (no paths to enter; override under Advanced).
*Setup ▸ Install / update FAST-GC engine* installs `fastgc` from PyPI into a private environment (also done on first use).

Not included yet: per-tree point clouds (fastgc looks for the merged normalised cloud in the processed root, but merge writes it to the merged folder) and raster change detection.

## Install

**QGIS** — Plugins ▸ Manage and Install ▸ Install from ZIP ▸ `dist/fastgc_qgis-0.2.1.zip`.
Then *Plugins ▸ FAST-GC ▸ FAST-GC…* and click **Install / update engine** once (or set your own `fastgc` with *Set engine executable…*).
Algorithms appear in the Processing Toolbox under **FAST-GC**.

**CloudCompare** (2.13+ with the Python plugin, as for 3DFin) — in CloudCompare's Python environment:
`pip install fastgc-gis[cloudcompare]` (or the wheel in `dist/`). Restart CloudCompare; *Plugins ▸ Python plugins* lists
*FAST-GC: Ground classification*. Select one cloud (or none, to pick a LAS/LAZ file in the dialog), choose ALS, ULS or TLS, and run. Only point clouds come back: the ground-classified cloud (`_ground`) and, if ticked, the height-normalised cloud (`_normalized`). Rasters and other products are in the QGIS plugin.

## Develop
```
python tools/build.py                 # dist/: QGIS zip + wheel
FASTGC_EXE=/path/to/fastgc FASTGC_TEST_LAZ=/path/to/small.laz python -m unittest discover -s tests
```
When fastgc adds options, add a `Param` in `schema.py`; both front ends pick it up.
`tests/test_core.py::test_schema_matches_help_flags` checks the schema against the installed CLI.

## Citation
These plugins only wrap FAST-GC; if you use the results, please cite the method paper:

> Fareed, N.; Numata, I.; Silva, C.A.; Prichard, S.J. FAST-GC: A Fully Adaptive Self-Tuning Ground Classification
> Algorithm for Multi-Platform LiDAR Sensors. *Sensors* 2026, 26(21), 7032. https://doi.org/10.3390/s26217032

and the software release (`CITATION.cff` in https://github.com/nadeemfareed/FAST-GC).

Author / contact: Nadeem Fareed, nadeem@geomatics.ncku.edu.tw
