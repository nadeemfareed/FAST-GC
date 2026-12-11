"""Short, ArcGIS/QGIS-style help for each tool, generated from the schema (so it never drifts from the options).

``help_html(task_id)`` returns a self-contained HTML page; ``open_help`` shows it in the user's browser.
"""
from __future__ import annotations

import html
import tempfile
from pathlib import Path
from typing import Dict, Tuple

from . import CITATION, settings
from .schema import TASKS, TILE_NOTES, params_for_task, task_by_id

REPO_URL = "https://github.com/nadeemfareed/FAST-GC"
PAPER_URL = "https://doi.org/10.3390/s26217032"

# parameter -> (what it does, what you get when it is left alone)
PARAM_HELP: Dict[str, Tuple[str, str]] = {
    "sensor_mode": ("Platform that collected the points. FAST-GC uses a different ground algorithm for each.",
                    "ALS (airborne)"),
    "recursive": ("Also look inside sub-folders for LAS/LAZ files.", "off (switched on automatically if the "
                  "files are only in sub-folders)"),
    "tile_size_m": ("Core size of each square tile (m). Smaller tiles = less memory per worker and more "
                    "parallel work, but more edges.", "Empty = automatic: ALS and ULS 50 m, TLS 30 m (a single TLS plot up to "
                    "60 m is processed as one tile). Slow computer: 60 m (ALS/ULS), 30 m (TLS)"),
    "buffer_m": ("Margin added around every tile (m) so edge points keep their neighbours. It is removed again "
                 "when the tiles are merged.", "Empty = automatic: ALS and ULS 3 m, TLS 2 m"),
    "products": ("Extra products to derive from the classified ground, in the same run.", "none (ground only)"),
    "grid_res": ("Cell size (m) of the DEM, DSM, normalised cloud and CHM rasters.", "0.5 m"),
    "dem_method": ("How the ground points are turned into the DEM: min, max, mean, nearest or idw.", "min"),
    "dsm_method": ("How the surface model is built: min, max, mean, nearest, idw or spikefree.", "max"),
    "chm_methods": ("Canopy height model algorithms to produce. Tick several to compare them; each is "
                    "written to its own folder.", "p2r"),
    "chm_smooth_method": ("Optional smoothing of the CHM: none, median or gaussian.", "none"),
    "chm_min_height": ("Heights below this value (m) are set to 0 in the CHM.", "0 m"),
    "small_tile_merge_frac": ("Edge tiles smaller than this fraction of a full tile are merged into a neighbour.",
                              "0.25"),
    "use_existing_tiles": ("The input folder already holds tiles: use them as they are instead of re-tiling.",
                           "off"),
    "overwrite_tiles": ("Rebuild the tiles even if tiles from an earlier run exist. (FAST-GC asks you when "
                        "earlier results are found, so you rarely need this.)", "off"),
    "cleanup_tiles": ("Delete the temporary raw tiles after a successful merge to save disk space. The "
                      "classified tiles and merged results are kept.", "off"),
    "jobs": ("How many tiles are processed at once.", "automatic: CPU cores, free memory and data size"),
    "skip_existing": ("Skip steps that are already complete.", "off (FAST-GC asks when it finds earlier results)"),
    "overwrite": ("Recompute outputs that already exist.", "off"),
    "sampling": ("How the plots are chosen: imported = your own polygons, random = random plots, "
                 "continuous = a regular lattice over the survey.", "imported"),
    "plot_file": ("Your plot polygons (SHP, GPKG, GeoJSON, KML/KMZ or CSV of centres). Required for 'imported'.",
                  "-"),
    "plots": ("How many random plots to draw (random layout).", "30"),
    "shape": ("Shape of each plot.", "hexagon"),
    "radius": ("Plot radius (m).", "15 m"),
    "plot_buffer": ("Extra margin clipped around each plot so edge points keep their neighbours.", "5 m"),
    "plot_width_m": ("Width of a lattice cell (m), continuous layout.", "30 m"),
    "plot_height_m": ("Height of a lattice cell (m), continuous layout.", "30 m"),
    "plot_overlap_m": ("Overlap between neighbouring lattice cells (m).", "5 m"),
    "plot_seed": ("Seed of the random draw, so the same plots can be reproduced.", "42"),
    "plot_rotation_deg": ("Rotate the lattice (degrees).", "0"),
    "source_crs": ("Coordinate system to use when the LAS/LAZ has none stored (FAST-GIS stops and tells you), "
                   "or for CSV plot centres, e.g. EPSG:32650.", "taken from the file"),
    "layer": ("Layer name inside a GeoPackage of plot polygons.", "first layer"),
    "chunk_size": ("Points read at a time while clipping (memory vs speed).", "500 000"),
}

PRODUCT_HELP = {
    "FAST_GC": ("Ground classification", "The point cloud with ground points classified (class 2), merged from "
                "all tiles. Always produced."),
    "FAST_DEM": ("Digital elevation model", "Raster of the bare-earth surface from the ground points."),
    "FAST_DSM": ("Digital surface model", "Raster of the top surface (canopy, buildings)."),
    "FAST_NORMALIZED": ("Normalised point cloud", "Points with height above ground instead of elevation."),
    "FAST_CHM": ("Canopy height model", "Raster of vegetation height above ground, one folder per method."),
}

TOOL_HELP = {
    "ground": {
        "summary": "Classifies ground points in airborne (ALS), UAV (ULS) or terrestrial (TLS) LiDAR and merges "
                   "the result. This is the main tool; the other tools build on its output.",
        "steps": ["Pick a LAS/LAZ file, or a folder of files, and an output folder.",
                  "Choose the sensor (ALS, ULS, TLS), tile size and buffer.",
                  "Optionally tick extra products (DEM, DSM, normalised cloud, CHM).",
                  "Press Run. Progress and finished products appear at the bottom and in the console."],
        "outputs": "<output>/<SENSOR>_tiles/Merged_<SENSOR>/ holds the merged ground cloud and rasters; per-tile "
                   "results are in Processed_<SENSOR>/. A folder of separate study areas is processed file by "
                   "file into <output>/<file name>/.",
        "tips": ["Run it again later with more products ticked: ground classification is not repeated.",
                 "If an earlier run is found you are asked whether to skip what exists or overwrite.",
                 "Workers are chosen automatically from your CPU and free memory."],
    },
    "gis": {
        "summary": "FAST-GIS: clips plots out of a survey first, then runs ground classification and the products "
                   "you tick on each plot.",
        "steps": ["Pick the survey LAS/LAZ file or folder and an output folder.",
                  "Choose the plot layout. 'imported' clips your own polygons: select the plot file.",
                  "Optionally tick extra products (DEM, DSM, normalised cloud, CHM).",
                  "Press Run: plots are clipped, then each plot is processed."],
        "outputs": "<output>/FAST-GIS/<SENSOR>_plots/ holds one Plot_* folder per plot and the FAST_* product "
                   "folders.",
        "tips": ["Plot polygons must be in (or convertible to) the survey's projected, metre-based coordinate "
                 "system.", "Running again reuses the clipped plots and adds only what is missing."],
    },
    "terrain": {
        "summary": "Terrain and hydrology layers (slope, aspect, curvature, TPI, flow, streams, basins...) from the "
                   "DEM of the previous ground-classification run.",
        "steps": ["Run 'Ground classification' first.", "Leave 'Previous run' empty to use the latest one.",
                  "Tick the terrain products you need and press Run."],
        "outputs": "Rasters and vectors in the previous run's Merged_<SENSOR>/ folder.",
        "tips": ["The DEM is created automatically if it is missing."],
    },
    "structure": {
        "summary": "Forest structure metrics (canopy cover, height statistics, FHD, VCI, point density) per grid cell "
                   "from the height-normalised points.",
        "steps": ["Run 'Ground classification' first.", "Choose the metrics and cell size, then press Run."],
        "outputs": "One raster per tile and metric in the previous run's Processed_<SENSOR>/FAST_STRUCTURE/ "
                   "(FAST-GC does not merge these).",
        "tips": ["Needs the normalised cloud; it is created automatically."],
    },
    "trees": {
        "summary": "Individual tree tops and crowns detected on a canopy height model of the previous run.",
        "steps": ["Run 'Ground classification' with FAST_CHM ticked.", "Choose the detection method and press Run."],
        "outputs": "Per-tile GeoJSON in the previous run's Processed_<SENSOR>/FAST_ITD/.",
        "tips": ["Detection quality depends on the CHM resolution and method."],
    },
}


def task_prereq(task_id: str) -> str:
    """One line on what has to exist before this tool can run -- the toolbar/menu surface this as a tooltip,
    and the quick guide repeats it next to each tool's summary, so someone who has only read the paper can tell
    at a glance whether a tool is a starting point or needs another tool's output first."""
    t = task_by_id(task_id)
    if not t.linked:
        return "Needs: a LAS/LAZ file or folder."
    extra = " with 'FAST_CHM' ticked" if task_id == "trees" else ""
    return (f"Needs: a previous 'Ground classification' run{extra} (leave 'Previous run' empty to use the "
            "latest one -- the DEM/normalised cloud it needs is created automatically if missing).")


def quick_guide_html() -> str:
    """One self-contained page covering every tool in one line each: what it does and what it needs first --
    a fast on-screen overview for someone who knows the FAST-GC paper's concepts but wants the concrete
    prerequisites and outputs of each tool before opening it. Each tool's own Help (opened from its dialog, or
    via help_html/open_help) goes into the full parameter reference; this page is the map of how they fit
    together."""
    def _row(t):
        h = TOOL_HELP.get(t.id, {"summary": t.description, "outputs": ""})
        out = f"<p class='small'>Produces: {_e(h['outputs'])}</p>" if h.get("outputs") else ""
        return f"""<div class="tool"><h2 id="{_e(t.id)}">{_e(t.label)}</h2>
<p>{_e(h['summary'])}</p>
<p class="small"><b>{_e(task_prereq(t.id))}</b></p>{out}</div>"""
    toc = "".join(f'<li><a href="#{_e(t.id)}">{_e(t.label)}</a></li>' for t in TASKS)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>FAST-GC · Quick guide</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;color:#14306e;max-width:820px;margin:16px auto;padding:0 16px;
font-size:15px;line-height:1.5}}h1{{font-size:22px;margin-bottom:4px}}h2{{font-size:17px;margin:0 0 4px}}
.tool{{border-top:1px solid #c9d3ea;padding:12px 0}}.small{{color:#51608a;font-size:13px}}
a{{color:#1b4fb3}}ul{{columns:2}}</style></head><body>
<h1>FAST-GC quick guide</h1>
<p>What each tool does and needs before you run it, in one line -- open a tool's own <b>Help</b> button for the
full parameter reference.</p>
<ul>{toc}</ul>
{''.join(_row(t) for t in TASKS)}
<h2 style="border-top:1px solid #c9d3ea;padding-top:12px">Learn more</h2>
<p>Project, products and algorithm details: <a href="{_e(book_url())}">FAST-GC documentation</a> ·
<a href="{PAPER_URL}">FAST-GC paper</a></p>
<p class="small">Please cite: {_e(CITATION)}</p></body></html>"""


def book_url() -> str:
    return settings.get("book_url", "") or REPO_URL


def _e(s) -> str:
    return html.escape(str(s))


def help_html(task_id: str) -> str:
    t = task_by_id(task_id)
    h = TOOL_HELP.get(task_id, {"summary": t.description, "steps": [], "outputs": "", "tips": []})
    rows_main, rows_adv = [], []
    for p in params_for_task(t):
        what, default = PARAM_HELP.get(p.name, (p.help or p.label, "engine default" if p.default is None
                                                else str(p.default)))
        row = f"<tr><td><b>{_e(p.label)}</b></td><td>{_e(what)}</td><td>{_e(default)}</td></tr>"
        (rows_adv if p.advanced else rows_main).append(row)
    head = "<tr><th>Parameter</th><th>What it does</th><th>Default</th></tr>"
    prods = ""
    if t.product_choices or t.products:
        items = [f"<li><b>{_e(PRODUCT_HELP[k][0])}</b> ({_e(k)}): {_e(PRODUCT_HELP[k][1])}</li>"
                 for k in (("FAST_GC",) + tuple(t.product_choices)) if k in PRODUCT_HELP]
        prods = "<h2>Products</h2><ul>" + "".join(items) + "</ul>"
    notes = ""
    if task_id in ("ground",):
        notes = "<h2>Tile size and buffer by sensor</h2><ul>" + "".join(
            f"<li><b>{s}</b>: {_e(v)}</li>" for s, v in TILE_NOTES.items()) + \
            "<li>Slow computer? Try 60 m tiles (ALS/ULS) or 30 m (TLS).</li></ul>"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>FAST-GC · {_e(t.label)}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;color:#14306e;max-width:860px;margin:24px auto;padding:0 16px;
font-size:15px;line-height:1.5}}h1{{font-size:24px;margin-bottom:4px}}h2{{font-size:17px;margin-top:24px;
border-bottom:1px solid #c9d3ea}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #c9d3ea;
padding:5px 8px;vertical-align:top;text-align:left}}th{{background:#eaf0fb}}.small{{color:#51608a;font-size:13px}}
a{{color:#1b4fb3}}</style></head><body>
<h1>{_e(t.label)}</h1><p>{_e(h['summary'])}</p>
<h2>How to use</h2><ol>{''.join(f'<li>{_e(s)}</li>' for s in h['steps'])}</ol>
<h2>Parameters</h2><table>{head}{''.join(rows_main)}</table>
{('<h2>Advanced parameters</h2><table>' + head + ''.join(rows_adv) + '</table>') if rows_adv else ''}
{prods}{notes}
<h2>Results</h2><p>{_e(h['outputs'])}</p>
<h2>Tips</h2><ul>{''.join(f'<li>{_e(s)}</li>' for s in h['tips'])}</ul>
<h2>Learn more</h2><p>Project, products and algorithm details: <a href="{_e(book_url())}">FAST-GC documentation</a> ·
<a href="{PAPER_URL}">FAST-GC paper</a></p>
<p class="small">Please cite: {_e(CITATION)}</p></body></html>"""


def help_path(task_id: str) -> Path:
    d = Path(tempfile.gettempdir()) / "fastgc-gis-help"
    d.mkdir(exist_ok=True)
    p = d / f"{task_id}.html"
    p.write_text(help_html(task_id), encoding="utf-8")
    return p


def open_help(task_id: str) -> None:
    import webbrowser
    webbrowser.open(help_path(task_id).as_uri())
