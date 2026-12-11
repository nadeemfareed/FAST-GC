"""Single source of truth for FAST-GC options.

Every front end (QGIS Processing algorithms, the shared Qt dialog used by
CloudCompare and QGIS, the CLI command builder) is generated from PARAMS/TASKS.
Mirrors ``fastgc --help`` for fastgc 0.2.x. Options not listed here can still
be passed through the "extra arguments" field.
"""
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

SENSORS = ("ALS", "ULS", "TLS")

# kinds: file (a path with a Browse button) | choice | multichoice | float | int | bool | tristate | str | floatlist | strlist
@dataclass(frozen=True)
class Param:
    name: str                       # CLI name without leading dashes (underscore form)
    label: str
    kind: str
    section: str
    default: Any = None             # None => omit flag, let fastgc use its own default
    choices: Tuple[str, ...] = ()
    help: str = ""
    advanced: bool = False
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    # tristate only: (on_flag, off_flag) names
    flags: Tuple[str, str] = ("", "")

    @property
    def flag(self) -> str:
        return "--" + self.name


_PRODUCTS = ("FAST_GC", "FAST_DEM", "FAST_NORMALIZED", "FAST_DSM", "FAST_CHM",
             "FAST_TERRAIN", "FAST_CHANGE", "FAST_ITD", "FAST_STRUCTURE", "FAST_TREECLOUDS", "FAST_TREEWAVE", "FAST_TREEPLOTS", "FAST_CDM")
_CHM = ("p2r", "p99", "tin", "pitfree", "adaptive_pitfree", "csf_chm", "spikefree",
        "percentile", "percentile_top", "percentile_band")
_TERRAIN = (
    "slope_degrees", "slope_percent", "aspect", "hillshade", "curvature", "mean_curvature",
    "gaussian_curvature", "profile_curvature", "planform_curvature", "tangential_curvature",
    "tpi", "multiscale_tpi", "positive_openness", "negative_openness", "tri", "roughness",
    "local_relief", "twi", "topographic_wetness_index", "dtw", "tci", "conditioned_dem",
    "depression_depth", "d8_flow_direction", "d8_flow_accumulation", "d8_contributing_area",
    "d8_specific_catchment_area", "d8_downslope_flow_length", "d8_longest_upslope_flow_length",
    "mfd_flow_accumulation", "mfd_contributing_area", "mfd_specific_catchment_area",
    "stream_mask", "stream_link_id", "strahler_stream_order", "basin_id", "subcatchment_id",
    "watershed_boundary", "stream_power_index", "contributing_area_ls_factor", "rusle_s_factor",
)
_STRUCT = ("canopy_cover", "z_mean", "z_max", "z_sd", "FHD", "VCI", "n_points")

S_WAVE = "Tree segmentation (waveform)"
S_IO, S_ENGINE, S_RASTER, S_CHM, S_TERRAIN, S_STRUCT, S_ITD, S_TC, S_CHANGE, S_TILE = (
    "Input / output", "Performance", "DEM / DSM", "Canopy height model", "Terrain & hydrology",
    "Forest structure", "Individual trees", "Tree point clouds", "Change detection", "Tiling")

# Short instructions shown at the top of a tab
SECTION_NOTES = {
    S_ENGINE: "Workers = how many tiles are processed at the same time. Leave empty: FAST-GC picks the number "
              "from your CPU cores, free memory and data size (shown in the console).",
}

P = Param
PARAMS: List[Param] = [
    # --- general -----------------------------------------------------------
    P("sensor_mode", "Sensor mode", "choice", S_IO, "ALS", SENSORS,
      "ALS airborne, ULS UAV, TLS terrestrial."),
    P("workflow", "Workflow", "choice", S_IO, None,
      ("run", "plots-run", "tile-only", "tile-run", "tile-run-merge", "merge", "derive-only"),
      "Leave on default for a single file; use tile-run-merge for large areas.", advanced=True),
    P("products", "Products", "multichoice", S_IO, ("FAST_GC",), ("all",) + _PRODUCTS,
      "Products to write."),
    P("recursive", "Scan folders recursively", "bool", S_IO, False),
    P("skip_existing", "Skip existing results", "bool", S_IO, False, advanced=True),
    P("overwrite", "Overwrite existing outputs", "bool", S_IO, False, advanced=True),
    P("jobs", "Parallel workers (empty = automatic)", "int", S_ENGINE, None, minimum=-64, maximum=256,
      help="Empty/0: automatic. 1 is sequential."),
    P("joblib_backend", "Parallel backend", "choice", S_ENGINE, None,
      ("loky", "multiprocessing", "sequential", "threading"), advanced=True),
    P("joblib_batch_size", "Batch size ('auto' or integer)", "str", S_ENGINE, None, advanced=True),
    P("joblib_pre_dispatch", "Pre-dispatch", "str", S_ENGINE, None, advanced=True),
    # --- rasters -----------------------------------------------------------
    P("grid_res", "Grid resolution (map units)", "float", S_RASTER, None, minimum=0.001,
      maximum=1000, help="fastgc default 0.5."),
    P("dem_method", "DEM method", "choice", S_RASTER, None, ("min", "max", "mean", "nearest", "idw")),
    P("dsm_method", "DSM method", "choice", S_RASTER, None,
      ("min", "max", "mean", "nearest", "idw", "spikefree")),
    # --- CHM ---------------------------------------------------------------
    P("chm_method", "CHM method (primary)", "choice", S_CHM, None, _CHM, advanced=True),
    P("chm_methods", "CHM methods", "multichoice", S_CHM, ("p2r",),
      ("p2r", "p99", "tin", "pitfree", "adaptive_pitfree", "csf_chm", "spikefree"),
      "Tick every CHM method to generate. Percentile selector families: use the extra-arguments field."),
    P("chm_surface_method", "Surface method (selector families)", "choice", S_CHM, None,
      ("p2r", "p99", "tin", "pitfree", "adaptive_pitfree", "csf_chm"), advanced=True),
    P("chm_smooth_method", "Smoothing", "choice", S_CHM, None, ("none", "median", "gaussian")),
    P("chm_percentile", "Percentile", "float", S_CHM, None, minimum=0, maximum=100, advanced=True),
    P("chm_percentile_low", "Percentile (low)", "float", S_CHM, None, minimum=0, maximum=100, advanced=True),
    P("chm_percentile_high", "Percentile (high)", "float", S_CHM, None, minimum=0, maximum=100, advanced=True),
    P("chm_pitfree_thresholds", "Pit-free thresholds", "floatlist", S_CHM, None, advanced=True),
    P("chm_first_returns", "First returns", "tristate", S_CHM, None,
      flags=("chm_use_first_returns", "chm_no_first_returns"), advanced=True),
    P("chm_spikefree_freeze_distance", "Spikefree freeze distance", "float", S_CHM, None, advanced=True),
    P("chm_spikefree_insertion_buffer", "Spikefree insertion buffer", "float", S_CHM, None, advanced=True),
    P("chm_median_size", "Median kernel size (0 = off)", "int", S_CHM, None, minimum=0, maximum=99, advanced=True),
    P("chm_gaussian_sigma", "Gaussian sigma", "float", S_CHM, None, minimum=0, advanced=True),
    P("chm_min_height", "Minimum CHM height", "float", S_CHM, None, advanced=True),
    P("chm_fill_ground_voids", "Fill ground voids with zero", "tristate", S_CHM, None,
      flags=("chm_fill_ground_voids_zero", "chm_no_fill_ground_voids_zero"), advanced=True),
    P("chm_void_ground_threshold", "Void ground threshold", "float", S_CHM, None, advanced=True),
    # --- terrain -----------------------------------------------------------
    P("terrain_products", "Terrain products", "multichoice", S_TERRAIN, None, ("all",) + _TERRAIN,
      "Used when FAST_TERRAIN is requested."),
    P("terrain_output", "Terrain output", "choice", S_TERRAIN, None, ("raster", "vector", "both")),
    P("stream_threshold_area_m2", "Stream threshold area (m²)", "float", S_TERRAIN, None, minimum=0),
    P("stream_min_order", "Minimum Strahler order exported", "int", S_TERRAIN, None, minimum=1),
    P("hillshade_azimuth", "Hillshade azimuth (°)", "float", S_TERRAIN, None, minimum=0, maximum=360, advanced=True),
    P("hillshade_altitude", "Hillshade altitude (°)", "float", S_TERRAIN, None, minimum=0, maximum=90, advanced=True),
    P("hillshade_z_factor", "Hillshade z-factor", "float", S_TERRAIN, None, minimum=0, advanced=True),
    P("tpi_radius", "TPI radius (cells)", "int", S_TERRAIN, None, minimum=1, advanced=True),
    P("multiscale_tpi_radii_m", "Multiscale TPI radii (m)", "floatlist", S_TERRAIN, None, advanced=True),
    P("openness_radii_m", "Openness radii (m)", "floatlist", S_TERRAIN, None, advanced=True),
    P("twi_eps", "TWI epsilon", "float", S_TERRAIN, None, advanced=True),
    P("dtw_max_distance", "DTW max distance", "float", S_TERRAIN, None, advanced=True),
    # --- structure ---------------------------------------------------------
    P("structure_products", "Structure metrics", "multichoice", S_STRUCT, None, ("all",) + _STRUCT),
    P("structure_res", "Structure grid resolution", "float", S_STRUCT, None, minimum=0.001),
    P("structure_min_h", "Minimum vegetation height", "float", S_STRUCT, None),
    P("structure_bin_size", "Vertical bin size (FHD/VCI)", "float", S_STRUCT, None, advanced=True),
    P("canopy_thr", "Canopy cover height threshold", "float", S_STRUCT, None, advanced=True),
    P("structure_na_fill", "NA fill", "choice", S_STRUCT, None, ("none", "3x3_mean"), advanced=True),
    # --- ITD ---------------------------------------------------------------
    P("wave_min_height", "Minimum vegetation height (m)", "float", S_WAVE, 1.0, minimum=0.0, maximum=50.0,
      help="Points lower than this are ignored."),
    P("wave_prominence", "Minimum crown prominence (m)", "float", S_WAVE, 0.0, minimum=0.0, maximum=20.0,
      help="How much a tree top must rise above the valley to the next tree. 0 = automatic from the point density "
           "(recommended; tested on ALS, ULS and TLS benchmarks). Lower = more, smaller trees.",
      advanced=True),
    P("wave_understory", "Also find understory trees", "bool", S_WAVE, False,
      help="Adds a second pass for trees below the canopy. It finds more suppressed trees but also splits some large "
           "crowns (benchmarks: better recall, lower precision), so it is off by default.", advanced=True),
    P("wave_method", "Tree detection model", "choice", S_WAVE, "wave", ("wave", "gaussian"),
      help="wave: transect waves. gaussian: one local Gaussian per tree, number of trees chosen by the data (BIC), "
           "crowns grown within each Gaussian's extent.", advanced=True),
    P("wave_tile_m", "Processing tile (m)", "float", S_WAVE, 60.0, minimum=20.0, maximum=500.0, advanced=True),
    P("itd_method", "Tree detection method", "choice", S_ITD, None,
      ("lmf", "watershed", "adaptive_watershed", "yun2021", "dalponte2016", "li2012", "csp")),
    P("itd_source_chm", "Source CHM variant folder", "str", S_ITD, None, help="e.g. pitfree"),
    P("itd_min_height", "Minimum tree height", "float", S_ITD, None),
    P("itd_crown_window_m", "Crown window (m)", "float", S_ITD, None, advanced=True),
    P("itd_min_peak_separation_m", "Min peak separation (m)", "float", S_ITD, None, advanced=True),
    P("itd_angle_threshold_deg", "Valley angle threshold (°)", "float", S_ITD, None, advanced=True),
    P("itd_screen_max_pair_distance_m", "Screening max pair distance (m)", "float", S_ITD, None, advanced=True),
    P("itd_banded_neighborhood_px", "Banded neighbourhood (px)", "int", S_ITD, None, advanced=True),
    P("itd_min_crown_area_m2", "Min crown area (m²)", "float", S_ITD, None, advanced=True),
    # --- tree clouds -------------------------------------------------------
    P("treeclouds_las_source", "Point cloud source", "choice", S_TC, None, ("FAST_NORMALIZED", "FAST_GC")),
    P("treeclouds_min_height", "Minimum point height", "float", S_TC, None),
    P("treeclouds_write_individual", "Write individual tree files", "tristate", S_TC, None,
      flags=("treeclouds_write_individual", "treeclouds_no_write_individual")),
    # --- change ------------------------------------------------------------
    P("change_input_type", "Source raster family", "choice", S_CHANGE, None,
      ("FAST_DEM", "FAST_DSM", "FAST_CHM", "FAST_TERRAIN")),
    P("change_mode", "Mode", "choice", S_CHANGE, None, ("pairwise", "sequential", "baseline")),
    P("change_threshold", "Gain/loss threshold", "float", S_CHANGE, None),
    P("change_baseline_index", "Baseline index", "int", S_CHANGE, None, minimum=0, advanced=True),
    P("change_source_subdir", "Source subfolder", "str", S_CHANGE, None, advanced=True),
    P("change_sigma1", "Uncertainty σ1", "float", S_CHANGE, None, advanced=True),
    P("change_sigma2", "Uncertainty σ2", "float", S_CHANGE, None, advanced=True),
    P("change_lod_mode", "LOD mode", "choice", S_CHANGE, None, ("threshold_only", "rss", "max"), advanced=True),
    # --- tiling ------------------------------------------------------------
    P("tile_size_m", "Tile size (m)", "float", S_TILE, None, minimum=1),
    P("buffer_m", "Tile buffer (m)", "float", S_TILE, None, minimum=0),
    P("small_tile_merge_frac", "Small-tile merge fraction", "float", S_TILE, None, minimum=0, maximum=1, advanced=True),
    P("use_existing_tiles", "Input is already tiled", "bool", S_TILE, False, advanced=True),
    P("cleanup_tiles", "Remove tile workspace after merge", "bool", S_TILE, False, advanced=True),
    P("overwrite_tiles", "Rebuild tiles", "bool", S_TILE, False, advanced=True),
]

# --- FAST-GIS: sampling / clipping of plots (the `fastgc gis` sub-command; separate from PARAMS) -------------
S_PLOTS = "Plots"
GIS_PARAMS: List[Param] = [
    P("sampling", "Plot layout", "choice", S_PLOTS, "imported", ("imported", "random", "continuous"),
      "imported: clip your own plot polygons; random: random plots; continuous: a plot lattice over the area."),
    P("plot_file", "Plot polygons file (imported)", "file", S_PLOTS, None,
      help="KML/KMZ/SHP/GPKG/GeoJSON/CSV with the plot polygons (layout 'imported' only)."),
    P("plots", "Number of plots", "int", S_PLOTS, 30, minimum=1, maximum=100000, help="random layout only."),
    P("shape", "Plot shape", "choice", S_PLOTS, "hexagon", ("circle", "hexagon", "square", "rectangle", "ellipse")),
    P("radius", "Plot radius (m)", "float", S_PLOTS, 15.0, minimum=0.1, maximum=10000),
    P("plot_buffer", "Plot buffer (m)", "float", S_PLOTS, 5.0, minimum=0, maximum=1000,
      help="Extra margin clipped around each plot so edge points keep their neighbours."),
    P("plot_width_m", "Lattice cell width (m)", "float", S_PLOTS, 30.0, minimum=0.1, help="continuous layout only."),
    P("plot_height_m", "Lattice cell height (m)", "float", S_PLOTS, 30.0, minimum=0.1, help="continuous layout only."),
    P("plot_overlap_m", "Lattice overlap (m)", "float", S_PLOTS, 5.0, minimum=0, help="continuous layout only."),
    P("plot_seed", "Random seed", "int", S_PLOTS, 42, advanced=True),
    P("plot_rotation_deg", "Lattice rotation (deg)", "float", S_PLOTS, 0.0, advanced=True),
    P("source_crs", "Source CRS (empty = file's own, or local metres)", "str", S_PLOTS, None,
      help="Leave empty normally. If the LAS/LAZ has no coordinate system, its local X/Y/Z are used as metres. Enter a code for CSV plot centres, "
           "e.g. EPSG:32650."),
    P("layer", "Vector layer (GPKG)", "str", S_PLOTS, None, advanced=True),
    P("chunk_size", "Read chunk (points)", "int", S_PLOTS, 500000, advanced=True, minimum=1000),
]
# GIS parameter name -> `fastgc gis` flag
GIS_FLAG = {"plot_buffer": "buffer", "plot_seed": "seed", "plot_width_m": "width_m", "plot_height_m": "height_m",
            "plot_overlap_m": "overlap_m", "plot_rotation_deg": "rotation_deg"}
_BY_NAME = {p.name: p for p in PARAMS}
_BY_NAME.update({p.name: p for p in GIS_PARAMS})


def param_by_name(name: str) -> Param:
    return _BY_NAME[name]


# Parameters that only matter when an additional product is ticked (others are not passed to fastgc)
PRODUCT_PARAMS = {
    "FAST_DEM": ("dem_method",),
    "FAST_DSM": ("dsm_method",),
    "FAST_CHM": ("chm_methods", "chm_smooth_method", "chm_min_height"),
    "FAST_TREEWAVE": ("wave_min_height", "wave_prominence", "wave_understory", "wave_method", "wave_tile_m"),
    "FAST_TREECLOUDS": ("wave_min_height", "wave_prominence", "wave_understory", "wave_method", "wave_tile_m"),
    "FAST_TREEPLOTS": ("wave_min_height", "wave_prominence", "wave_understory", "wave_method", "wave_tile_m"),
    "FAST_CDM": ("wave_min_height", "wave_prominence", "wave_understory", "wave_method", "wave_tile_m", "grid_res"),
}
RASTER_PRODUCTS = ("FAST_DEM", "FAST_DSM", "FAST_NORMALIZED", "FAST_CHM", "FAST_CDM")

# Notes shown under "Tile size" / "Buffer". EDIT HERE to add or change recommendations per sensor.
TILE_NOTES = {
    "ALS": "Recommended (ALS): 50 × 50 m tiles, 3 m buffer.",
    "ULS": "Recommended (ULS): 50 × 50 m tiles, 3 m buffer.",
    "TLS": "Default (TLS): a single plot is processed as one file, no tiling. A large merged area: 30 × 30 m "
           "tiles, 2 m buffer.",
}
# (tile size m, buffer m) used when the fields are left empty
SENSOR_DEFAULTS = {"ALS": (50.0, 3.0), "ULS": (50.0, 3.0), "TLS": (30.0, 2.0)}
TLS_SINGLE_TILE_MAX_M = 60.0       # a TLS cloud no larger than this (both sides) is processed as one tile

TILE_NOTE_LOWRES = {"ALS": "Slow computer? Try 60 m tiles.", "ULS": "Slow computer? Try 60 m tiles.",
                    "TLS": "Slow computer? Try 30 m tiles."}
TILE_NOTE_GENERAL = "Buffer = extra margin around each tile so edge points keep their neighbours."

G_GIS = "FAST-GIS · plots"
G_GROUND, G_PRODUCTS, G_SETUP = "1 · Ground classification", "2 · Products from classified ground", "Setup"

_ENGINE = ("jobs", "skip_existing", "overwrite")
_CHM_NAMES = tuple(p.name for p in PARAMS if p.section == S_CHM)
_TERRAIN_NAMES = tuple(p.name for p in PARAMS if p.section == S_TERRAIN)
_STRUCT_NAMES = tuple(p.name for p in PARAMS if p.section == S_STRUCT)
_ITD_NAMES = tuple(p.name for p in PARAMS if p.section == S_ITD)


@dataclass(frozen=True)
class Task:
    """One user-facing tool.

    Ground classification is the main stage: it tiles the input, classifies ground and merges
    (``tile-run-merge``). Every other task is a *linked* stage that attaches to the workspace of a
    previous ground-classification run and derives products from the classified ground points
    (``derive-only`` then, where fastgc supports it, ``merge``).
    """
    id: str
    label: str
    description: str
    group: str
    params: Tuple[str, ...]                    # parameters shown to the user, in order
    # fastgc --workflow values run in sequence; an entry may be (workflow, products) when that step
    # needs different products than the task's own (e.g. a normalised cloud before the CHM)
    steps: tuple
    products: Tuple[str, ...] = ()             # fixed products ((): user chooses from product_choices)
    product_choices: Tuple[str, ...] = ()
    linked: bool = False                       # attaches to a previous ground-classification run
    gis: bool = False                          # FAST-GIS: clip plots first (`fastgc gis`), then `plots-run`
    single: bool = False                       # one file, no tiling (`--workflow run`); CloudCompare front end


_GROUND_EXTRA = ("grid_res", "dem_method", "dsm_method", "chm_methods", "chm_smooth_method", "chm_min_height",
                 "wave_min_height", "wave_prominence", "wave_understory", "wave_method", "wave_tile_m")
_GROUND_ADV = ("small_tile_merge_frac", "use_existing_tiles", "overwrite_tiles", "cleanup_tiles")

TASKS: List[Task] = [
    Task("ground", "Ground classification",
         "Pick a LAS/LAZ file or folder, the sensor, tile size and buffer. FAST-GC tiles, classifies ground and "
         "merges. Tick extra products to derive them too. Later tools find the results automatically.",
         G_GROUND,
         ("sensor_mode", "recursive", "tile_size_m", "buffer_m", "products") + _GROUND_EXTRA + _GROUND_ADV + _ENGINE,
         ("tile-run-merge",), products=("FAST_GC",),
         product_choices=("FAST_DEM", "FAST_DSM", "FAST_NORMALIZED", "FAST_CHM", "FAST_CDM", "FAST_TREECLOUDS", "FAST_TREEPLOTS")),
    Task("gis", "FAST-GIS: clip plots, then products",
         "Pick a LAS/LAZ file or folder and the plot layout. FAST-GIS clips the plots first, then classifies ground "
         "and derives the products you tick, per plot.",
         G_GIS,
         ("sensor_mode", "sampling", "plot_file", "plots", "shape", "radius", "plot_buffer", "plot_width_m",
          "plot_height_m", "plot_overlap_m", "products") + _GROUND_EXTRA +
         ("plot_seed", "plot_rotation_deg", "source_crs", "layer", "chunk_size", "jobs", "skip_existing", "overwrite"),
         ("plots-run",), products=("FAST_GC",),
         product_choices=("FAST_DEM", "FAST_DSM", "FAST_NORMALIZED", "FAST_CHM", "FAST_CDM", "FAST_TREECLOUDS", "FAST_TREEPLOTS"), gis=True),
    Task("terrain", "Terrain and hydrology", "Slope, aspect, curvature, TPI, openness, D8/MFD flow, streams, "
         "basins and related derivatives from the DEM of the previous ground-classification run (the DEM is "
         "created if missing).", G_PRODUCTS,
         ("grid_res",) + _TERRAIN_NAMES + _ENGINE,
         (("derive-only", ("FAST_DEM", "FAST_TERRAIN")), ("merge", ("FAST_TERRAIN",))),
         products=("FAST_TERRAIN",), linked=True),
    Task("structure", "Forest structure", "Canopy cover, height statistics, FHD, VCI and point density per grid "
         "cell from the height-normalised points of the previous run (written per tile; fastgc does not merge "
         "them).", G_PRODUCTS,
         _STRUCT_NAMES + _ENGINE, (("derive-only", ("FAST_DEM", "FAST_NORMALIZED", "FAST_STRUCTURE")),),
         products=("FAST_STRUCTURE",), linked=True),
    Task("treewave", "Tree segmentation (waveform, experimental)", "Segments the height-normalised point cloud of the "
         "previous run into individual trees (canopy and understory) with the waveform method and writes a point "
         "cloud with a tree_id per point plus a table of trees. Creates the normalised cloud first if missing. "
         "Tested on synthetic data only: check it against your own plots.", G_PRODUCTS,
         ("wave_min_height", "wave_prominence", "wave_understory", "wave_method", "wave_tile_m") + _ENGINE,
         (("derive-only", ("FAST_DEM", "FAST_NORMALIZED")), ("merge", ("FAST_NORMALIZED",))),
         products=("FAST_NORMALIZED",), linked=True),
    Task("trees", "Individual tree detection", "Treetops and crowns detected on a CHM of the previous run "
         "(select CHM in 'Ground classification' first).", G_PRODUCTS,
         _ITD_NAMES + _ENGINE, ("derive-only",), products=("FAST_ITD",), linked=True),
]
# CloudCompare only handles point clouds, so its tool is a single, untiled ground classification (kept out of TASKS:
# the QGIS front end does not offer it).
CC_TASK = Task("cc", "Ground classification",
               "Classifies ground in the selected cloud (or a LAS/LAZ file) without tiling and loads the "
               "ground-classified cloud back. Tick the height-normalised cloud and/or the tree clouds to get them too. Inputs larger than 60 m are tiled "
               "and merged automatically (60 m tiles, nothing to set); smaller ones run in one piece.",
               G_GROUND, ("sensor_mode", "products", "skip_existing", "overwrite"), ("run",), products=("FAST_GC",),
               product_choices=("FAST_NORMALIZED", "FAST_TREECLOUDS"), single=True)
_TASK = {t.id: t for t in TASKS}
_TASK[CC_TASK.id] = CC_TASK


def step_parts(step, task: "Task"):
    """(workflow, products) of one step."""
    return (step, task.products) if isinstance(step, str) else step


def task_by_id(tid: str) -> Task:
    return _TASK[tid]


def params_for_task(task: Task) -> List[Param]:
    """The task's parameters, in its own order (``products`` limited to the task's choices)."""
    from dataclasses import replace
    out = []
    for n in task.params:
        p = _BY_NAME[n]
        if n == "products":
            if not task.product_choices:
                continue
            p = replace(p, label=("Also write" if task.single else "Additional products (from the point cloud)")
                        if task.products else p.label,
                        choices=task.product_choices, default=() if task.products else task.product_choices)
        out.append(p)
    return out
