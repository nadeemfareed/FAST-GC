"""Run a Task: ordered fastgc invocations (tile-run-merge, or derive-only + merge on a linked run)."""
import os
from pathlib import Path
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import settings
from .command import build_command, build_gis_command, display_command, validate
from .outputs import (ProductOutput, discover_outputs, discover_plot_outputs, discover_single_outputs,
                      discover_treewave_outputs)
from .resources import suggest_workers
from .survey import file_boxes, group_regions, list_las, unique_names
from .state import PRODUCT_DEPS, Assessment, inspect as state_inspect
from .runner import Runner, RunResult
from .runs import RunInfo, last_run, remember_run, resolve_run
from .schema import (PRODUCT_PARAMS, RASTER_PRODUCTS, SENSOR_DEFAULTS, TLS_SINGLE_TILE_MAX_M, Task, step_parts)

NO_RUN = ("No previous FAST-GC run found. Run 'Ground classification' first, or select its output "
          "folder (or its <SENSOR>_tiles folder) as the previous run.")


@dataclass
class StageResult:
    result: RunResult
    run: Optional[RunInfo] = None
    outputs: List[ProductOutput] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.result.ok


def resolve_task_run(task: Task, values: Dict[str, Any]) -> Optional[RunInfo]:
    if not task.linked:
        return None
    return resolve_run(values.get("run_path")) or last_run()


def resolve_tiling(task: Task, values: Dict[str, Any]):
    """Fill empty tile size / buffer with the sensor's default. Returns (values, note).

    A TLS cloud no larger than 60 m on both sides (e.g. a clipped plot) is processed as a single tile, i.e.
    without tiling; larger TLS data use 30 m tiles with a 2 m buffer."""
    v = dict(values)
    if task.linked or task.gis or "tile_size_m" not in task.params or not v.get("sensor_mode"):
        return v, ""
    sensor = str(v["sensor_mode"]).upper()
    ts, bf = SENSOR_DEFAULTS.get(sensor, (None, None))
    note = ""
    if v.get("tile_size_m") in (None, ""):
        if sensor == "TLS" and v.get("in_path"):
            from .resources import dataset_stats
            st = None
            try:
                st = dataset_stats(str(v["in_path"]), bool(v.get("recursive")), want_extent=True)
            except Exception:  # nosec B110 -- stats are an optimization hint only; falling back to the safe default tiling is fine
                pass
            if st and st[3] <= TLS_SINGLE_TILE_MAX_M and st[4] <= TLS_SINGLE_TILE_MAX_M and st[2] == 1:
                import math
                v["tile_size_m"] = float(math.ceil(max(st[3], st[4])) + 2)
                if v.get("buffer_m") in (None, ""):
                    v["buffer_m"] = 0.0
                return v, "Small TLS cloud (%.0f × %.0f m): processed as a single tile, no tiling." % (st[3], st[4])
        if ts:
            v["tile_size_m"] = ts
            note = f"Tile size {ts:g} m ({sensor} default)."
    if v.get("buffer_m") in (None, "") and bf is not None:
        v["buffer_m"] = bf
        note = (note + f" Buffer {bf:g} m.").strip()
    return v, note


def assess_task(task: Task, values: Dict[str, Any]) -> Assessment:
    """State of the output folder for a ground task (fresh / partial / complete / changed)."""
    if task.linked or not values.get("out_dir") or not values.get("sensor_mode"):
        return Assessment()
    values, _ = resolve_tiling(task, values)
    if task.gis:
        return _assess_gis(values)
    return state_inspect(values["out_dir"], values["sensor_mode"], str(values.get("in_path") or ""),
                         values.get("tile_size_m"), values.get("buffer_m"))


def gis_paths(v: Dict[str, Any]):
    """(FAST-GIS root, <SENSOR>_plots collection) inside the output folder."""
    root = Path(str(v["out_dir"])) / "FAST-GIS"
    return root, root / f"{str(v['sensor_mode']).upper()}_plots"


def _assess_gis(v: Dict[str, Any]) -> Assessment:
    from .state import _covered
    root, coll = gis_paths(v)
    a = Assessment(workspace=coll)
    if not (coll / "plots_manifest.json").exists():
        return a
    plots = sorted(d for d in coll.iterdir() if d.is_dir() and not d.name.startswith("FAST_"))
    ids = [d.name for d in plots]
    a.n_tiles = a.n_raw = len(ids)
    a.n_done = _covered(ids, coll / "FAST_GC")
    a.merged = True                                  # per-plot products are not merged
    for prod in PRODUCT_DEPS:
        if prod == "FAST_CHM":
            cd = coll / "FAST_CHM"
            if cd.is_dir():
                for sub in sorted(x for x in cd.iterdir() if x.is_dir()):
                    a.chm[sub.name] = _covered(ids, sub)
            a.products[prod] = (max(a.chm.values(), default=0), len(ids))
        else:
            a.products[prod] = (_covered(ids, coll / prod), len(ids))
    a.verdict = "complete" if a.n_tiles and a.n_done >= a.n_tiles else "partial"
    return a


def _tiling_conflict(task: Task, v: Dict[str, Any]):
    a = assess_task(task, v)
    return a.reason if a.verdict == "changed" else None


def _set_aside_old_tiling(v: Dict[str, Any]) -> str:
    """Move the old Processed_/Merged_ folders out of the way so new tiles never mix with old results."""
    ws = Path(str(v["out_dir"])) / f"{str(v['sensor_mode']).upper()}_tiles"
    sensor = str(v["sensor_mode"]).upper()
    moved = []
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for name in (f"Processed_{sensor}", f"Merged_{sensor}"):
        d = ws / name
        if d.exists():
            dest = ws / f"_previous_{stamp}"
            dest.mkdir(exist_ok=True)
            d.rename(dest / name)
            moved.append(name)
    return f"_previous_{stamp}" if moved else ""


def _las_files(folder: Path, recursive: bool, limit: int = 1):
    it = folder.rglob("*") if recursive else folder.glob("*")
    out = []
    for f in it:
        if f.suffix.lower() in (".las", ".laz"):
            out.append(f)
            if len(out) >= limit:
                break
    return out


def _check_input(task: Task, v: Dict[str, Any]) -> None:
    """A folder with LAS/LAZ only in sub-folders is scanned recursively; an empty one is reported up front."""
    if task.linked or not v.get("in_path"):
        return
    p = Path(str(v["in_path"]))
    if task.gis:
        if p.is_dir() and not _las_files(p, False):
            raise ValueError(f"No LAS/LAZ files directly in: {p}. Select the folder that contains them.")
        return
    if p.is_dir() and not _las_files(p, bool(v.get("recursive"))):
        if not v.get("recursive") and _las_files(p, True):
            v["recursive"] = True                 # data live in sub-folders: scan them (reported in the console)
        else:
            raise ValueError(f"No LAS/LAZ files found in: {p}")


def plan(task: Task, values: Dict[str, Any], engine: str) -> List[List[str]]:
    """The argv list for each step. Raises ValueError for invalid input.

    FAST_TREEWAVE is not an engine product: it is dropped from the engine's product list (which gets the normalised
    cloud instead) and the waveform segmentation runs afterwards on the normalised, ground-free points."""
    v = dict(values)
    prods = list(v.get("products") or [])
    plots = "FAST_TREEPLOTS" in prods and not task.single
    cdm = "FAST_CDM" in prods and not task.single
    if not task.single and ({"FAST_TREECLOUDS", "FAST_TREEPLOTS", "FAST_CDM"} & set(prods)):   # all run the segmentation of the normalised cloud
        prods = [("FAST_TREEWAVE" if x in ("FAST_TREECLOUDS", "FAST_TREEPLOTS", "FAST_CDM") else x) for x in prods]
        prods = list(dict.fromkeys(prods))
        v["products"] = prods
    wave = "FAST_TREEWAVE" in prods and not task.linked and not task.single
    if not wave:
        return _plan_engine(task, v, engine)
    wv = {k: v.get(k) for k in ("wave_min_height", "wave_prominence", "wave_understory", "wave_method", "wave_tile_m")}
    v["products"] = [x for x in prods if x != "FAST_TREEWAVE"]
    if "FAST_NORMALIZED" not in v["products"] and "all" not in v["products"]:
        v["products"].append("FAST_NORMALIZED")
    cmds = _plan_engine(task, v, engine)
    run_dir = gis_paths(v)[1] if task.gis else v.get("out_dir")
    last = _treewave_segment_cmd(engine, dict(v, **wv), run_dir, plots=plots, cdm=cdm, cdm_res=v.get("grid_res"))
    return cmds + [last]


def _plan_engine(task: Task, values: Dict[str, Any], engine: str) -> List[List[str]]:
    v = dict(values)
    info = resolve_task_run(task, v)
    if task.linked:
        if info is None:
            raise ValueError(NO_RUN)
        v.update(in_path=str(info.workspace), out_dir=str(info.out_dir), sensor_mode=info.sensor)
    if not task.linked and not v.get("out_dir"):
        raise ValueError("Output folder is required.")
    _check_input(task, v)
    v, _ = resolve_tiling(task, v)
    errs = validate(v, task)
    if errs:
        raise ValueError("\n".join(errs))
    if task.product_choices:                 # drop options of products that were not ticked
        chosen = set(v.get("products") or [])
        for prod, names in PRODUCT_PARAMS.items():
            if prod not in chosen:
                for n in names:
                    v[n] = None
        if not chosen & set(RASTER_PRODUCTS):
            v["grid_res"] = None
    if task.id == "treewave":
        return _plan_treewave(task, v, engine)
    if task.gis:
        return _plan_gis(task, v, engine)
    if task.single:
        return _plan_single(task, v, engine)
    if "jobs" in task.params and not v.get("jobs") and v.get("in_path"):
        n, _why = suggest_workers(str(v["in_path"]), v.get("tile_size_m") or 0, v.get("buffer_m") or 0, bool(v.get("recursive")))
        if n:
            v["jobs"] = n                          # automatic parallelism from CPU, free RAM and data size
    cmds = []
    asm = assess_task(task, v)
    overwrite = v.get("existing_policy") == "overwrite"
    if asm.verdict == "changed" or (overwrite and asm.verdict != "fresh"):
        v["overwrite_tiles"] = True                # rebuild everything (old results are set aside, not deleted)
        v["overwrite"] = True
    elif asm.verdict == "partial":
        v["skip_existing"] = True                  # resume: only the missing / failed tiles are processed
        v["overwrite_tiles"] = asm.n_raw < asm.n_tiles
    elif asm.verdict == "complete":
        return _plan_downstream_only(task, v, asm, engine)
    for step in task.steps:
        wf, prods = step_parts(step, task)
        vv = dict(v, workflow=wf)
        if prods:
            extra = [x for x in (v.get("products") or []) if x in task.product_choices and x not in prods]
            vv["products"] = list(prods) + extra
        cmds.append(build_command([engine], vv))
    return cmds


LOCAL_CRS = "+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +units=m +type=crs"   # identity: local Cartesian metres


def _plan_gis(task: Task, v: Dict[str, Any], engine: str) -> List[List[str]]:
    """FAST-GIS: clip the plots (`fastgc gis`), then run ground classification + products on each plot."""
    if not v.get("out_dir"):
        raise ValueError("Output folder is required.")
    if v.get("sampling") == "imported" and not v.get("plot_file"):
        raise ValueError("A plot file is required for the 'imported' layout.")
    if not v.get("source_crs"):
        from .resources import has_crs
        src = Path(str(v["in_path"]))
        files = [src] if src.is_file() else list_las(src, False)[:50]
        bare = [f.name for f in files if has_crs(str(f)) is False]
        if bare:                                          # sensor-local coordinates: never fail, treat X/Y/Z as metres
            v["source_crs"] = LOCAL_CRS
    root, coll = gis_paths(v)
    overwrite = v.get("existing_policy") == "overwrite"
    clipped = (coll / "plots_manifest.json").exists()
    cmds: List[List[str]] = []
    if overwrite or not clipped:
        target = coll if v.get("sampling") == "imported" else root     # `fastgc gis` needs a target that does not exist yet
        cmds.append(build_gis_command([engine], v, str(target)))
    extra = [x for x in (v.get("products") or []) if x in task.product_choices]
    vv = {k: val for k, val in v.items() if k not in ("recursive",)}
    vv.update(workflow="plots-run", in_path=str(coll), out_dir=None, products=["FAST_GC"] + extra)
    if clipped and not overwrite:
        vv["skip_existing"] = True                    # plots already clipped: only add what is missing
    if overwrite:
        vv["overwrite"] = True
    cmds.append(build_command([engine], vv))
    return cmds


def _treewave_cmd(engine: str, v: Dict[str, Any], run_dir) -> List[str]:
    """Standalone-script fallback: runs ``treewave_product.py`` (bundled with the plugin) in the engine's own
    Python, as a subprocess, bypassing the engine's CLI entirely. This was the only option before fastgc 0.3.0
    formalised FAST_TREEWAVE as a real engine stage -- see ``_treewave_engine_cmd`` and ``_treewave_segment_cmd``."""
    from .environment import engine_python
    py = engine_python(engine)
    if not py:
        raise ValueError("The FAST-GC engine's Python was not found.")
    script = str(Path(__file__).with_name("treewave_product.py"))
    return [py, "-I", script, "--run", str(run_dir), "--sensor", str(v.get("sensor_mode") or ""),
            "--min_height", str(v.get("wave_min_height") or 1.0), "--prominence", str(v.get("wave_prominence") or 0.0),
            "--tile", str(v.get("wave_tile_m") or 60.0), "--method", "gmm" if v.get("wave_method") == "gaussian" else "wave"] + \
        (["--understory"] if v.get("wave_understory") else [])


def _treewave_engine_cmd(engine: str, v: Dict[str, Any], run_dir, *, plots: bool = False, cdm: bool = False,
                         cdm_res: Any = None) -> List[str]:
    """fastgc>=0.3.0's real ``--products FAST_TREEWAVE`` CLI path: a plain ``derive-only`` invocation of the
    engine itself on an already-processed run, no standalone script involved. Translates our own UI field names
    (``wave_*``, unchanged since before 0.3.0, so existing presets/settings keep working) onto the engine's
    ``--treewave_*`` flags."""
    argv = [engine, "--in_path", str(run_dir), "--out_dir", str(run_dir),
            "--sensor_mode", str(v.get("sensor_mode") or "ALS"), "--workflow", "derive-only",
            "--products", "FAST_TREEWAVE",
            "--treewave_method", "gmm" if v.get("wave_method") == "gaussian" else "wave",
            "--treewave_min_height", str(v.get("wave_min_height") or 1.0),
            "--treewave_prominence", str(v.get("wave_prominence") or 0.0),
            "--treewave_tile_m", str(v.get("wave_tile_m") or 60.0)]
    if v.get("wave_understory"):
        argv.append("--treewave_understory")
    if plots:
        argv.append("--treewave_plots")
    if cdm:
        argv.append("--treewave_cdm")
        if cdm_res:
            argv += ["--treewave_cdm_res", str(cdm_res)]
    return argv


def _treewave_segment_cmd(engine: str, v: Dict[str, Any], run_dir, *, plots: bool = False, cdm: bool = False,
                          cdm_res: Any = None) -> List[str]:
    """Picks the real engine CLI path (fastgc>=0.3.0) when the installed engine supports it, falling back to the
    bundled standalone script for an older engine that predates the formal FAST_TREEWAVE stage. Checked per call
    (not cached) since the user can switch engines/environments between runs."""
    from .environment import engine_supports
    if engine_supports(engine, (0, 3, 0)):
        return _treewave_engine_cmd(engine, v, run_dir, plots=plots, cdm=cdm, cdm_res=cdm_res)
    cmd = _treewave_cmd(engine, v, run_dir)
    if plots:
        cmd.append("--plots")
    if cdm:
        cmd += ["--cdm"] + (["--res", str(cdm_res)] if cdm_res else [])
    return cmd


def _plan_treewave(task: Task, v: Dict[str, Any], engine: str) -> List[List[str]]:
    """Make sure the normalised cloud exists (engine), then segment it (our script, in the engine's Python)."""
    from .environment import engine_python
    from .treewave_product import find_normalized
    py = engine_python(engine)
    if not py:
        raise ValueError("The FAST-GC engine's Python was not found.")
    cmds: List[List[str]] = []
    if not find_normalized(v["out_dir"]):
        for step in task.steps:
            wf, prods = step_parts(step, task)
            cmds.append(build_command([engine], dict(v, workflow=wf, products=list(prods))))
    cmds.append(_treewave_segment_cmd(engine, v, v["out_dir"], plots=True, cdm=True))
    return cmds


_TILE_ONLY = ("tile_size_m", "buffer_m", "small_tile_merge_frac", "use_existing_tiles", "cleanup_tiles",
              "overwrite_tiles", "recursive")


AUTO_TILE_M = 60.0          # CloudCompare tool: larger inputs are tiled automatically, without any user setting


def balanced_tile_size(width: float, height: float, target: float = AUTO_TILE_M, lowest: float = 40.0) -> float:
    """A square tile size <= ``target`` that divides the file's bounding box most evenly: no thin sliver tiles along
    the right/top edge. Searches ``lowest``..``target`` m and keeps the size whose last row/column is fullest."""
    best, best_score = target, -1.0
    s = target
    while s >= lowest - 1e-9:
        score = 1.0
        for ext in (width, height):
            rem = (ext % s) / s
            score = min(score, 1.0 if rem < 1e-6 or ext <= s else rem)
        if score > best_score + 1e-9:
            best, best_score = s, score
        s -= 0.5
    return best


def single_is_tiled(v: Dict[str, Any]) -> bool:
    """True when the CloudCompare tool's input is larger than one 60 m tile (or several files): it is then processed
    in 60 m tiles and merged by the engine, invisibly. Smaller inputs run as one piece."""
    from .resources import dataset_stats
    try:
        st = dataset_stats(str(v["in_path"]), False, want_extent=True)
    except Exception:                                                  # noqa: BLE001
        return False
    return bool(st) and (st[2] > 1 or st[3] > AUTO_TILE_M or st[4] > AUTO_TILE_M)


def _plan_single(task: Task, v: Dict[str, Any], engine: str) -> List[List[str]]:
    """CloudCompare tool. Small input: one untiled run (tree clouds add a watershed step). Larger input: 60 m tiles
    merged by the engine, and the trees come from the waveform segmentation of the merged normalised cloud."""
    chosen = list(v.get("products") or [])
    trees = "FAST_TREECLOUDS" in chosen
    if single_is_tiled(v):
        sensor = str(v.get("sensor_mode") or "ALS").upper()
        tile = AUTO_TILE_M
        try:                                                           # fit the grid to the file's bounding box
            from .resources import dataset_stats
            st = dataset_stats(str(v["in_path"]), False, want_extent=True)
            if st and st[2] == 1:
                tile = balanced_tile_size(st[3], st[4])
        except Exception:  # nosec B110 -- same rationale: tiling falls back to its safe default size
            pass
        tv = dict(v, workflow="tile-run-merge", tile_size_m=tile, buffer_m=SENSOR_DEFAULTS.get(sensor, (0, 3.0))[1],
                  products=["FAST_GC"] + (["FAST_NORMALIZED"] if "FAST_NORMALIZED" in chosen or trees else []))
        n, _why = suggest_workers(str(v["in_path"]), tile, tv["buffer_m"], False)
        if n and not tv.get("jobs"):
            tv["jobs"] = n
        cmds = [build_command([engine], tv)]
        if trees:
            cmds.append(_treewave_segment_cmd(engine, dict(tv, wave_min_height=1.0), v["out_dir"]))
        return cmds
    run_prods = ["FAST_GC"] + (["FAST_NORMALIZED"] if "FAST_NORMALIZED" in chosen or trees else []) \
        + (["FAST_CHM"] if trees else [])
    cmds = [build_command([engine], dict(v, workflow="run", products=run_prods))]
    if trees:
        out = str(v["out_dir"])
        cmds.append(build_command([engine], dict(v, workflow="derive-only", in_path=out, out_dir=out,
                                                 products=["FAST_ITD", "FAST_TREECLOUDS"], itd_method="watershed",
                                                 treeclouds_las_source="FAST_NORMALIZED")))
    return cmds


def _prep_treeclouds(out_dir) -> None:
    """The tree-clouds step looks for a merged ``<name>_FAST_NORMALIZED.las`` at the run root; an untiled run keeps
    its normalised cloud under FAST_NORMALIZED/, so expose it there (hard link or copy)."""
    import shutil
    root = Path(str(out_dir))
    for f in sorted((root / "FAST_NORMALIZED").glob("*.la[sz]")):
        dst = root / f"{f.stem}_FAST_NORMALIZED{f.suffix}"
        if not dst.exists():
            try:
                os.link(f, dst)
            except OSError:
                shutil.copy2(f, dst)


def _plan_downstream_only(task: Task, v: Dict[str, Any], asm: Assessment, engine: str) -> List[List[str]]:
    """Ground classification is complete: only derive the selected products that are still missing."""
    wanted = [p for p in (v.get("products") or []) if p in PRODUCT_DEPS]
    todo = wanted if v.get("existing_policy") == "overwrite" else asm.missing_extras(wanted, v.get("chm_methods"))
    if not todo:
        return []
    need: List[str] = []
    for p in todo:
        for d in PRODUCT_DEPS[p]:
            if (d not in need) and (v.get("existing_policy") == "overwrite" or d in todo or not asm.product_done(d)):
                need.append(d)
    vv = dict(v, in_path=str(asm.workspace), out_dir=str(asm.workspace.parent))
    for k in _TILE_ONLY:
        vv[k] = None
    vv["skip_existing"] = None
    vv["overwrite"] = True if v.get("existing_policy") == "overwrite" else None
    return [build_command([engine], dict(vv, workflow="derive-only", products=need)),
            build_command([engine], dict(vv, workflow="merge", products=need))]


def _finalize_plots(engine: str, coll: Path, on_line=None) -> None:
    """Crop the plot point clouds to the plot core and fill raster voids (runs in the engine's Python)."""
    import subprocess  # nosec B404 -- used only with a controlled argv below, never shell=True
    from .environment import clean_env, _flags
    exe = Path(engine)
    py = next((c for c in (exe.with_name("python.exe"), exe.with_name("python"), exe.parent / "python3")
               if c.exists()), None)
    if py is None:
        if on_line:
            on_line("Could not crop the plot point clouds / fill raster voids: engine Python not found.")
        return
    script = Path(__file__).with_name("finalize_plots.py")
    try:
        # nosec B603 -- `py` is derived from the engine's own install location (sibling python.exe/python/python3),
        # `script` is this package's own finalize_plots.py, `coll` is a path we built internally; no external input.
        r = subprocess.run([str(py), "-I", str(script), str(coll)], capture_output=True, text=True, env=clean_env(),  # nosec B603
                           stdin=subprocess.DEVNULL, **_flags())
        if on_line:
            for ln in (r.stdout or "").splitlines():
                on_line(ln)
            if r.returncode != 0:
                on_line("Plot clean-up failed: " + (r.stderr or "").strip()[-400:])
    except Exception as e:                                  # noqa: BLE001
        if on_line:
            on_line(f"Plot clean-up skipped: {e}")


def run_task(task: Task, values: Dict[str, Any], engine: str, runner: Optional[Runner] = None,
             on_line: Optional[Callable[[str], None]] = None,
             on_progress: Optional[Callable[..., None]] = None) -> StageResult:
    runner = runner or Runner()
    _crs_fail = []

    def _watch(line, _o=on_line):
        if "resolved CRS" in str(line):
            _crs_fail.append(1)
        if _o:
            _o(line)
    cmds = plan(task, values, engine)
    values, tiling_note = resolve_tiling(task, values)
    if tiling_note and on_line:
        on_line(tiling_note)
    if on_line and any(LOCAL_CRS in " ".join(c) for c in cmds):
        on_line("Warning: no coordinate system (CRS) stored in the point cloud. Using its local X/Y/Z coordinates "
                "as metres. Plot files must then use the same local coordinates.")
    info = resolve_task_run(task, values)
    t0 = time.time() - 0.5
    n = len(cmds)
    if "jobs" in task.params and not values.get("jobs") and values.get("in_path") and on_line:
        _n, why = suggest_workers(str(values["in_path"]), values.get("tile_size_m") or 0, values.get("buffer_m") or 0)
        if why:
            on_line(why)
    if on_line and not values.get("recursive") and any("--recursive" in c for c in cmds):
        on_line("No LAS/LAZ files directly in the input folder: scanning its sub-folders too (recursive).")
    asm = assess_task(task, values)
    if task.gis and values.get("existing_policy") == "overwrite" and asm.verdict != "fresh":
        root, _ = gis_paths(values)
        old = root.with_name(f"FAST-GIS_previous_{time.strftime('%Y%m%d_%H%M%S')}")
        root.rename(old)
        if on_line:
            on_line(f"Re-clipping all plots. Earlier results were kept in {old.name}.")
        asm = Assessment()
    if on_line and asm.verdict != "fresh":
        on_line("Earlier results: " + asm.summary())
    if asm.verdict == "changed" or (values.get("existing_policy") == "overwrite" and asm.verdict != "fresh"):
        old = _set_aside_old_tiling(values)
        if on_line:
            on_line("Rebuilding everything" + (f" because {asm.reason}" if asm.reason else " (overwrite chosen)") + "." +
                    (f" Earlier results were kept in {old}." if old else ""))
    elif on_line and asm.verdict == "partial":
        on_line("Resuming: only missing tiles will be processed.")
    if not cmds:
        if on_line:
            on_line("Nothing to do: ground classification and the selected products already exist (skipped).")
        info = resolve_run(values.get("out_dir"))
        if info is not None:
            remember_run(info)
        return StageResult(RunResult(0), info, discover_outputs(info) if info else [])
    if asm.verdict == "complete" and on_line and not task.gis:
        on_line("Ground classification already complete: deriving only the missing products.")
    res = RunResult(0)
    for i, argv in enumerate(cmds):
        if on_line:
            on_line(f"[{i + 1}/{n}] {'clip plots' if argv[1:2] == ['gis'] else (argv[argv.index('--workflow') + 1] if '--workflow' in argv else 'run')}: {display_command(argv)}")
        if task.single and "FAST_TREECLOUDS" in argv:
            _prep_treeclouds(values["out_dir"])
        del _crs_fail[:]
        res = runner.run(argv, on_line=_watch, on_progress=on_progress)
        if _crs_fail and not res.ok and not res.cancelled and "--source_crs" not in argv:
            # the engine could not read a coordinate system: carry on in local metre coordinates instead of failing
            if on_line:
                on_line("Warning: the point cloud has no usable coordinate system. Retrying with its local X/Y/Z "
                        "coordinates as metres. Plot files must then use the same local coordinates.")
            argv = argv + ["--source_crs", LOCAL_CRS]
            res = runner.run(argv, on_line=on_line, on_progress=on_progress)
        if argv[1:2] == ["gis"] and not res.ok and not res.cancelled and task.gis \
                and (gis_paths(values)[1] / "plots_manifest.json").exists():
            # `fastgc gis` returns the output path to sys.exit(), i.e. a non-zero code although it succeeded
            res = RunResult(0)
        if not res.ok:
            return StageResult(res, info, [])
    if task.single:
        info = resolve_run(values.get("out_dir"))
        if info is not None and any("tile-run-merge" in " ".join(c) for c in cmds):      # processed in 60 m tiles
            outs = [o for o in discover_outputs(info, since=t0) if o.kind == "pointcloud" and o.product in
                    ("FAST_GC", "FAST_NORMALIZED")]
            if "FAST_TREECLOUDS" in (values.get("products") or []):
                outs += [ProductOutput("FAST_TREECLOUDS", o.kind, o.path)
                         for o in discover_treewave_outputs(info.out_dir, since=t0)]
            return StageResult(res, None, outs)
        return StageResult(res, None, discover_single_outputs(values["out_dir"]))
    if task.id == "treewave":
        info = resolve_task_run(task, values)
        out = discover_treewave_outputs(info.out_dir if info else values.get("out_dir"), since=t0)
        return StageResult(res, info, out)
    if task.gis:
        _, coll = gis_paths(values)
        _finalize_plots(engine, coll, on_line)
        info = RunInfo(coll, str(values["sensor_mode"]).upper())
        return StageResult(res, info, discover_plot_outputs(coll, since=t0))
    if not task.linked:
        info = resolve_run(values.get("out_dir"))
        if info is None:
            return StageResult(RunResult(1), None, [])
        remember_run(info)
    outs = discover_outputs(info, since=t0)
    if {"FAST_TREEWAVE", "FAST_TREECLOUDS", "FAST_TREEPLOTS", "FAST_CDM"} & set(values.get("products") or []):
        outs += discover_treewave_outputs(info.out_dir, since=t0)
    return StageResult(res, info, outs)


def expand_sites(task: Task, v: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One values dict per independent study area.

    A folder whose files form one connected area (wall-to-wall tiles) is one site: the whole folder is tiled,
    classified and merged together. A folder of separate study areas becomes one site per file, each written to
    ``<output>/<file name>``."""
    if task.linked or task.gis or not v.get("in_path") or not v.get("out_dir"):
        return [v]
    p = Path(str(v["in_path"]))
    if not p.is_dir():
        return [v]
    files = list_las(p, bool(v.get("recursive")) or not list_las(p, False))
    if len(files) < 2:
        return [v]
    boxes = file_boxes(files)
    if not boxes or len(group_regions(boxes)) <= 1:
        return [v]
    names = unique_names(files)
    return [dict(v, in_path=str(f), out_dir=str(Path(str(v["out_dir"])) / n), recursive=None)
            for f, n in zip(files, names)]


def run_batch(task: Task, values: Dict[str, Any], engine: str, runner: Optional[Runner] = None,
              on_line: Optional[Callable[[str], None]] = None,
              on_progress: Optional[Callable[..., None]] = None) -> StageResult:
    """``run_task`` for one site, or for each site of a multi-area folder in turn."""
    runner = runner or Runner()
    sites = expand_sites(task, values)
    if len(sites) == 1:
        return run_task(task, sites[0], engine, runner=runner, on_line=on_line, on_progress=on_progress)
    n, outputs, last = len(sites), [], None
    if on_line:
        on_line(f"The folder holds {n} separate study areas (the files do not form one connected area): "
                f"each file is processed on its own and written to <output>/<file name>.")
    for k, sv in enumerate(sites, 1):
        name = Path(str(sv["in_path"])).stem
        if on_line:
            on_line(f"━━ Site {k}/{n}: {name}")
        last = run_task(task, sv, engine, runner=runner, on_line=on_line,
                        on_progress=(lambda st, pct, det="", k=k: on_progress(f"Site {k}/{n} · {st}", pct, det))
                        if on_progress else None)
        outputs += last.outputs
        if not last.ok:
            return StageResult(last.result, last.run, outputs)
    return StageResult(last.result, last.run, outputs)
