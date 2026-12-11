from __future__ import annotations

import inspect
import json
from pathlib import Path
from time import perf_counter

from .chm import (
    build_chm_from_dem_and_dsm,
    build_chm_from_normalized_root,
    chm_method_output_dir,
    chm_output_label,
    resolve_normalized_root,
)
from .change import run_change_from_processed_root
from .io_las import (
    PRODUCT_CHM,
    PRODUCT_DEM,
    PRODUCT_DSM,
    PRODUCT_GC,
    PRODUCT_NORMALIZED,
    derive_products_from_classified_root,
    derive_products_from_raw_root,
    process_fastgc_path,
)
from .itd import run_itd_from_processed_root
from .treewave import PRODUCT_TREEWAVE, run_treewave_from_processed_root
from .merge import cleanup_tiling_workspace, merge_processed_tiles
from .viewer.manifest import ViewManifest
from .monster import (
    log_info,
    run_with_progress_plot_context,
    stage_banner,
)
from .preprocess import tile_las_dataset
from .structure import run_structure_from_root
from .terrain import run_terrain_from_dem, run_terrain_from_processed_root
from .terrain import run_hydrology_vector_from_dem
from .treeclouds import PRODUCT_TREECLOUDS, run_treeclouds_from_root

PRODUCT_TERRAIN = "FAST_TERRAIN"
PRODUCT_CHANGE = "FAST_CHANGE"
PRODUCT_ITD = "FAST_ITD"
PRODUCT_STRUCTURE = "FAST_STRUCTURE"

DEFAULT_WORKFLOW = "run"
WORKFLOW_CHOICES = ["run", "plots-run", "tile-only", "tile-run", "tile-run-merge", "merge", "derive-only"]

_CHM_ALGORITHMS = {"p2r", "p99", "tin", "pitfree", "csf_chm", "spikefree"}
_CHM_NATIVE = {"p2r", "p99", "tin", "pitfree", "csf_chm"}
_CHM_DSM_DERIVED = {"spikefree"}
_CHM_SELECTORS = {"percentile", "percentile_top", "percentile_band"}


def _requested_products(products: list[str] | None) -> list[str]:
    requested = list(products or [PRODUCT_GC])
    out: list[str] = []
    seen: set[str] = set()
    for p in requested:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def _resolve_products(products: list[str] | None) -> list[str]:
    requested = _requested_products(products)

    if "all" in requested:
        return [
            PRODUCT_GC,
            PRODUCT_DEM,
            PRODUCT_NORMALIZED,
            PRODUCT_DSM,
            PRODUCT_CHM,
            PRODUCT_TERRAIN,
            PRODUCT_STRUCTURE,
        ]

    out = list(requested)
    seen = set(out)

    if PRODUCT_NORMALIZED in seen and PRODUCT_DEM not in seen:
        out.insert(out.index(PRODUCT_NORMALIZED), PRODUCT_DEM)
        seen.add(PRODUCT_DEM)

    if PRODUCT_CHM in seen:
        if PRODUCT_DEM not in seen:
            out.insert(out.index(PRODUCT_CHM), PRODUCT_DEM)
            seen.add(PRODUCT_DEM)
        if PRODUCT_NORMALIZED not in seen:
            out.insert(out.index(PRODUCT_CHM), PRODUCT_NORMALIZED)
            seen.add(PRODUCT_NORMALIZED)

    if PRODUCT_TERRAIN in seen and PRODUCT_DEM not in seen:
        out.insert(out.index(PRODUCT_TERRAIN), PRODUCT_DEM)
        seen.add(PRODUCT_DEM)

    if PRODUCT_STRUCTURE in seen and PRODUCT_NORMALIZED not in seen:
        insert_at = out.index(PRODUCT_STRUCTURE)
        if PRODUCT_DEM not in seen:
            out.insert(insert_at, PRODUCT_DEM)
            seen.add(PRODUCT_DEM)
            insert_at += 1
        out.insert(insert_at, PRODUCT_NORMALIZED)
        seen.add(PRODUCT_NORMALIZED)

    return out


def _needs_classified_source(products: list[str]) -> bool:
    needed = set(products)
    return bool(
        {
            PRODUCT_GC,
            PRODUCT_DEM,
            PRODUCT_NORMALIZED,
            PRODUCT_CHM,
            PRODUCT_TERRAIN,
            PRODUCT_STRUCTURE,
        }
        & needed
    )


def _needs_raw_dsm(products: list[str]) -> bool:
    return PRODUCT_DSM in set(products)



def _write_view_registry(
    root,
    *,
    sensor_mode: str,
    merged_outputs: dict | None = None,
) -> None:
    """
    Best-effort visualization registry.

    This observer runs only after FAST-GC product computation has completed.
    It performs no classification, terrain, raster, merge, or product
    computation. Failure to write visualization metadata must never convert
    a successful FAST-GC scientific run into a failed run.
    """
    try:
        root = Path(root).resolve()

        registry = ViewManifest(
            dataset=root.name,
            sensor=str(sensor_mode).upper(),
        )

        # Exact successful merged outputs returned by FAST-GC.
        if merged_outputs:
            registry.register_merged_outputs(merged_outputs)

        # Discovery observes only already-existing files.
        from .viewer.discovery import discover_product_files

        discovered = discover_product_files(root)

        for product, grouped in discovered.items():
            if not isinstance(grouped, dict):
                continue

            # Preserve authoritative merged output returned by the
            # actual FAST-GC merge operation when one is available.
            record = registry.products.get(str(product).upper())
            has_authoritative_merged = bool(
                record is not None and record.merged
            )

            if not has_authoritative_merged:
                for output in grouped.get("merged", []):
                    p = Path(output)

                    if p.is_file():
                        registry.register_completed_output(
                            product=product,
                            output=p,
                            source="merged",
                        )

            for output in grouped.get("tiles", []):
                p = Path(output)

                if p.is_file():
                    registry.register_completed_output(
                        product=product,
                        output=p,
                        source="tile",
                    )

            # Current manifest schema supports merged/tile sources.
            # Unclassified completed files are retained as completed
            # file observations in the tile collection.
            for output in grouped.get("completed", []):
                p = Path(output)

                if p.is_file():
                    registry.register_completed_output(
                        product=product,
                        output=p,
                        source="tile",
                    )

        registry.write(
            root / "FASTGC_VIEW_MANIFEST.json"
        )

    except Exception as exc:
        log_info(
            "Visualization registry skipped: "
            f"{type(exc).__name__}: {exc}"
        )


def _load_manifest_from_workspace(workspace_root: Path) -> dict:
    manifest_fp = workspace_root / "tile_manifest.json"
    if not manifest_fp.exists():
        raise FileNotFoundError(f"Tile manifest not found: {manifest_fp}")
    with manifest_fp.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_workspace_root(path: Path, sensor_mode: str) -> Path:
    """
    Accept any of:
      - workspace root containing tile_manifest.json
      - Processed_<SENSOR> folder
      - FAST_* product folder under Processed_<SENSOR>
    and resolve back to the tile workspace root that owns tile_manifest.json.
    """
    p = Path(path).resolve()

    if (p / "tile_manifest.json").exists():
        return p

    processed_name = f"Processed_{sensor_mode.upper()}"

    if p.name == processed_name:
        candidate = p.parent
        if (candidate / "tile_manifest.json").exists():
            return candidate

    if p.name.startswith("FAST_"):
        candidate = p.parent.parent
        if (candidate / "tile_manifest.json").exists():
            return candidate

    raise FileNotFoundError(
        f"Could not resolve workspace root with tile_manifest.json from: {p}"
    )


def _resolve_processed_root(workspace_root: Path, sensor_mode: str) -> Path:
    candidates = [workspace_root / f"Processed_{sensor_mode.upper()}", workspace_root]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def _existing_path(path: Path) -> bool:
    return path.exists() and any(path.iterdir()) if path.is_dir() else path.exists()


def _has_raster_outputs(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in {".tif", ".tiff"} for p in path.rglob("*"))


def _contains_downstream_only_products(products: list[str]) -> bool:
    return bool({PRODUCT_CHANGE, PRODUCT_ITD, PRODUCT_TREECLOUDS, PRODUCT_TREEWAVE} & set(products))


def _call_with_supported_kwargs(func, /, **kwargs):
    sig = inspect.signature(func)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        supported = dict(kwargs)
    else:
        supported = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return func(**supported)


def _is_las_like(path: str | Path) -> bool:
    path = Path(path)
    return path.is_file() and path.suffix.lower() in {".las", ".laz"}


def _ensure_tiles_for_raw_input(
    *,
    in_path: str,
    out_dir: str | None,
    sensor_mode: str,
    tile_size_m: float,
    buffer_m: float,
    recursive: bool,
    overwrite_tiles: bool,
    small_tile_merge_frac: float,
    use_existing_tiles: bool = False,
) -> dict:
    return tile_las_dataset(
        in_path=in_path,
        out_dir=out_dir,
        sensor_mode=sensor_mode,
        tile_size_m=tile_size_m,
        buffer_m=buffer_m,
        recursive=recursive,
        overwrite_tiles=overwrite_tiles,
        small_tile_merge_frac=small_tile_merge_frac,
        use_existing_tiles=use_existing_tiles,
    )


def _format_chm_value(v: float | int | None) -> str:
    if v is None:
        return "none"
    try:
        fv = float(v)
        if fv.is_integer():
            return str(int(fv))
        return str(fv).replace(".", "p")
    except Exception:
        return str(v).replace(".", "p").replace(" ", "_")


def _parse_chm_spec(spec: str, default_surface_method: str) -> dict:
    """
    Supported examples:
      pitfree
      p99
      spikefree
      percentile_top:pitfree:low=5
      percentile:pitfree:pct=5
      percentile_band:pitfree:low=2:high=8
    """
    raw = str(spec).strip()
    if not raw:
        raise ValueError("Empty CHM spec in --chm_methods")

    parts = [p.strip().lower() for p in raw.split(":") if str(p).strip()]
    method = parts[0]

    if method in _CHM_ALGORITHMS:
        return {
            "method": method,
            "surface_method": None,
            "label": chm_output_label(method, None),
            "is_dsm_derived": method in _CHM_DSM_DERIVED,
            "percentile": None,
            "percentile_low": None,
            "percentile_high": None,
        }

    if method not in _CHM_SELECTORS:
        raise ValueError(
            f"Unsupported CHM spec '{raw}'. "
            f"Expected plain methods from {sorted(_CHM_ALGORITHMS)} or "
            f"selector specs using {sorted(_CHM_SELECTORS)}."
        )

    surface_method = default_surface_method
    idx = 1

    if len(parts) > 1 and "=" not in parts[1]:
        surface_method = parts[1]
        idx = 2

    if surface_method not in _CHM_NATIVE:
        raise ValueError(
            f"Invalid CHM surface method '{surface_method}' in spec '{raw}'. "
            f"Expected one of {sorted(_CHM_NATIVE)}."
        )

    pct = None
    pct_low = None
    pct_high = None

    for token in parts[idx:]:
        if "=" not in token:
            raise ValueError(
                f"Invalid selector token '{token}' in CHM spec '{raw}'. "
                "Use key=value, e.g. pct=5, low=5, high=10."
            )
        k, v = token.split("=", 1)
        k = k.strip().lower()
        v = float(v.strip())

        if k in {"pct", "percentile"}:
            pct = v
        elif k in {"low", "min"}:
            pct_low = v
        elif k in {"high", "max"}:
            pct_high = v
        else:
            raise ValueError(
                f"Unsupported selector key '{k}' in CHM spec '{raw}'. "
                "Use pct, low, or high."
            )

    if method == "percentile":
        if pct is None:
            raise ValueError(
                f"Selector spec '{raw}' requires pct=<value>, e.g. percentile:pitfree:pct=5"
            )
        label = f"{method}_{surface_method}_pct{_format_chm_value(pct)}"

    elif method == "percentile_top":
        if pct_low is None and pct is None:
            raise ValueError(
                f"Selector spec '{raw}' requires low=<value> or pct=<value>, "
                "e.g. percentile_top:pitfree:low=5"
            )
        if pct_low is None:
            pct_low = pct
        label = f"{method}_{surface_method}_low{_format_chm_value(pct_low)}"

    elif method == "percentile_band":
        if pct_low is None or pct_high is None:
            raise ValueError(
                f"Selector spec '{raw}' requires low=<value> and high=<value>, "
                "e.g. percentile_band:pitfree:low=2:high=8"
            )
        label = (
            f"{method}_{surface_method}_low{_format_chm_value(pct_low)}"
            f"_high{_format_chm_value(pct_high)}"
        )

    else:
        raise ValueError(f"Unsupported selector method in spec '{raw}'")

    return {
        "method": method,
        "surface_method": surface_method,
        "label": label,
        "is_dsm_derived": False,
        "percentile": pct,
        "percentile_low": pct_low,
        "percentile_high": pct_high,
    }


def _resolve_chm_targets(
    *,
    chm_method: str,
    chm_methods: list[str] | None,
    chm_surface_method: str,
) -> list[dict]:
    method = str(chm_method).strip().lower()
    surface_method = str(chm_surface_method).strip().lower()

    targets: list[dict] = []

    if chm_methods:
        for spec in chm_methods:
            targets.append(_parse_chm_spec(spec, surface_method))
        return targets

    if method in _CHM_ALGORITHMS:
        targets.append(
            {
                "method": method,
                "surface_method": None,
                "label": chm_output_label(method, None),
                "is_dsm_derived": method in _CHM_DSM_DERIVED,
                "percentile": None,
                "percentile_low": None,
                "percentile_high": None,
            }
        )
        return targets

    if method in _CHM_SELECTORS:
        if surface_method not in _CHM_NATIVE:
            raise ValueError(f"Invalid --chm_surface_method: {surface_method}")
        targets.append(
            {
                "method": method,
                "surface_method": surface_method,
                "label": chm_output_label(method, surface_method),
                "is_dsm_derived": False,
                "percentile": None,
                "percentile_low": None,
                "percentile_high": None,
            }
        )
        return targets

    raise ValueError(f"Unsupported CHM method: {method}")


def derive_chm_from_processed_root(
    processed_root: str | Path,
    sensor_mode: str,
    *,
    chm_method: str,
    chm_methods: list[str] | None,
    chm_surface_method: str,
    chm_smooth_method: str,
    grid_res: float,
    chm_percentile: float,
    chm_percentile_low: float | None,
    chm_percentile_high: float | None,
    chm_pitfree_thresholds: list[float] | None,
    chm_use_first_returns: bool,
    chm_spikefree_freeze_distance: float | None,
    chm_spikefree_insertion_buffer: float | None,
    chm_median_size: int,
    chm_gaussian_sigma: float,
    chm_min_height: float,
    chm_fill_ground_voids_zero: bool,
    chm_void_ground_threshold: float,
    n_jobs: int = 1,
    joblib_backend: str = "loky",
    joblib_batch_size: int | str = "auto",
    joblib_pre_dispatch: str | int = "2*n_jobs",
    skip_existing: bool = False,
    overwrite: bool = False,
) -> list[str]:
    processed_root = Path(processed_root)

    outputs: list[str] = []
    targets = _resolve_chm_targets(
        chm_method=chm_method,
        chm_methods=chm_methods,
        chm_surface_method=chm_surface_method,
    )

    normalized_root = None
    if any(not t["is_dsm_derived"] for t in targets):
        normalized_root = resolve_normalized_root(processed_root)
        if not Path(normalized_root).exists():
            raise FileNotFoundError(f"FAST_NORMALIZED folder not found: {normalized_root}")

    dem_root = processed_root / PRODUCT_DEM
    dsm_root = processed_root / PRODUCT_DSM

    for target in targets:
        out_root = Path(processed_root) / PRODUCT_CHM / target["label"]
        if skip_existing and _existing_path(out_root) and not overwrite:
            print(f"[SKIP] Existing CHM output found: {out_root}")
            outputs.append(str(out_root))
            continue

        if target["is_dsm_derived"]:
            if target["method"] == "spikefree":
                if not _has_raster_outputs(dem_root):
                    raise FileNotFoundError(f"No DEM rasters found for CHM spikefree derivation: {dem_root}")

                if not _has_raster_outputs(dsm_root):
                    raise FileNotFoundError(f"No DSM rasters found for CHM spikefree derivation: {dsm_root}")

                out = _call_with_supported_kwargs(
                    build_chm_from_dem_and_dsm,
                    dem_root=dem_root,
                    dsm_root=dsm_root,
                    out_root=out_root,
                    method_label="spikefree",
                    min_height=chm_min_height,
                    smooth_method=chm_smooth_method,
                    median_size=chm_median_size,
                    gaussian_sigma=chm_gaussian_sigma,
                    overwrite=overwrite,
                    n_jobs=n_jobs,
                    joblib_backend=joblib_backend,
                    joblib_batch_size=joblib_batch_size,
                    joblib_pre_dispatch=joblib_pre_dispatch,
                )
                outputs.append(out)
                continue

            raise ValueError(f"Unsupported DSM-derived CHM target: {target['method']}")

        target_percentile = (
            target["percentile"]
            if target.get("percentile") is not None
            else chm_percentile
        )
        target_percentile_low = (
            target["percentile_low"]
            if target.get("percentile_low") is not None
            else chm_percentile_low
        )
        target_percentile_high = (
            target["percentile_high"]
            if target.get("percentile_high") is not None
            else chm_percentile_high
        )

        out = _call_with_supported_kwargs(
            build_chm_from_normalized_root,
            normalized_root=normalized_root,
            out_root=out_root,
            sensor_mode=sensor_mode,
            method=target["method"],
            surface_method=target["surface_method"],
            grid_res=grid_res,
            smooth_method=chm_smooth_method,
            percentile=target_percentile,
            percentile_low=target_percentile_low,
            percentile_high=target_percentile_high,
            pitfree_thresholds=chm_pitfree_thresholds,
            use_first_returns=chm_use_first_returns,
            spikefree_freeze_distance=chm_spikefree_freeze_distance,
            spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
            median_size=chm_median_size,
            gaussian_sigma=chm_gaussian_sigma,
            min_height=chm_min_height,
            fill_ground_voids_zero=chm_fill_ground_voids_zero,
            void_ground_threshold=chm_void_ground_threshold,
            n_jobs=n_jobs,
            joblib_backend=joblib_backend,
            joblib_batch_size=joblib_batch_size,
            joblib_pre_dispatch=joblib_pre_dispatch,
            overwrite=overwrite,
        )
        outputs.append(out)

    return outputs


def _run_processing_with_optional_fpfix(
    *,
    in_path: str,
    out_dir: str | None,
    sensor_mode: str,
    products: list[str] | None,
    grid_res: float,
    dem_method: str,
    dsm_method: str,
    chm_method: str,
    chm_methods: list[str] | None,
    chm_surface_method: str,
    chm_smooth_method: str,
    chm_percentile: float,
    chm_percentile_low: float | None,
    chm_percentile_high: float | None,
    chm_pitfree_thresholds: list[float] | None,
    chm_use_first_returns: bool,
    chm_spikefree_freeze_distance: float | None,
    chm_spikefree_insertion_buffer: float | None,
    chm_median_size: int,
    chm_gaussian_sigma: float,
    chm_min_height: float,
    chm_fill_ground_voids_zero: bool,
    chm_void_ground_threshold: float,
    terrain_products: list[str] | None,
    hillshade_azimuth: float,
    hillshade_altitude: float,
    hillshade_z_factor: float,
    tpi_radius: int,
    multiscale_tpi_radii_m=None,
    openness_radii_m=None,
    twi_eps: float,
    dtw_max_distance: float | None,
    structure_products: list[str] | None,
    structure_res: float | None,
    structure_min_h: float | None,
    structure_bin_size: float | None,
    canopy_thr: float | None,
    canopy_mode: str | None,
    structure_na_fill: str | None,
    recursive: bool,
    n_jobs: int = 1,
    joblib_backend: str = "loky",
    joblib_batch_size: int | str = "auto",
    joblib_pre_dispatch: str | int = "2*n_jobs",
    apply_fp_fix: bool = True,
    fp_fix_dem_res: float | None = None,
    fp_fix_nonground_to_ground_max_z: float = 0.0,
    fp_fix_ground_to_nonground_min_z: float = 0.06,
    keep_fp_fix_temp: bool = False,
    skip_existing: bool = False,
    overwrite: bool = False,
) -> str:
    resolved_products = _resolve_products(products)
    need_classified = _needs_classified_source(resolved_products)
    need_dsm = _needs_raw_dsm(resolved_products)

    if need_dsm and not need_classified:
        return derive_products_from_raw_root(
            raw_root=in_path,
            out_root=out_dir if out_dir is not None else in_path,
            sensor_mode=sensor_mode,
            products=[PRODUCT_DSM],
            grid_res=grid_res,
            dsm_method=dsm_method,
            recursive=recursive,
            n_jobs=n_jobs,
            joblib_backend=joblib_backend,
            joblib_batch_size=joblib_batch_size,
            joblib_pre_dispatch=joblib_pre_dispatch,
            spikefree_freeze_distance=chm_spikefree_freeze_distance,
            spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
        )

    base_products = [p for p in resolved_products if p in {PRODUCT_GC, PRODUCT_DEM, PRODUCT_NORMALIZED, PRODUCT_DSM}]

    # Dependency invariant:
    # FAST_DEM is derived from FAST_GC ground-classified points in original
    # elevation coordinates. FAST_NORMALIZED is NOT a FAST_DEM prerequisite.
    if (
        PRODUCT_DEM in resolved_products
        and PRODUCT_NORMALIZED not in resolved_products
        and PRODUCT_NORMALIZED in base_products
    ):
        raise RuntimeError(
            "Internal dependency error: FAST_DEM unexpectedly requested "
            "FAST_NORMALIZED."
        )

    # False-positive suppression is now part of the internal terrain-manifold
    # classification path. Legacy Python arguments remain accepted only for
    # compatibility; no second DEM/reclassification stage is executed.
    out_root = process_fastgc_path(
        in_path=in_path,
        out_dir=out_dir,
        sensor_mode=sensor_mode,
        products=base_products,
        grid_res=grid_res,
        dem_method=dem_method,
        dsm_method=dsm_method,
        recursive=recursive,
        n_jobs=n_jobs,
        joblib_backend=joblib_backend,
        joblib_batch_size=joblib_batch_size,
        joblib_pre_dispatch=joblib_pre_dispatch,
        spikefree_freeze_distance=chm_spikefree_freeze_distance,
        spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
        skip_existing=skip_existing,
        overwrite=overwrite,
    )

    if PRODUCT_CHM in resolved_products:
        derive_chm_from_processed_root(
            processed_root=out_root,
            sensor_mode=sensor_mode,
            chm_method=chm_method,
            chm_methods=chm_methods,
            chm_surface_method=chm_surface_method,
            chm_smooth_method=chm_smooth_method,
            grid_res=grid_res,
            chm_percentile=chm_percentile,
            chm_percentile_low=chm_percentile_low,
            chm_percentile_high=chm_percentile_high,
            chm_pitfree_thresholds=chm_pitfree_thresholds,
            chm_use_first_returns=chm_use_first_returns,
            chm_spikefree_freeze_distance=chm_spikefree_freeze_distance,
            chm_spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
            chm_median_size=chm_median_size,
            chm_gaussian_sigma=chm_gaussian_sigma,
            chm_min_height=chm_min_height,
            chm_fill_ground_voids_zero=chm_fill_ground_voids_zero,
            chm_void_ground_threshold=chm_void_ground_threshold,
            n_jobs=n_jobs,
            joblib_backend=joblib_backend,
            joblib_batch_size=joblib_batch_size,
            joblib_pre_dispatch=joblib_pre_dispatch,
            skip_existing=skip_existing,
            overwrite=overwrite,
        )

    if PRODUCT_TERRAIN in resolved_products:
        _call_with_supported_kwargs(
            run_terrain_from_processed_root,
            processed_root=out_root,
            terrain_products=terrain_products,
            hillshade_azimuth=hillshade_azimuth,
            hillshade_altitude=hillshade_altitude,
            hillshade_z_factor=hillshade_z_factor,
            tpi_radius=tpi_radius,
            multiscale_tpi_radii_m=multiscale_tpi_radii_m,
            openness_radii_m=openness_radii_m,
            twi_eps=twi_eps,
            dtw_max_distance=dtw_max_distance,
            n_jobs=n_jobs,
            joblib_backend=joblib_backend,
            joblib_batch_size=joblib_batch_size,
            joblib_pre_dispatch=joblib_pre_dispatch,
            skip_existing=skip_existing,
            overwrite=overwrite,
        )

    if PRODUCT_STRUCTURE in resolved_products:
        _call_with_supported_kwargs(
            run_structure_from_root,
            source_root=out_root,
            sensor_mode=sensor_mode,
            structure_products=structure_products,
            structure_res=structure_res,
            structure_min_h=structure_min_h,
            structure_bin_size=structure_bin_size,
            canopy_thr=canopy_thr,
            canopy_mode=canopy_mode,
            structure_na_fill=structure_na_fill,
            n_jobs=n_jobs,
            joblib_backend=joblib_backend,
            joblib_batch_size=joblib_batch_size,
            joblib_pre_dispatch=joblib_pre_dispatch,
            skip_existing=skip_existing,
            overwrite=overwrite,
        )

    return out_root


def _plots_run_product_exists(
    *,
    collection_root: Path,
    plot_name: str,
    product: str,
    chm_targets: list[dict],
) -> bool:
    """Return True only when a requested plot product is already published.

    This is intentionally conservative. Unknown or multi-output products are
    treated as incomplete so plots-run never skips work based on a guess.
    """
    stem = Path(plot_name).stem

    if product in {PRODUCT_GC, PRODUCT_NORMALIZED}:
        root = collection_root / product
        return any(
            (root / f"{stem}{suffix}").is_file()
            for suffix in (".las", ".laz")
        )

    if product in {PRODUCT_DEM, PRODUCT_DSM}:
        root = collection_root / product
        return any(
            (root / f"{stem}{suffix}").is_file()
            for suffix in (".tif", ".tiff")
        )

    if product == PRODUCT_CHM:
        for target in chm_targets:
            root = collection_root / PRODUCT_CHM / target["label"]
            if not any(
                (root / f"{stem}{suffix}").is_file()
                for suffix in (".tif", ".tiff")
            ):
                return False
        return bool(chm_targets)

    return False


def _plots_run_requested_products_complete(
    *,
    collection_root: Path,
    plot_name: str,
    requested_products: list[str],
    resolved_products: list[str],
    chm_method: str,
    chm_methods: list[str] | None,
    chm_surface_method: str,
) -> bool:
    """Check collection-level outputs for one plots-run job."""
    products_to_check = (
        resolved_products
        if "all" in requested_products
        else requested_products
    )

    chm_targets: list[dict] = []
    if PRODUCT_CHM in products_to_check:
        chm_targets = _resolve_chm_targets(
            chm_method=chm_method,
            chm_methods=chm_methods,
            chm_surface_method=chm_surface_method,
        )

    return all(
        _plots_run_product_exists(
            collection_root=collection_root,
            plot_name=plot_name,
            product=product,
            chm_targets=chm_targets,
        )
        for product in products_to_check
    )


def run_fastgc(
    in_path: str,
    out_dir: str | None,
    sensor_mode: str,
    products: list[str] | None = None,
    grid_res: float = 0.5,
    recursive: bool = False,
    n_jobs: int = 1,
    joblib_backend: str = "loky",
    joblib_batch_size: int | str = "auto",
    joblib_pre_dispatch: str | int = "2*n_jobs",
    *,
    skip_existing: bool = False,
    overwrite: bool = False,
    dem_method: str = "nearest",
    dsm_method: str = "max",
    chm_method: str = "p2r",
    chm_methods: list[str] | None = None,
    chm_surface_method: str = "p2r",
    chm_smooth_method: str = "none",
    chm_percentile: float = 99.0,
    chm_percentile_low: float | None = None,
    chm_percentile_high: float | None = None,
    chm_pitfree_thresholds: list[float] | None = None,
    chm_use_first_returns: bool = False,
    chm_spikefree_freeze_distance: float | None = None,
    chm_spikefree_insertion_buffer: float | None = None,
    chm_median_size: int = 0,
    chm_gaussian_sigma: float = 1.0,
    chm_min_height: float = 0.0,
    chm_fill_ground_voids_zero: bool = True,
    chm_void_ground_threshold: float = 0.15,
    terrain_products: list[str] | None = None,
    terrain_output: str = "raster",
    stream_threshold_area_m2: float = 1000.0,
    stream_min_order: int = 1,
    hillshade_azimuth: float = 315.0,
    hillshade_altitude: float = 45.0,
    hillshade_z_factor: float = 1.0,
    tpi_radius: int = 3,
    multiscale_tpi_radii_m: tuple[float, ...] = (5.0, 10.0, 25.0, 50.0, 100.0),
    openness_radii_m: tuple[float, ...] | list[float] | None = None,
    twi_eps: float = 1e-6,
    dtw_max_distance: float | None = None,
    structure_products: list[str] | None = None,
    structure_res: float | None = None,
    structure_min_h: float | None = None,
    structure_bin_size: float | None = None,
    canopy_thr: float | None = None,
    canopy_mode: str | None = None,
    structure_na_fill: str | None = None,
    change_input_type: str = "FAST_DEM",
    change_mode: str = "pairwise",
    change_threshold: float = 0.0,
    change_baseline_index: int = 0,
    change_source_subdir: str | None = None,
    change_sigma1: float = 0.0,
    change_sigma2: float = 0.0,
    change_lod_mode: str = "rss",
    itd_method: str = "placeholder",
    itd_source_chm: str | None = None,
    itd_min_height: float = 2.0,
    itd_crown_window_m: float = 3.0,
    itd_min_peak_separation_m: float = 1.5,
    itd_angle_threshold_deg: float = 110.0,
    itd_screen_max_pair_distance_m: float = 6.0,
    itd_banded_neighborhood_px: int = 1,
    itd_min_crown_area_m2: float = 0.75,
    treeclouds_las_source: str = "FAST_NORMALIZED",
    treeclouds_min_height: float = 0.5,
    treeclouds_write_individual: bool = False,
    treewave_method: str = "wave",
    treewave_min_height: float = 1.0,
    treewave_prominence: float = 0.0,
    treewave_tile_m: float = 60.0,
    treewave_buffer_m: float = 6.0,
    treewave_understory: bool = False,
    treewave_plots: bool = False,
    treewave_cdm: bool = False,
    treewave_cdm_res: float = 1.0,
    workflow: str = DEFAULT_WORKFLOW,
    tile_size_m: float = 30.0,
    buffer_m: float = 5.0,
    cleanup_tiles: bool = False,
    overwrite_tiles: bool = False,
    small_tile_merge_frac: float = 0.25,
    use_existing_tiles: bool = False,
    apply_fp_fix: bool = True,
    fp_fix_dem_res: float | None = None,
    fp_fix_nonground_to_ground_max_z: float = 0.0,
    fp_fix_ground_to_nonground_min_z: float = 0.06,
    keep_fp_fix_temp: bool = False,
):
    workflow = str(workflow).strip().lower()
    if workflow not in WORKFLOW_CHOICES:
        raise ValueError(f"Unsupported workflow: {workflow}")

    if grid_res <= 0:
        raise ValueError("grid_res must be > 0")

    requested_products = _requested_products(products)
    resolved_products = _resolve_products(products)
    total_t0 = perf_counter()

    # Do not emit a synthetic outer progress stage. Real progress is reported by
    # TILING, each requested FAST product, and each product-specific MERGE stage.

    if workflow == "plots-run":
        from .gis.core_mask import mask_plot_rasters_to_core
        from .gis.collection_manifest import (
            write_external_collection_manifest,
        )
        from .gis.plots_run import (
            cleanup_plot_work_root,
            plot_work_root,
            publish_plot_products,
            resolve_plots_run_input,
        )

        plot_manifest = resolve_plots_run_input(
            in_path,
            out_dir=out_dir,
            sensor_mode=sensor_mode,
        )
        manifest_sensor = plot_manifest.sensor_mode

        if (
            plot_manifest.source_type == "fast_gis"
            and sensor_mode is not None
            and str(sensor_mode).strip().upper() != manifest_sensor
        ):
            raise ValueError(
                "sensor_mode conflicts with plots_manifest.json: "
                f"CLI={str(sensor_mode).strip().upper()} "
                f"manifest={manifest_sensor}"
            )

        sensor_mode = manifest_sensor

        # External plots-run collections use an output-side persistent ledger.
        # Reconcile it from actual published FAST_* outputs at workflow start,
        # so files on disk remain authoritative for resume/recovery.
        if plot_manifest.source_type == "external":
            source_root = plot_manifest.raw.get("source_root")
            if not source_root:
                source_root = plot_manifest.raw.get("source")

            if not source_root:
                raise ValueError(
                    "External plots-run collection has no source_root"
                )

            write_external_collection_manifest(
                source=source_root,
                collection_root=plot_manifest.root,
                sensor_mode=plot_manifest.sensor_mode,
                jobs=plot_manifest.jobs,
            )

        if not plot_manifest.jobs:
            raise ValueError(
                f"No plot jobs found for plots-run input: {in_path}"
            )

        total_plots = len(plot_manifest.jobs)
        product_label = ",".join(resolved_products)

        log_info(
            f"FAST-GC PLOTS | {sensor_mode} | "
            f"{total_plots} plots | products={product_label}"
        )
        log_info(f"Input  : {in_path}")
        log_info(f"Output : {plot_manifest.root}")

        completed: list[str] = []
        published_count = 0
        skipped_count = 0
        processed_seconds = 0.0
        plots_t0 = perf_counter()

        for index, job in enumerate(plot_manifest.jobs, start=1):
            log_info(
                f"[PLOT {index}/{total_plots}] {job.plot_name} | "
                f"completed={published_count} | skipped={skipped_count}"
            )

            if (
                skip_existing
                and not overwrite
                and _plots_run_requested_products_complete(
                    collection_root=plot_manifest.root,
                    plot_name=job.plot_name,
                    requested_products=requested_products,
                    resolved_products=resolved_products,
                    chm_method=chm_method,
                    chm_methods=chm_methods,
                    chm_surface_method=chm_surface_method,
                )
            ):
                skipped_count += 1
                completed.append(job.plot_name)
                log_info(
                    f"[SKIPPED {index}/{total_plots}] {job.plot_name} | "
                    f"completed={published_count} | skipped={skipped_count}"
                )
                continue

            plot_t0 = perf_counter()

            run_with_progress_plot_context(
                job.plot_name,
                run_fastgc,
                in_path=str(job.point_file),
                out_dir=str(plot_work_root(plot_manifest, job)),
                sensor_mode=sensor_mode,
                products=products,
                grid_res=grid_res,
                recursive=False,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
                skip_existing=skip_existing,
                overwrite=overwrite,
                dem_method=dem_method,
                dsm_method=dsm_method,
                chm_method=chm_method,
                chm_methods=chm_methods,
                chm_surface_method=chm_surface_method,
                chm_smooth_method=chm_smooth_method,
                chm_percentile=chm_percentile,
                chm_percentile_low=chm_percentile_low,
                chm_percentile_high=chm_percentile_high,
                chm_pitfree_thresholds=chm_pitfree_thresholds,
                chm_use_first_returns=chm_use_first_returns,
                chm_spikefree_freeze_distance=chm_spikefree_freeze_distance,
                chm_spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
                chm_median_size=chm_median_size,
                chm_gaussian_sigma=chm_gaussian_sigma,
                chm_min_height=chm_min_height,
                chm_fill_ground_voids_zero=chm_fill_ground_voids_zero,
                chm_void_ground_threshold=chm_void_ground_threshold,
                terrain_products=terrain_products,
                terrain_output=terrain_output,
                stream_threshold_area_m2=stream_threshold_area_m2,
                stream_min_order=stream_min_order,
                hillshade_azimuth=hillshade_azimuth,
                hillshade_altitude=hillshade_altitude,
                hillshade_z_factor=hillshade_z_factor,
                tpi_radius=tpi_radius,
                multiscale_tpi_radii_m=multiscale_tpi_radii_m,
                openness_radii_m=openness_radii_m,
                twi_eps=twi_eps,
                dtw_max_distance=dtw_max_distance,
                structure_products=structure_products,
                structure_res=structure_res,
                structure_min_h=structure_min_h,
                structure_bin_size=structure_bin_size,
                canopy_thr=canopy_thr,
                canopy_mode=canopy_mode,
                structure_na_fill=structure_na_fill,
                change_input_type=change_input_type,
                change_mode=change_mode,
                change_threshold=change_threshold,
                change_baseline_index=change_baseline_index,
                change_source_subdir=change_source_subdir,
                change_sigma1=change_sigma1,
                change_sigma2=change_sigma2,
                change_lod_mode=change_lod_mode,
                itd_method=itd_method,
                itd_source_chm=itd_source_chm,
                itd_min_height=itd_min_height,
                itd_crown_window_m=itd_crown_window_m,
                itd_min_peak_separation_m=itd_min_peak_separation_m,
                itd_angle_threshold_deg=itd_angle_threshold_deg,
                itd_screen_max_pair_distance_m=itd_screen_max_pair_distance_m,
                itd_banded_neighborhood_px=itd_banded_neighborhood_px,
                itd_min_crown_area_m2=itd_min_crown_area_m2,
                treeclouds_las_source=treeclouds_las_source,
                treeclouds_min_height=treeclouds_min_height,
                treeclouds_write_individual=treeclouds_write_individual,
                workflow="run",
                apply_fp_fix=apply_fp_fix,
                fp_fix_dem_res=fp_fix_dem_res,
                fp_fix_nonground_to_ground_max_z=fp_fix_nonground_to_ground_max_z,
                fp_fix_ground_to_nonground_min_z=fp_fix_ground_to_nonground_min_z,
                keep_fp_fix_temp=keep_fp_fix_temp,
            )

            work_root = plot_work_root(
                plot_manifest,
                job,
            )

            if job.metadata_file is not None:
                mask_plot_rasters_to_core(
                    work_root=work_root,
                    metadata_path=job.metadata_file,
                )

            publish_plot_products(
                collection_root=plot_manifest.root,
                work_root=work_root,
                overwrite=overwrite,
            )

            # Publication succeeded. Refresh the external collection ledger
            # before deleting private processing state. The ledger is derived
            # from actual published FAST_* outputs rather than assumed state.
            if plot_manifest.source_type == "external":
                write_external_collection_manifest(
                    source=source_root,
                    collection_root=plot_manifest.root,
                    sensor_mode=plot_manifest.sensor_mode,
                    jobs=plot_manifest.jobs,
                )

            cleanup_plot_work_root(work_root)

            completed.append(job.plot_name)
            published_count += 1
            processed_seconds += perf_counter() - plot_t0

            plots_elapsed = perf_counter() - plots_t0
            attempted = published_count + skipped_count
            remaining = max(0, total_plots - attempted)

            if published_count > 0 and remaining > 0:
                mean_processed_seconds = processed_seconds / published_count
                eta_seconds = mean_processed_seconds * remaining
                eta_text = f"{eta_seconds:.0f}s"
            else:
                eta_text = "0s"

            log_info(
                f"[PUBLISHED {index}/{total_plots}] {job.plot_name} | "
                f"completed={published_count} | skipped={skipped_count} | "
                f"elapsed={plots_elapsed:.1f}s | ETA={eta_text}"
            )

        log_info(
            f"[TIME] WORKFLOW plots-run: "
            f"{perf_counter() - total_t0:.2f}s | "
            f"completed={len(completed)}/{total_plots} | "
            f"published={published_count} | skipped={skipped_count}"
        )

        return str(plot_manifest.root)

    if workflow == "run":
        if use_existing_tiles:
            log_info("--use_existing_tiles ignored for workflow=run; processing input path directly.")
        if _contains_downstream_only_products(resolved_products):
            raise ValueError(
                "FAST_CHANGE, FAST_ITD, and FAST_TREECLOUDS are downstream-only products. "
                "Use --workflow derive-only on an existing processed root."
            )

        out = _run_processing_with_optional_fpfix(
            in_path=in_path,
            out_dir=out_dir,
            sensor_mode=sensor_mode,
            products=resolved_products,
            grid_res=grid_res,
            dem_method=dem_method,
            dsm_method=dsm_method,
            chm_method=chm_method,
            chm_methods=chm_methods,
            chm_surface_method=chm_surface_method,
            chm_smooth_method=chm_smooth_method,
            chm_percentile=chm_percentile,
            chm_percentile_low=chm_percentile_low,
            chm_percentile_high=chm_percentile_high,
            chm_pitfree_thresholds=chm_pitfree_thresholds,
            chm_use_first_returns=chm_use_first_returns,
            chm_spikefree_freeze_distance=chm_spikefree_freeze_distance,
            chm_spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
            chm_median_size=chm_median_size,
            chm_gaussian_sigma=chm_gaussian_sigma,
            chm_min_height=chm_min_height,
            chm_fill_ground_voids_zero=chm_fill_ground_voids_zero,
            chm_void_ground_threshold=chm_void_ground_threshold,
            terrain_products=terrain_products,
            hillshade_azimuth=hillshade_azimuth,
            hillshade_altitude=hillshade_altitude,
            hillshade_z_factor=hillshade_z_factor,
            tpi_radius=tpi_radius,
            multiscale_tpi_radii_m=multiscale_tpi_radii_m,
            openness_radii_m=openness_radii_m,
            twi_eps=twi_eps,
            dtw_max_distance=dtw_max_distance,
            structure_products=structure_products,
            structure_res=structure_res,
            structure_min_h=structure_min_h,
            structure_bin_size=structure_bin_size,
            canopy_thr=canopy_thr,
            canopy_mode=canopy_mode,
            structure_na_fill=structure_na_fill,
            recursive=recursive,
            n_jobs=n_jobs,
            joblib_backend=joblib_backend,
            joblib_batch_size=joblib_batch_size,
            joblib_pre_dispatch=joblib_pre_dispatch,
            apply_fp_fix=apply_fp_fix,
            fp_fix_dem_res=fp_fix_dem_res,
            fp_fix_nonground_to_ground_max_z=fp_fix_nonground_to_ground_max_z,
            fp_fix_ground_to_nonground_min_z=fp_fix_ground_to_nonground_min_z,
            keep_fp_fix_temp=keep_fp_fix_temp,
            skip_existing=skip_existing,
            overwrite=overwrite,
        )
        log_info(f"[TIME] WORKFLOW run     : {perf_counter() - total_t0:.2f}s")
        _write_view_registry(
            out,
            sensor_mode=sensor_mode,
        )
        return out

    if workflow == "merge":
        workspace_root = _resolve_workspace_root(Path(in_path), sensor_mode)
        manifest = _load_manifest_from_workspace(workspace_root)
        processed_root = _resolve_processed_root(workspace_root, sensor_mode)
        log_info(f"merge workspace: {workspace_root}")
        log_info(f"merge processed root: {processed_root}")
        merge_root = workspace_root / f"Merged_{sensor_mode.upper()}"
        merge_root.mkdir(parents=True, exist_ok=True)

        merge_products = [p for p in requested_products if p != "all"]

        merged_outputs: dict[str, str] = {}
        if PRODUCT_CHM in merge_products:
            chm_targets = _resolve_chm_targets(
                chm_method=chm_method,
                chm_methods=chm_methods,
                chm_surface_method=chm_surface_method,
            )
            for target in chm_targets:
                out = merge_processed_tiles(
                    manifest=manifest,
                    processed_root=processed_root,
                    merged_root=merge_root,
                    products=[PRODUCT_CHM],
                    chm_method=target["label"],
                )
                merged_outputs.update(out)

        # Merge ordinary products normally, but FAST_TERRAIN is special:
        # its authoritative merged products must be derived from the continuous
        # merged FAST_DEM rather than mosaicked from independently derived
        # terrain tiles. Tile-level FAST_TERRAIN outputs remain available under
        # the processed root for tile-run workflows and diagnostics.
        terrain_requested_for_merge = PRODUCT_TERRAIN in merge_products

        other_products = [
            p
            for p in merge_products
            if p not in {PRODUCT_CHM, PRODUCT_TERRAIN}
        ]

        # FAST_TERRAIN depends on a merged FAST_DEM. FAST_DEM is already an
        # implicit dependency of FAST_TERRAIN in product resolution, but the
        # merge list is based on explicitly requested products. Therefore make
        # sure the DEM is merged here even when the user requested only
        # FAST_TERRAIN.
        if terrain_requested_for_merge and PRODUCT_DEM not in other_products:
            other_products.insert(0, PRODUCT_DEM)

        if other_products:
            out = merge_processed_tiles(
                manifest=manifest,
                processed_root=processed_root,
                merged_root=merge_root,
                products=other_products,
                chm_method=None,
            )
            merged_outputs.update(out)

        if terrain_requested_for_merge:
            merged_dem_fp = merged_outputs.get(PRODUCT_DEM)
            if not merged_dem_fp:
                raise RuntimeError(
                    "FAST_TERRAIN continuous-domain derivation requires "
                    "a successfully merged FAST_DEM."
                )

            merged_terrain_root = merge_root / PRODUCT_TERRAIN

            if terrain_output in {"raster", "both"}:
                run_terrain_from_dem(
                    dem_fp=merged_dem_fp,
                    output_root=merged_terrain_root,
                    terrain_products=terrain_products,
                    hillshade_azimuth=hillshade_azimuth,
                    hillshade_altitude=hillshade_altitude,
                    hillshade_z_factor=hillshade_z_factor,
                    tpi_radius=tpi_radius,
                multiscale_tpi_radii_m=multiscale_tpi_radii_m,
                openness_radii_m=openness_radii_m,
                    twi_eps=twi_eps,
                    dtw_max_distance=dtw_max_distance,
                    stream_threshold_area_m2=stream_threshold_area_m2,
                    skip_existing=skip_existing,
                    overwrite=overwrite,
                    n_jobs=n_jobs,
                    joblib_backend=joblib_backend,
                    joblib_batch_size=joblib_batch_size,
                    joblib_pre_dispatch=joblib_pre_dispatch,
                )

            if terrain_output in {"vector", "both"}:
                vector_fp = run_hydrology_vector_from_dem(
                    dem_fp=merged_dem_fp,
                    output_root=merged_terrain_root,
                    stream_threshold_area_m2=stream_threshold_area_m2,
                    stream_min_order=stream_min_order,
                )
                merged_outputs[
                    f"{PRODUCT_TERRAIN}_HYDROLOGY_VECTOR"
                ] = str(vector_fp)
            if merged_terrain_root.exists():
                for terrain_dir in sorted(merged_terrain_root.iterdir()):
                    if not terrain_dir.is_dir():
                        continue
                    terrain_files = sorted(
                        p for p in terrain_dir.glob("*.tif") if p.is_file()
                    )
                    if terrain_files:
                        merged_outputs[
                            f"{PRODUCT_TERRAIN}_{terrain_dir.name}"
                        ] = str(terrain_files[0])

        if cleanup_tiles:
            tiles_dir = workspace_root / "tiles"
            if tiles_dir.exists():
                cleanup_tiling_workspace(tiles_dir)

        log_info(f"[TIME] WORKFLOW merge   : {perf_counter() - total_t0:.2f}s")
        final_root = merge_root if merged_outputs else processed_root
        _write_view_registry(
            final_root,
            sensor_mode=sensor_mode,
            merged_outputs=merged_outputs,
        )
        return str(final_root)

    if workflow == "derive-only":
        p = Path(in_path)
        # A standalone DEM is already an authoritative continuous terrain
        # domain. It must not be interpreted as a FAST_GC processed directory.
        if p.suffix.lower() in {".tif", ".tiff"}:
            if not p.is_file():
                raise FileNotFoundError(f"Input DEM not found: {p}")
            if requested_products != [PRODUCT_TERRAIN]:
                raise ValueError(
                    "A standalone DEM supports only --products FAST_TERRAIN "
                    "with --workflow derive-only."
                )
            import rasterio

            with rasterio.open(p) as src:
                if src.count != 1 or src.width < 2 or src.height < 2:
                    raise ValueError("Terrain input must be a single-band DEM of at least 2x2 pixels")
                if src.transform.a == 0 or src.transform.e == 0:
                    raise ValueError("DEM must have nonzero pixel dimensions")

            terrain_root = (Path(out_dir) if out_dir is not None else p.parent) / PRODUCT_TERRAIN
            if terrain_output in {"raster", "both"}:
                run_terrain_from_dem(
                    dem_fp=p,
                    output_root=terrain_root,
                    terrain_products=terrain_products,
                    hillshade_azimuth=hillshade_azimuth,
                    hillshade_altitude=hillshade_altitude,
                    hillshade_z_factor=hillshade_z_factor,
                    tpi_radius=tpi_radius,
                    multiscale_tpi_radii_m=multiscale_tpi_radii_m,
                    openness_radii_m=openness_radii_m,
                    twi_eps=twi_eps,
                    dtw_max_distance=dtw_max_distance,
                    stream_threshold_area_m2=stream_threshold_area_m2,
                    skip_existing=skip_existing,
                    overwrite=overwrite,
                    n_jobs=n_jobs,
                    joblib_backend=joblib_backend,
                    joblib_batch_size=joblib_batch_size,
                    joblib_pre_dispatch=joblib_pre_dispatch,
                )
            if terrain_output in {"vector", "both"}:
                run_hydrology_vector_from_dem(
                    dem_fp=p,
                    output_root=terrain_root,
                    stream_threshold_area_m2=stream_threshold_area_m2,
                    stream_min_order=stream_min_order,
                )
            return str(terrain_root)
        workspace_manifest: dict | None = None
        direct_dsm_input: Path | None = None

        explicitly_requested = set(requested_products)
        explicitly_requested.discard("all")

        if _is_las_like(p) and bool({PRODUCT_DSM, PRODUCT_ITD, PRODUCT_TREECLOUDS, PRODUCT_TREEWAVE} & explicitly_requested):
            workspace_manifest = _ensure_tiles_for_raw_input(
                in_path=in_path,
                out_dir=out_dir,
                sensor_mode=sensor_mode,
                tile_size_m=tile_size_m,
                buffer_m=buffer_m,
                recursive=recursive,
                overwrite_tiles=overwrite_tiles,
                small_tile_merge_frac=small_tile_merge_frac,
                use_existing_tiles=use_existing_tiles,
            )
            workspace_root = Path(workspace_manifest["workspace_root"])
            processed_root = _resolve_processed_root(workspace_root, sensor_mode)
            raw_tiles_root = Path(workspace_manifest["tiles_dir"])
        elif (p / "tile_manifest.json").exists():
            processed_root = _resolve_processed_root(p, sensor_mode)
            raw_tiles_root = p / "tiles"
        elif p.name == PRODUCT_DSM and p.exists():
            processed_root = p.parent
            raw_tiles_root = processed_root.parent / "tiles"
            direct_dsm_input = p
        elif (p / PRODUCT_NORMALIZED).exists() or (p / PRODUCT_GC).exists() or (p / PRODUCT_DEM).exists():
            processed_root = p
            raw_tiles_root = p.parent / "tiles"
        elif p.name == f"Processed_{sensor_mode.upper()}" and p.exists():
            processed_root = p
            raw_tiles_root = p.parent / "tiles"
        elif p.name == PRODUCT_GC and p.exists():
            processed_root = p.parent
            raw_tiles_root = processed_root.parent / "tiles"
        elif p.name == PRODUCT_NORMALIZED and p.exists():
            processed_root = p.parent
            raw_tiles_root = processed_root.parent / "tiles"
        else:
            processed_root = p
            raw_tiles_root = p.parent / "tiles"

        classified_root = processed_root / PRODUCT_GC
        normalized_root = processed_root / PRODUCT_NORMALIZED
        dem_root = processed_root / PRODUCT_DEM
        dsm_root = processed_root / PRODUCT_DSM


        if PRODUCT_DEM in explicitly_requested and not (_has_raster_outputs(dem_root) and skip_existing and not overwrite):
            if not classified_root.exists():
                raise FileNotFoundError(f"FAST_GC folder not found for DEM derivation: {classified_root}")
            derive_products_from_classified_root(
                classified_root=classified_root,
                out_root=processed_root,
                products=[PRODUCT_DEM],
                grid_res=grid_res,
                dem_method=dem_method,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
            )

        need_normalized_for_chm = PRODUCT_CHM in explicitly_requested
        need_normalized_for_structure = PRODUCT_STRUCTURE in explicitly_requested
        direct_normalized_input = (
            _is_las_like(p)
            and "FAST_NORMALIZED" in p.stem.upper()
        )

        if (
            (PRODUCT_NORMALIZED in explicitly_requested and not direct_normalized_input)
            or (need_normalized_for_chm and not normalized_root.exists())
            or (
                need_normalized_for_structure
                and not direct_normalized_input
                and not normalized_root.exists()
            )
        ) and not (_existing_path(normalized_root) and skip_existing and not overwrite):
            if not classified_root.exists():
                raise FileNotFoundError(f"FAST_GC folder not found for NORMALIZED derivation: {classified_root}")
            derive_products_from_classified_root(
                classified_root=classified_root,
                out_root=processed_root,
                products=[PRODUCT_NORMALIZED],
                grid_res=grid_res,
                dem_method=dem_method,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
            )

        if PRODUCT_DSM in explicitly_requested:
            if not (_has_raster_outputs(dsm_root) and skip_existing and not overwrite):
                if not raw_tiles_root.exists():
                    if _is_las_like(p):
                        workspace_manifest = _ensure_tiles_for_raw_input(
                            in_path=in_path,
                            out_dir=out_dir,
                            sensor_mode=sensor_mode,
                            tile_size_m=tile_size_m,
                            buffer_m=buffer_m,
                            recursive=recursive,
                            overwrite_tiles=overwrite_tiles,
                            small_tile_merge_frac=small_tile_merge_frac,
                        )
                        workspace_root = Path(workspace_manifest["workspace_root"])
                        processed_root = _resolve_processed_root(workspace_root, sensor_mode)
                        raw_tiles_root = Path(workspace_manifest["tiles_dir"])
                        dsm_root = processed_root / PRODUCT_DSM
                    else:
                        raise FileNotFoundError(f"Raw tiles root not found for DSM derivation: {raw_tiles_root}")

                derive_products_from_raw_root(
                    raw_root=raw_tiles_root,
                    out_root=processed_root,
                    sensor_mode=sensor_mode,
                    products=[PRODUCT_DSM],
                    grid_res=grid_res,
                    dsm_method=dsm_method,
                    recursive=True,
                    n_jobs=n_jobs,
                    joblib_backend=joblib_backend,
                    joblib_batch_size=joblib_batch_size,
                    joblib_pre_dispatch=joblib_pre_dispatch,
                    spikefree_freeze_distance=chm_spikefree_freeze_distance,
                    spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
                )

                if workspace_manifest is not None:
                    merge_root = Path(workspace_manifest["workspace_root"]) / f"Merged_{sensor_mode.upper()}"
                    merge_root.mkdir(parents=True, exist_ok=True)
                    merge_processed_tiles(
                        manifest=workspace_manifest,
                        processed_root=processed_root,
                        merged_root=merge_root,
                        products=[PRODUCT_DSM],
                        chm_method=None,
                    )

        if PRODUCT_CHM in explicitly_requested:
            targets = _resolve_chm_targets(
                chm_method=chm_method,
                chm_methods=chm_methods,
                chm_surface_method=chm_surface_method,
            )
            has_spikefree = any(t["method"] == "spikefree" for t in targets)
            has_native = any(not t["is_dsm_derived"] for t in targets)

            if has_native and not normalized_root.exists():
                raise FileNotFoundError(f"FAST_NORMALIZED folder not found for CHM derivation: {normalized_root}")

            if has_spikefree:
                if not _has_raster_outputs(dem_root):
                    if not classified_root.exists():
                        raise FileNotFoundError(f"FAST_GC folder not found for DEM derivation: {classified_root}")
                    derive_products_from_classified_root(
                        classified_root=classified_root,
                        out_root=processed_root,
                        products=[PRODUCT_DEM],
                        grid_res=grid_res,
                        dem_method=dem_method,
                        n_jobs=n_jobs,
                        joblib_backend=joblib_backend,
                        joblib_batch_size=joblib_batch_size,
                        joblib_pre_dispatch=joblib_pre_dispatch,
                    )

                if not _has_raster_outputs(dsm_root):
                    if not raw_tiles_root.exists():
                        if _is_las_like(p):
                            workspace_manifest = _ensure_tiles_for_raw_input(
                                in_path=in_path,
                                out_dir=out_dir,
                                sensor_mode=sensor_mode,
                                tile_size_m=tile_size_m,
                                buffer_m=buffer_m,
                                recursive=recursive,
                                overwrite_tiles=overwrite_tiles,
                                small_tile_merge_frac=small_tile_merge_frac,
                            )
                            workspace_root = Path(workspace_manifest["workspace_root"])
                            processed_root = _resolve_processed_root(workspace_root, sensor_mode)
                            raw_tiles_root = Path(workspace_manifest["tiles_dir"])
                            dsm_root = processed_root / PRODUCT_DSM
                        else:
                            raise FileNotFoundError(f"Raw tiles root not found for DSM derivation: {raw_tiles_root}")

                    derive_products_from_raw_root(
                        raw_root=raw_tiles_root,
                        out_root=processed_root,
                        sensor_mode=sensor_mode,
                        products=[PRODUCT_DSM],
                        grid_res=grid_res,
                        dsm_method="spikefree",
                        recursive=True,
                        n_jobs=n_jobs,
                        joblib_backend=joblib_backend,
                        joblib_batch_size=joblib_batch_size,
                        joblib_pre_dispatch=joblib_pre_dispatch,
                        spikefree_freeze_distance=chm_spikefree_freeze_distance,
                        spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
                    )

                    if workspace_manifest is not None:
                        merge_root = Path(workspace_manifest["workspace_root"]) / f"Merged_{sensor_mode.upper()}"
                        merge_root.mkdir(parents=True, exist_ok=True)
                        merge_processed_tiles(
                            manifest=workspace_manifest,
                            processed_root=processed_root,
                            merged_root=merge_root,
                            products=[PRODUCT_DSM],
                            chm_method=None,
                        )

                if not _has_raster_outputs(dsm_root):
                    raise FileNotFoundError(f"No DSM rasters found even after spikefree DSM generation: {dsm_root}")

            derive_chm_from_processed_root(
                processed_root=processed_root,
                sensor_mode=sensor_mode,
                chm_method=chm_method,
                chm_methods=chm_methods,
                chm_surface_method=chm_surface_method,
                chm_smooth_method=chm_smooth_method,
                grid_res=grid_res,
                chm_percentile=chm_percentile,
                chm_percentile_low=chm_percentile_low,
                chm_percentile_high=chm_percentile_high,
                chm_pitfree_thresholds=chm_pitfree_thresholds,
                chm_use_first_returns=chm_use_first_returns,
                chm_spikefree_freeze_distance=chm_spikefree_freeze_distance,
                chm_spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
                chm_median_size=chm_median_size,
                chm_gaussian_sigma=chm_gaussian_sigma,
                chm_min_height=chm_min_height,
                chm_fill_ground_voids_zero=chm_fill_ground_voids_zero,
                chm_void_ground_threshold=chm_void_ground_threshold,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
                skip_existing=skip_existing,
                overwrite=overwrite,
            )

        if PRODUCT_TERRAIN in explicitly_requested:
            if not _has_raster_outputs(dem_root):
                if not classified_root.exists():
                    raise FileNotFoundError(f"FAST_GC folder not found for TERRAIN derivation: {classified_root}")
                derive_products_from_classified_root(
                    classified_root=classified_root,
                    out_root=processed_root,
                    products=[PRODUCT_DEM],
                    grid_res=grid_res,
                    dem_method=dem_method,
                    n_jobs=n_jobs,
                    joblib_backend=joblib_backend,
                    joblib_batch_size=joblib_batch_size,
                    joblib_pre_dispatch=joblib_pre_dispatch,
                )

            _call_with_supported_kwargs(
                run_terrain_from_processed_root,
                processed_root=processed_root,
                terrain_products=terrain_products,
                hillshade_azimuth=hillshade_azimuth,
                hillshade_altitude=hillshade_altitude,
                hillshade_z_factor=hillshade_z_factor,
                tpi_radius=tpi_radius,
            multiscale_tpi_radii_m=multiscale_tpi_radii_m,
            openness_radii_m=openness_radii_m,
                twi_eps=twi_eps,
                dtw_max_distance=dtw_max_distance,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
                skip_existing=skip_existing,
                overwrite=overwrite,
            )

        if PRODUCT_STRUCTURE in explicitly_requested:
            structure_root = processed_root
            if p.is_dir() and p.name.startswith("Merged_"):
                structure_root = p
            elif _is_las_like(p) and "FAST_NORMALIZED" in p.stem:
                structure_root = p
            _call_with_supported_kwargs(
                run_structure_from_root,
                source_root=structure_root,
                sensor_mode=sensor_mode,
                structure_products=structure_products,
                structure_res=structure_res,
                structure_min_h=structure_min_h,
                structure_bin_size=structure_bin_size,
                canopy_thr=canopy_thr,
                canopy_mode=canopy_mode,
                structure_na_fill=structure_na_fill,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
                skip_existing=skip_existing,
                overwrite=overwrite,
            )

        if PRODUCT_CHANGE in explicitly_requested:
            _call_with_supported_kwargs(
                run_change_from_processed_root,
                processed_root=processed_root,
                change_input_type=change_input_type,
                change_mode=change_mode,
                change_threshold=change_threshold,
                baseline_index=change_baseline_index,
                skip_existing=skip_existing,
                overwrite=overwrite,
                source_subdir=change_source_subdir,
                sigma1=change_sigma1,
                sigma2=change_sigma2,
                lod_mode=change_lod_mode,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
            )

        if PRODUCT_ITD in explicitly_requested:
            itd_input_root = processed_root

            chm_root = processed_root / PRODUCT_CHM
            has_any_chm = chm_root.exists() and any(chm_root.iterdir())
            has_dsm = _has_raster_outputs(dsm_root)

            if direct_dsm_input is not None:
                itd_input_root = direct_dsm_input
            elif itd_source_chm is not None and str(itd_source_chm).strip():
                itd_input_root = processed_root
            elif has_any_chm:
                itd_input_root = processed_root
            else:
                if not has_dsm:
                    if not raw_tiles_root.exists():
                        if _is_las_like(p):
                            workspace_manifest = _ensure_tiles_for_raw_input(
                                in_path=in_path,
                                out_dir=out_dir,
                                sensor_mode=sensor_mode,
                                tile_size_m=tile_size_m,
                                buffer_m=buffer_m,
                                recursive=recursive,
                                overwrite_tiles=overwrite_tiles,
                                small_tile_merge_frac=small_tile_merge_frac,
                            )
                            workspace_root = Path(workspace_manifest["workspace_root"])
                            processed_root = _resolve_processed_root(workspace_root, sensor_mode)
                            raw_tiles_root = Path(workspace_manifest["tiles_dir"])
                            dsm_root = processed_root / PRODUCT_DSM
                        else:
                            raise FileNotFoundError(f"Raw tiles root not found for DSM derivation: {raw_tiles_root}")

                    derive_products_from_raw_root(
                        raw_root=raw_tiles_root,
                        out_root=processed_root,
                        sensor_mode=sensor_mode,
                        products=[PRODUCT_DSM],
                        grid_res=grid_res,
                        dsm_method=dsm_method,
                        recursive=True,
                        n_jobs=n_jobs,
                        joblib_backend=joblib_backend,
                        joblib_batch_size=joblib_batch_size,
                        joblib_pre_dispatch=joblib_pre_dispatch,
                        spikefree_freeze_distance=chm_spikefree_freeze_distance,
                        spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
                    )

                    if workspace_manifest is not None:
                        merge_root = Path(workspace_manifest["workspace_root"]) / f"Merged_{sensor_mode.upper()}"
                        merge_root.mkdir(parents=True, exist_ok=True)
                        merge_processed_tiles(
                            manifest=workspace_manifest,
                            processed_root=processed_root,
                            merged_root=merge_root,
                            products=[PRODUCT_DSM],
                            chm_method=None,
                        )

                itd_input_root = dsm_root

            _call_with_supported_kwargs(
                run_itd_from_processed_root,
                processed_root=itd_input_root,
                method=itd_method,
                source_chm=itd_source_chm,
                itd_min_height=itd_min_height,
                itd_crown_window_m=itd_crown_window_m,
                itd_min_peak_separation_m=itd_min_peak_separation_m,
                itd_angle_threshold_deg=itd_angle_threshold_deg,
                itd_screen_max_pair_distance_m=itd_screen_max_pair_distance_m,
                itd_banded_neighborhood_px=itd_banded_neighborhood_px,
                itd_min_crown_area_m2=itd_min_crown_area_m2,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
                skip_existing=skip_existing,
                overwrite=overwrite,
            )

        if PRODUCT_TREECLOUDS in explicitly_requested:
            treeclouds_root = processed_root
            if p.is_dir() and p.name.startswith("Merged_"):
                treeclouds_root = p
            elif _is_las_like(p) and "FAST_CHM_" in p.stem:
                treeclouds_root = p.parent
            elif _is_las_like(p) and ("FAST_NORMALIZED" in p.stem or "FAST_GC" in p.stem):
                treeclouds_root = p.parent

            _call_with_supported_kwargs(
                run_treeclouds_from_root,
                source_root=treeclouds_root,
                method=itd_method,
                source_chm=itd_source_chm,
                las_source=treeclouds_las_source,
                min_height=treeclouds_min_height,
                write_individual=treeclouds_write_individual,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
                skip_existing=skip_existing,
                overwrite=overwrite,
            )

        if PRODUCT_TREEWAVE in explicitly_requested:
            treewave_root = processed_root
            if p.is_dir() and p.name.startswith("Merged_"):
                treewave_root = p
            elif _is_las_like(p) and ("FAST_NORMALIZED" in p.stem or "FAST_GC" in p.stem):
                treewave_root = p.parent

            _call_with_supported_kwargs(
                run_treewave_from_processed_root,
                processed_root=treewave_root,
                sensor_mode=sensor_mode,
                method=treewave_method,
                treewave_min_height=treewave_min_height,
                treewave_prominence=treewave_prominence,
                treewave_tile_m=treewave_tile_m,
                treewave_buffer_m=treewave_buffer_m,
                treewave_understory=treewave_understory,
                treewave_plots=treewave_plots,
                treewave_cdm=treewave_cdm,
                treewave_cdm_res=treewave_cdm_res,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
                skip_existing=skip_existing,
                overwrite=overwrite,
            )

        log_info(f"[TIME] WORKFLOW derive-only: {perf_counter() - total_t0:.2f}s")
        _write_view_registry(
            processed_root,
            sensor_mode=sensor_mode,
        )
        return str(processed_root)

    if workflow in {"tile-only", "tile-run", "tile-run-merge"}:
        if _contains_downstream_only_products(resolved_products):
            raise ValueError(
                "FAST_CHANGE, FAST_ITD, and FAST_TREECLOUDS are downstream-only products. "
                "Use --workflow derive-only on an existing processed root."
            )

        manifest = tile_las_dataset(
            in_path=in_path,
            out_dir=out_dir,
            sensor_mode=sensor_mode,
            tile_size_m=tile_size_m,
            buffer_m=buffer_m,
            recursive=recursive,
            overwrite_tiles=overwrite_tiles,
            small_tile_merge_frac=small_tile_merge_frac,
            use_existing_tiles=use_existing_tiles,
        )
        workspace_root = Path(manifest["workspace_root"])
        tiles_dir = Path(manifest["tiles_dir"])

        if workflow == "tile-only":
            log_info(f"[TIME] WORKFLOW total  : {perf_counter() - total_t0:.2f}s")
            return str(workspace_root)

        processed_root = Path(
            _run_processing_with_optional_fpfix(
                in_path=str(tiles_dir),
                out_dir=str(workspace_root),
                sensor_mode=sensor_mode,
                products=resolved_products,
                grid_res=grid_res,
                dem_method=dem_method,
                dsm_method=dsm_method,
                chm_method=chm_method,
                chm_methods=chm_methods,
                chm_surface_method=chm_surface_method,
                chm_smooth_method=chm_smooth_method,
                chm_percentile=chm_percentile,
                chm_percentile_low=chm_percentile_low,
                chm_percentile_high=chm_percentile_high,
                chm_pitfree_thresholds=chm_pitfree_thresholds,
                chm_use_first_returns=chm_use_first_returns,
                chm_spikefree_freeze_distance=chm_spikefree_freeze_distance,
                chm_spikefree_insertion_buffer=chm_spikefree_insertion_buffer,
                chm_median_size=chm_median_size,
                chm_gaussian_sigma=chm_gaussian_sigma,
                chm_min_height=chm_min_height,
                chm_fill_ground_voids_zero=chm_fill_ground_voids_zero,
                chm_void_ground_threshold=chm_void_ground_threshold,
                terrain_products=terrain_products,
                hillshade_azimuth=hillshade_azimuth,
                hillshade_altitude=hillshade_altitude,
                hillshade_z_factor=hillshade_z_factor,
                tpi_radius=tpi_radius,
            multiscale_tpi_radii_m=multiscale_tpi_radii_m,
            openness_radii_m=openness_radii_m,
                twi_eps=twi_eps,
                dtw_max_distance=dtw_max_distance,
                structure_products=structure_products,
                structure_res=structure_res,
                structure_min_h=structure_min_h,
                structure_bin_size=structure_bin_size,
                canopy_thr=canopy_thr,
                canopy_mode=canopy_mode,
                structure_na_fill=structure_na_fill,
                recursive=False,
                n_jobs=n_jobs,
                joblib_backend=joblib_backend,
                joblib_batch_size=joblib_batch_size,
                joblib_pre_dispatch=joblib_pre_dispatch,
                apply_fp_fix=apply_fp_fix,
                fp_fix_dem_res=fp_fix_dem_res,
                fp_fix_nonground_to_ground_max_z=fp_fix_nonground_to_ground_max_z,
                fp_fix_ground_to_nonground_min_z=fp_fix_ground_to_nonground_min_z,
                keep_fp_fix_temp=keep_fp_fix_temp,
                skip_existing=skip_existing,
                overwrite=overwrite,
            )
        )

        if workflow == "tile-run":
            log_info(f"[TIME] WORKFLOW total  : {perf_counter() - total_t0:.2f}s")
            _write_view_registry(
                processed_root,
                sensor_mode=sensor_mode,
            )
            return str(processed_root)

        merge_root = workspace_root / f"Merged_{sensor_mode.upper()}"
        merge_root.mkdir(parents=True, exist_ok=True)

        merge_products = [p for p in requested_products if p != "all"]

        merged_outputs: dict[str, str] = {}
        if PRODUCT_CHM in merge_products:
            chm_targets = _resolve_chm_targets(
                chm_method=chm_method,
                chm_methods=chm_methods,
                chm_surface_method=chm_surface_method,
            )
            for target in chm_targets:
                out = merge_processed_tiles(
                    manifest=manifest,
                    processed_root=processed_root,
                    merged_root=merge_root,
                    products=[PRODUCT_CHM],
                    chm_method=target["label"],
                )
                merged_outputs.update(out)

        # Merge ordinary products normally, but FAST_TERRAIN is special:
        # its authoritative merged products must be derived from the continuous
        # merged FAST_DEM rather than mosaicked from independently derived
        # terrain tiles. Tile-level FAST_TERRAIN outputs remain available under
        # the processed root for tile-run workflows and diagnostics.
        terrain_requested_for_merge = PRODUCT_TERRAIN in merge_products

        other_products = [
            p
            for p in merge_products
            if p not in {PRODUCT_CHM, PRODUCT_TERRAIN}
        ]

        # FAST_TERRAIN depends on a merged FAST_DEM. FAST_DEM is already an
        # implicit dependency of FAST_TERRAIN in product resolution, but the
        # merge list is based on explicitly requested products. Therefore make
        # sure the DEM is merged here even when the user requested only
        # FAST_TERRAIN.
        if terrain_requested_for_merge and PRODUCT_DEM not in other_products:
            other_products.insert(0, PRODUCT_DEM)

        if other_products:
            out = merge_processed_tiles(
                manifest=manifest,
                processed_root=processed_root,
                merged_root=merge_root,
                products=other_products,
                chm_method=None,
            )
            merged_outputs.update(out)

        if terrain_requested_for_merge:
            merged_dem_fp = merged_outputs.get(PRODUCT_DEM)
            if not merged_dem_fp:
                raise RuntimeError(
                    "FAST_TERRAIN continuous-domain derivation requires "
                    "a successfully merged FAST_DEM."
                )

            merged_terrain_root = merge_root / PRODUCT_TERRAIN

            if terrain_output in {"raster", "both"}:
                run_terrain_from_dem(
                    dem_fp=merged_dem_fp,
                    output_root=merged_terrain_root,
                    terrain_products=terrain_products,
                    hillshade_azimuth=hillshade_azimuth,
                    hillshade_altitude=hillshade_altitude,
                    hillshade_z_factor=hillshade_z_factor,
                    tpi_radius=tpi_radius,
                    multiscale_tpi_radii_m=multiscale_tpi_radii_m,
                    openness_radii_m=openness_radii_m,
                    twi_eps=twi_eps,
                    dtw_max_distance=dtw_max_distance,
                    stream_threshold_area_m2=stream_threshold_area_m2,
                    skip_existing=skip_existing,
                    overwrite=overwrite,
                    n_jobs=n_jobs,
                    joblib_backend=joblib_backend,
                    joblib_batch_size=joblib_batch_size,
                    joblib_pre_dispatch=joblib_pre_dispatch,
                )

            if terrain_output in {"vector", "both"}:
                vector_fp = run_hydrology_vector_from_dem(
                    dem_fp=merged_dem_fp,
                    output_root=merged_terrain_root,
                    stream_threshold_area_m2=stream_threshold_area_m2,
                    stream_min_order=stream_min_order,
                )
                merged_outputs[
                    f"{PRODUCT_TERRAIN}_HYDROLOGY_VECTOR"
                ] = str(vector_fp)
            if merged_terrain_root.exists():
                for terrain_dir in sorted(merged_terrain_root.iterdir()):
                    if not terrain_dir.is_dir():
                        continue
                    terrain_files = sorted(
                        p for p in terrain_dir.glob("*.tif") if p.is_file()
                    )
                    if terrain_files:
                        merged_outputs[
                            f"{PRODUCT_TERRAIN}_{terrain_dir.name}"
                        ] = str(terrain_files[0])

        if cleanup_tiles:
            tiles_dir = workspace_root / "tiles"
            if tiles_dir.exists():
                cleanup_tiling_workspace(tiles_dir)

        log_info(f"[TIME] WORKFLOW total   : {perf_counter() - total_t0:.2f}s")
        final_root = merge_root if merged_outputs else processed_root
        _write_view_registry(
            final_root,
            sensor_mode=sensor_mode,
            merged_outputs=merged_outputs,
        )
        return str(final_root)

    raise ValueError(f"Unsupported workflow: {workflow}")
