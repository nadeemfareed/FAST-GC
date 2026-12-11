"""Post-processing for FAST-GIS plots; runs with the *engine's* Python (needs laspy, shapely, rasterio, numpy).

* FAST_GC point clouds are cropped to the plot core (the processing buffer is removed).
* Raster products (DEM, DSM, normalised, CHM) have every empty cell inside the plot core filled from the nearest
  valid cell (no NoData holes).

Usage: python finalize_plots.py <plots collection folder>
"""
import json
import sys
from pathlib import Path


def _core(meta_path):
    from shapely.geometry import shape
    m = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    return shape(m["core_geometry"])


def crop_las(path, core):
    import laspy
    import numpy as np
    import shapely
    las = laspy.read(path)
    keep = shapely.contains_xy(core, np.asarray(las.x), np.asarray(las.y)) | \
        shapely.touches(core, shapely.points(np.asarray(las.x), np.asarray(las.y)))
    n_all, n_keep = len(las.points), int(keep.sum())
    if n_keep == n_all or n_keep == 0:
        return n_all, n_all
    las.points = las.points[keep]
    las.update_header()
    tmp = path.with_name(f".{path.name}.crop{path.suffix}")
    las.write(tmp)
    tmp.replace(path)
    return n_all, n_keep


def fill_voids(path, core):
    """Fill every empty cell inside the plot core with the value of its nearest valid cell."""
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from scipy.ndimage import distance_transform_edt
    with rasterio.open(path) as src:
        prof = src.profile.copy()
        arr = src.read(1)
        nod = src.nodata
        tr = src.transform
    bad = ~np.isfinite(arr) if nod is None else (~np.isfinite(arr) | (arr == nod))
    inside = geometry_mask([core.__geo_interface__], out_shape=arr.shape, transform=tr, invert=True, all_touched=True)
    holes = bad & inside
    if not holes.any() or bad.all():
        return 0
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)   # nearest valid cell
    out = arr.copy()
    out[holes] = arr[idx[0][holes], idx[1][holes]]
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(out, 1)
    return int(holes.sum())


def main(root):
    root = Path(root)
    man = json.loads((root / "plots_manifest.json").read_text(encoding="utf-8"))
    for rec in man["plots"]:
        name = rec["plot_name"]
        try:
            core = _core(root / rec["metadata"])
        except Exception as e:                         # noqa: BLE001
            print(f"[finalize] {name}: no core geometry ({e})", flush=True)
            continue
        for las in (root / "FAST_GC").glob(f"{name}.la[sz]") if (root / "FAST_GC").is_dir() else []:
            a, b = crop_las(las, core)
            print(f"[finalize] {name}: point cloud cropped to the plot, {a} -> {b} points", flush=True)
        for prod in sorted(root.glob("FAST_*")):
            if not prod.is_dir():
                continue
            for tif in sorted(prod.rglob(f"{name}.tif")):
                n = fill_voids(tif, core)
                rel = tif.parent.relative_to(root).as_posix()
                print(f"[finalize] {name}: {rel}: {n} empty cells filled (nearest neighbour)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
