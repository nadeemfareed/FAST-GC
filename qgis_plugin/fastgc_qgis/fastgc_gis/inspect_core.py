"""Transect / polygon extraction and tree region growing. Runs with the *engine's* Python
(needs laspy, numpy, scipy, shapely) so QGIS' own Python never needs those packages.

Usage: python inspect_core.py <spec.json>
spec: {file, kind: "line"|"polygon", vertices: [[x, y], ...], width, grow: bool, margin, min_height, voxel,
       out_npz, out_json, save_las (optional), max_points}
Writes <out_npz> (x, y, z, cls, hag, tree, core) and <out_json> (summary, trees).
"""
import json
import sys
from pathlib import Path

import numpy as np


def _get_dynload():
    """``_dynload``, however this module got loaded: a real relative import when running inside the
    fastgc_gis package, or a direct file load when running as a standalone script/subprocess
    (``python inspect_core.py <spec.json>``), where a relative import has no parent package to
    resolve against and raises ImportError."""
    try:
        from . import _dynload
        return _dynload
    except ImportError:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_dynload", str(Path(__file__).parent / "_dynload.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _geometry(spec):
    from shapely.geometry import LineString, MultiPolygon, Polygon
    if spec["kind"] == "polygons":
        # several separate rings at once -- e.g. several crowns selected by click/ctrl-click or by a
        # "Select by Location" line/polygon against the crowns layer -- rather than one drawn shape. Kept as a
        # distinct kind (not folded into "polygon") because every downstream use of this geometry here
        # (buffer().bounds for the read box, shapely.contains_xy for "core") already works unchanged on a
        # MultiPolygon; only the two things that assume one single ring -- orbit/profile's own outline overlay --
        # need to know not to try drawing it as one, which they handle by kind, not by shape.
        rings = [[tuple(map(float, p)) for p in ring] for ring in spec["vertices"]]
        return MultiPolygon([Polygon(r).buffer(0) for r in rings if len(r) >= 3]).buffer(0)
    v = [tuple(map(float, p)) for p in spec["vertices"]]
    if spec["kind"] == "polygon":
        return Polygon(v).buffer(0)
    return LineString(v).buffer(float(spec.get("width", 1.0)) / 2.0, cap_style=2, join_style=2)


def _read(path, bbox, chunk=2_000_000):
    """All points of ``path`` inside bbox as a structured array (full record, so it can be re-saved)."""
    import laspy
    parts = []
    xmin, ymin, xmax, ymax = bbox
    with laspy.open(path) as f:
        hdr = f.header
        for ch in f.chunk_iterator(chunk):
            x, y = np.asarray(ch.x), np.asarray(ch.y)
            m = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
            if m.any():
                parts.append(ch.array[m])
    arr = np.concatenate(parts) if parts else None
    return hdr, arr


def _height_above_ground(x, y, z, cls):
    from scipy.spatial import cKDTree
    g = cls == 2
    if g.sum() >= 3:
        tree = cKDTree(np.c_[x[g], y[g]])
        d, i = tree.query(np.c_[x, y], k=min(3, int(g.sum())))
        d = np.maximum(d, 1e-3)
        w = 1.0 / d
        gz = (z[g][i] * w).sum(axis=1) / w.sum(axis=1)
        return (z - gz).astype("float32"), True
    return (z - z.min()).astype("float32"), False


def _grow_trees(x, y, z, hag, core, min_height, voxel):
    """Connected-component region growing on a voxel grid of the vegetation; keeps every component that touches
    the transect, i.e. whole trees rather than only the slice inside the transect."""
    from scipy import ndimage as ndi
    veg = hag >= min_height
    tree = np.zeros(len(x), dtype="int32")
    if not (veg & core).any():
        return tree
    ix = np.floor((x - x.min()) / voxel).astype(np.int64)
    iy = np.floor((y - y.min()) / voxel).astype(np.int64)
    iz = np.floor((z - z.min()) / voxel).astype(np.int64)
    shape = (ix.max() + 3, iy.max() + 3, iz.max() + 3)
    grid = np.zeros(shape, dtype=bool)
    grid[ix[veg] + 1, iy[veg] + 1, iz[veg] + 1] = True
    bridged = ndi.binary_dilation(grid, structure=np.ones((3, 3, 3), bool), iterations=1)     # close gaps <= 1 voxel
    lab, n = ndi.label(bridged, structure=np.ones((3, 3, 3), bool))
    pl = np.zeros(len(x), dtype=np.int64)
    pl[veg] = lab[ix[veg] + 1, iy[veg] + 1, iz[veg] + 1]
    seeds = np.unique(pl[veg & core])
    seeds = seeds[seeds > 0]
    if not len(seeds):
        return tree
    # number the trees from the start of the transect (by the x/y of their highest point along first axis)
    order = []
    for s in seeds:
        m = pl == s
        top = np.argmax(np.where(m, hag, -1e9))
        order.append((s, x[top], y[top]))
    order.sort(key=lambda t: (t[1], t[2]))
    for k, (s, _, _) in enumerate(order, 1):
        tree[pl == s] = k
    return tree


def _grow_waveform(x, y, hag, cls, geom, min_h, margin):
    """Waveform segmentation of the non-ground points; returns tree ids (0 = none) for every point, keeping only the
    trees that have a point inside the drawn geometry. Needs the points normalised (height above ground)."""
    import shapely
    tw = _get_dynload().load(Path(__file__).parent, "treewave")
    veg = (hag >= min_h) & (cls != 2)
    ids = np.zeros(len(x), "int32")
    if veg.sum() < 10:
        return ids
    lab, _st = tw.segment(x[veg], y[veg], hag[veg], min_height=min_h)
    ids[veg] = lab
    inside = shapely.contains_xy(geom, x, y)
    keep = np.unique(ids[inside & (ids > 0)])
    out = np.zeros(len(x), "int32")
    for new, k in enumerate(keep, 1):
        out[ids == k] = new
    return out


def find_chm(las_path):
    """The CHM raster that belongs to a FAST-GC point cloud, if the run produced one (None otherwise)."""
    p = Path(las_path)
    for base in [p.parent, p.parent.parent, p.parent.parent.parent]:
        for chm in (base / "FAST_CHM", base.parent / "FAST_CHM"):
            if chm.is_dir():
                same = sorted(chm.rglob(p.stem + ".tif")) or sorted(chm.rglob(p.stem.replace("Merged", "") + "*.tif"))
                if same:
                    return str(same[0])
                tifs = sorted(chm.rglob("*.tif"))
                if len(tifs) == 1:
                    return str(tifs[0])
    return None


def _has_tree_id(path):
    """Cheap check (header only, no point data read) for whether a LAS/LAZ already carries tree_id -- the
    waveform tool writes it straight onto FAST_NORMALIZED.las / FAST_GC.las, not a separate file, so finding the
    run's tree data means finding the sibling that actually has the dimension, not matching a filename pattern."""
    import laspy
    try:
        with laspy.open(path) as rd:
            return "tree_id" in rd.header.point_format.dimension_names
    except Exception:                                      # noqa: BLE001
        return False


def find_treeclouds(las_path):
    """The FAST_NORMALIZED.las / FAST_GC.las file(s) the waveform tool has already tagged with tree_id, for a
    cloud other than the one the caller is directly inspecting (see run(): if the inspected file itself carries
    tree_id, this isn't even called)."""
    p = Path(las_path)
    found = []
    for base in [p.parent, p.parent.parent, p.parent.parent.parent]:
        candidates = []
        for name in ("FAST_NORMALIZED", "FAST_GC"):
            for d in (base / name, base.parent / name):
                if d.is_dir():
                    candidates += list(d.rglob("*.la[sz]"))
        for tdir in base.glob("*_tiles"):
            for m in tdir.glob("Merged_*"):
                candidates += list(m.glob("*.la[sz]"))
        found += [str(f) for f in candidates if _has_tree_id(f)]
        if found:
            break
    return sorted(set(found))


def _grow_from_treeclouds(files, x, y, core, bbox):
    """Tree ids written by the tree-clouds product, matched to the inspected points by their X/Y position.
    The ids are kept as they are in the product (and its CSV); only trees that touch the selection are returned."""
    from scipy.spatial import cKDTree
    tx, ty, tid = [], [], []
    for f in files:
        try:
            hdr, rec = _read(f, bbox)
        except Exception:                                 # noqa: BLE001
            continue
        if rec is None or not len(rec) or "tree_id" not in rec.dtype.names:
            continue
        m = rec["tree_id"] > 0
        if m.any():
            tx.append(rec["X"][m] * hdr.scales[0] + hdr.offsets[0]); ty.append(rec["Y"][m] * hdr.scales[1] + hdr.offsets[1])
            tid.append(rec["tree_id"][m].astype("int64"))
    if not tid:
        raise ValueError("no tree clouds under the selection")
    tx, ty, tid = np.concatenate(tx), np.concatenate(ty), np.concatenate(tid)
    d, i = cKDTree(np.column_stack([tx, ty])).query(np.column_stack([x, y]), distance_upper_bound=0.02)
    out = np.zeros(len(x), "int64")
    hit = np.isfinite(d)
    out[hit] = tid[i[hit]]
    keep = np.unique(out[core & (out > 0)])
    out[~np.isin(out, keep)] = 0
    return out.astype("int32")


def _grow_from_chm(chm_path, x, y, hag, core, min_height):
    """Region growing on the canopy height model: 8-connected cells >= min_height that touch the transect.
    Every point above ground that falls into such a cell belongs to that tree."""
    import rasterio
    from scipy import ndimage as ndi
    with rasterio.open(chm_path) as src:
        arr = src.read(1).astype("float32")
        tr, nod = src.transform, src.nodata
    good = np.isfinite(arr) if nod is None else (np.isfinite(arr) & (arr != nod))
    veg = good & (arr >= min_height)
    lab, _n = ndi.label(veg, structure=np.ones((3, 3), bool))
    col = np.floor((x - tr.c) / tr.a).astype(np.int64)
    row = np.floor((y - tr.f) / tr.e).astype(np.int64)
    inside = (col >= 0) & (col < arr.shape[1]) & (row >= 0) & (row < arr.shape[0])
    pl = np.zeros(len(x), dtype=np.int64)
    pl[inside] = lab[row[inside], col[inside]]
    pl[hag < min_height] = 0
    seeds = np.unique(pl[core & (pl > 0)])
    tree = np.zeros(len(x), dtype="int32")
    order = []
    for sd in seeds:
        m = pl == sd
        top = np.argmax(np.where(m, hag, -1e9))
        order.append((sd, x[top], y[top]))
    order.sort(key=lambda t: (t[1], t[2]))
    for k, (sd, _, _) in enumerate(order, 1):
        tree[pl == sd] = k
    return tree


def _tree_stats(x, y, h):
    mod = _get_dynload().load(Path(__file__).parent, "treemetrics")
    s = mod.tree_stats(x, y, h)
    s.pop("height_m", None)                              # the tree's own height is already reported
    # conservative add-on diagnostic, on top of the stable segmentation: does the crown stay a single round blob
    # all the way down, or split into two lobes (evidence this id is really two touching crowns)? Only the
    # descending-circle half of the full singularity check runs here (the Gaussian split/merge check needs the
    # whole tile, which an ad-hoc inspect selection does not have), so it is reported on its own.
    try:
        s.update(mod.descending_circle(x, y, h))
    except Exception:                                    # noqa: BLE001  never fail the inspect view over a diagnostic
        pass
    # another read-only add-on: a dense sensor occasionally registers a real stem return through the canopy. Does
    # not affect segmentation in any way -- see treemetrics.stem_evidence for what it actually checks.
    try:
        s.update(mod.stem_evidence(x, y, h))
    except Exception:                                    # noqa: BLE001  never fail the inspect view over a diagnostic
        pass
    return s


def run(spec):
    geom = _geometry(spec)
    margin = float(spec.get("margin", 15.0)) if spec.get("grow", True) else 0.0
    minx, miny, maxx, maxy = geom.buffer(margin).bounds
    hdr, rec = _read(spec["file"], (minx, miny, maxx, maxy))
    if rec is None or not len(rec):
        raise ValueError("No points found under the drawn line or polygon. Check that you drew it on this dataset.")
    sc, off = hdr.scales, hdr.offsets
    x = rec["X"] * sc[0] + off[0]
    y = rec["Y"] * sc[1] + off[1]
    z = rec["Z"] * sc[2] + off[2]
    names = rec.dtype.names
    if "classification" in names:                       # point formats 6+
        cls = rec["classification"].astype("uint8")
    elif "raw_classification" in names:                 # formats 0-5: low 5 bits
        cls = (rec["raw_classification"] & 31).astype("uint8")
    else:
        cls = np.zeros(len(x), "uint8")
    import shapely
    core = shapely.contains_xy(geom, x, y)
    hag, have_ground = _height_above_ground(x, y, z, cls)
    min_h = float(spec.get("min_height", 1.0))
    source = "none"
    tree = np.zeros(len(x), "int32")
    if spec.get("grow", True):
        want = spec.get("grow_from", "auto")            # "points" | "chm" | "waveform" | "auto" (CHM when the run made one)
        if want in ("auto", "treeclouds"):                # the run's own tree clouds win over any re-segmentation
            if "tree_id" in names:
                # the waveform tool now writes tree_id straight onto FAST_NORMALIZED.las / FAST_GC.las themselves
                # (no separate tree-cloud file any more -- see treewave_product.py), so if the file the user is
                # already inspecting carries it, that's the run's own answer and no cross-file lookup is needed.
                # the read itself covers a generously padded box around the drawn selection (margin, above) so a
                # tree whose own top sits just outside the strict transect can still be grown in whole -- but every
                # tree_id in that whole padded box is NOT itself "on the transect": only the ids that actually have
                # a point inside the real, width-buffered corridor (core) belong here, exactly as the cross-file
                # path below already filters. Skipping this the way an earlier pass of this fast-path did pulls in
                # every tree anywhere near the file's whole extent, not just the ones the user's drawn line and
                # chosen width actually touch.
                tree = rec["tree_id"].astype("int32")
                keep_ids = np.unique(tree[core & (tree > 0)])
                tree[~np.isin(tree, keep_ids)] = 0
                source = "treeclouds" if tree.max() > 0 else "none"
            else:
                tcf = find_treeclouds(spec["file"])
                if tcf:
                    try:
                        tree = _grow_from_treeclouds(tcf, x, y, core, (minx, miny, maxx, maxy))
                        source = "treeclouds" if tree.max() > 0 else "none"
                    except Exception:                          # noqa: BLE001
                        tree, source = np.zeros(len(x), "int32"), "none"
            if source == "none" and want == "treeclouds":
                raise ValueError("No tree clouds found for this file. Run FAST-GC with the Tree clouds product ticked first.")
        if want == "waveform":
            tree, source = _grow_waveform(x, y, hag, cls, geom, min_h, margin), "waveform"
        chm = None if source in ("waveform", "treeclouds") else (spec.get("chm") or (find_chm(spec["file"]) if want in ("auto", "chm") else None))
        if source not in ("waveform", "treeclouds") and want != "points" and chm:
            try:
                tree, source = _grow_from_chm(chm, x, y, hag, core, min_h), "chm"
            except Exception:                           # noqa: BLE001  fall back to the points
                tree = np.zeros(len(x), "int32")
        if source == "none":
            tree, source = _grow_trees(x, y, z, hag, core, min_h, float(spec.get("voxel", 0.5))), "points"
    keep = core | (tree > 0)
    trees = []
    for k in (int(v) for v in np.unique(tree[tree > 0])):
        m = tree == k
        if not m.any():
            continue
        top = np.argmax(np.where(m, hag, -1e9))
        trees.append({"id": k, "height_m": float(hag[top]), "top_x": float(x[top]), "top_y": float(y[top]),
                      "top_z": float(z[top]), "points": int(m.sum()),
                      **_tree_stats(x[m], y[m], hag[m])})
    xs, ys, zs, cs, hs, ts, ks = x[keep], y[keep], z[keep], cls[keep], hag[keep], tree[keep], core[keep]
    if spec.get("save_las"):
        import laspy
        out = laspy.LasData(hdr)
        out.points = laspy.PackedPointRecord(rec[keep], hdr.point_format)
        out.write(spec["save_las"])
    cap = int(spec.get("max_points", 400_000))
    if len(xs) > cap:
        # Keep every tree point AND every classified-ground point in full -- a transect is read by eye, and a
        # randomly-subsampled ground looks exactly like a real void (a hole in the terrain), which is not
        # something this cap should ever manufacture. Only the leftover points (unclassified understory, noise,
        # anything that is neither part of a tree nor ground) get thinned to bring the total back under cap, so
        # the ground corridor around every tree stays complete and patch-free regardless of how busy the strip is.
        protect = (ts > 0) | (cs == 2)
        rng = np.random.default_rng(1)
        rest = ~protect
        room = cap - int(protect.sum())
        if room > 0 and rest.any():
            frac = room / int(rest.sum())
            sel = protect | (rest & (rng.random(len(xs)) < frac))
        else:
            sel = protect        # tree + ground points alone already fill (or exceed) the cap -- keep both whole
        xs, ys, zs, cs, hs, ts, ks = xs[sel], ys[sel], zs[sel], cs[sel], hs[sel], ts[sel], ks[sel]
    np.savez(spec["out_npz"], x=xs, y=ys, z=zs, cls=cs, hag=hs, tree=ts, core=ks)
    # "polygons" carries one ring per selected crown (nested), every other kind one flat list of points --
    # echoed back in the same shape it came in, not flattened, since the caller (InspectDialog) branches on
    # kind to decide how to draw it, not on the shape alone.
    if spec["kind"] == "polygons":
        out_vertices = [[list(map(float, p)) for p in ring] for ring in spec["vertices"]]
    else:
        out_vertices = [list(map(float, p)) for p in spec["vertices"]]
    summary = {"points_in_transect": int(core.sum()), "points_returned": int(len(xs)), "trees": trees,
               "have_ground": bool(have_ground), "grown_from": source, "area_m2": float(geom.area),
               "vertices": out_vertices, "kind": spec["kind"]}
    Path(spec["out_json"]).write_text(json.dumps(summary), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    r = run(s)
    print(f"[inspect] {r['points_in_transect']} points in the {r['kind']}, {len(r['trees'])} tree(s) "
          f"(grown from {r['grown_from']})", flush=True)
