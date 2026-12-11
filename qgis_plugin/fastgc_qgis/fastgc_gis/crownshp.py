"""Writes each run's tree crowns as a real ESRI Shapefile (``*_crowns.shp``) alongside the existing
``*_trees.csv``, so the crowns are a normal clickable vector layer in QGIS -- not just a table of centroids.
Once loaded, QGIS's own selection tools already do everything asked of this layer: click a crown to select it,
ctrl/shift-click or rubber-band for several at once, and "Select by Location" with a line or polygon layer and
the "touches" or "intersects"/"contains" predicate to pick every crown a drawn transect crosses or encloses --
none of that needs plugin code, only a real polygon layer with one feature per tree.

No shapefile library is bundled or required: ``numpy``, already a hard dependency of this package, is enough
to write the handful of binary records the format needs (big-endian file header, little-endian record bodies),
and the attribute table (``.dbf``) is plain fixed-width text fields -- both are long-stable, simple formats and
not worth a dependency for. A ``.prj`` sidecar is written only when a WKT CRS is available, exactly like the
existing ``_cdm.tif``/``cdm.py`` convention in this package.

Each tree's crown is the convex hull of its own (x, y) points -- not an alpha shape or density contour -- matching
the ``crown_max_radius_m`` metric already reported per tree in the CSV (also a convex measure) so the polygon
area and the existing radius column describe the same footprint, not two different ones. A convex hull slightly
overstates a concave or lobed crown's true outline, which matters for area-based analysis but not for the
select-a-tree use this layer is for.
"""
import struct
from pathlib import Path

import numpy as np

# Every metric the *_trees.csv carries for a tree, not just a curated subset -- the crown layer is meant to be
# usable on its own (click a crown, read everything off it in the attribute table) without a join back to the
# CSV. Field names are truncated/abbreviated to fit the DBF format's 10-character limit; the mapping from each
# CSV column to its shapefile field name lives in CSV_TO_FIELD below, which treewave_product.py uses to build
# each tree's attribute dict straight from its CSV row, so the two never drift apart silently.
FIELDS = [
    ("tree_id", "N", 10, 0),
    ("story", "N", 4, 0),
    ("top_x", "F", 12, 3),
    ("top_y", "F", 12, 3),
    ("height_m", "F", 12, 2),
    ("points", "N", 10, 0),
    ("crwn_base", "F", 10, 2),
    ("crwn_len", "F", 10, 2),
    ("crwn_diam", "F", 10, 2),
    ("crwn_wmax", "F", 10, 2),
    ("crwn_wx", "F", 10, 2),
    ("crwn_wy", "F", 10, 2),
    ("crown_rad", "F", 12, 2),
    ("crwn_area", "F", 14, 2),
    ("crwn_vol", "F", 14, 2),
    ("crwn_shape", "C", 10, 0),
    ("shape_rmse", "F", 10, 3),
    ("prof_pbase", "F", 10, 3),
    ("prof_ptop", "F", 10, 3),
    ("prof_sigma", "F", 10, 3),
    ("stem_seen", "C", 4, 0),
    ("cbaseprof", "F", 10, 2),
    ("base_x", "F", 12, 3),
    ("base_y", "F", 12, 3),
    ("lean_m", "F", 10, 2),
    ("seg_check", "C", 10, 0),
    ("seg_partnr", "N", 10, 0),
    ("seg_bicgn", "F", 10, 1),
    ("desc_circ", "F", 10, 3),
    ("neck_ht_m", "F", 10, 2),
    ("sing_score", "F", 10, 3),
    ("stem_evid", "C", 10, 0),
    ("stem_pts", "N", 8, 0),
    ("ladder_n", "N", 6, 0),
    ("ladder_rch", "F", 10, 2),
    ("lowret_run", "N", 6, 0),
    ("lowret_rch", "F", 10, 2),
    ("crn_class", "C", 12, 0),
    ("loc_class", "C", 12, 0),
]

# CSV header column -> this shapefile's (truncated) field name, for every column this layer carries. Columns the
# CSV has but this layer doesn't (there are none at present -- this is a full mirror) would simply be left out
# of both FIELDS and this map.
CSV_TO_FIELD = {
    "tree_id": "tree_id", "story": "story", "top_x": "top_x", "top_y": "top_y", "height_m": "height_m",
    "points": "points", "crown_base_m": "crwn_base", "crown_length_m": "crwn_len",
    "crown_diameter_m": "crwn_diam", "crown_width_max_m": "crwn_wmax", "crown_width_x_m": "crwn_wx",
    "crown_width_y_m": "crwn_wy", "crown_max_radius_m": "crown_rad", "crown_area_m2": "crwn_area",
    "crown_volume_m3": "crwn_vol", "crown_shape": "crwn_shape", "shape_rmse_m": "shape_rmse",
    "profile_p_base": "prof_pbase", "profile_p_top": "prof_ptop", "profile_sigma_max_m": "prof_sigma",
    "stem_seen": "stem_seen", "crown_base_profile_m": "cbaseprof", "base_x": "base_x", "base_y": "base_y",
    "lean_m": "lean_m", "seg_check": "seg_check", "seg_partner": "seg_partnr", "seg_bic_gain": "seg_bicgn",
    "descending_circle_score": "desc_circ", "neck_height_m": "neck_ht_m", "singularity_score": "sing_score",
    "stem_evidence": "stem_evid", "stem_points": "stem_pts", "stem_ladder_n": "ladder_n",
    "stem_ladder_reach_m": "ladder_rch", "stem_lowreturn_run": "lowret_run",
    "stem_lowreturn_reach_m": "lowret_rch", "crown_class": "crn_class", "local_crown_class": "loc_class",
}


def attrs_from_csv_row(row_dict):
    """Builds one tree's FIELDS-keyed attribute dict straight from its ``*_trees.csv`` row (a ``{csv_column:
    value}`` dict, e.g. from ``dict(zip(header, row))``) -- the single place that maps CSV columns onto this
    shapefile's field names, so crownshp.py's FIELDS and the CSV can never silently drift apart."""
    return {field: row_dict.get(csv_col) for csv_col, field in CSV_TO_FIELD.items()}


def crown_polygons(x, y, tree_ids, attrs_by_id, min_points=3):
    """Builds one convex-hull polygon per tree id in ``attrs_by_id`` (``{tree_id: {...FIELDS keys...}}``).

    Trees with fewer than ``min_points`` distinct (x, y) locations (a convex hull needs 3 non-collinear points)
    are skipped rather than guessed at with a degenerate shape -- logged by the caller via the returned skip
    count, not raised, since one odd tree should never fail the whole run's output.

    Returns ``(records, n_skipped)`` where each record is ``(ring_xy, attrs)``, ``ring_xy`` a closed
    ``[(x, y), ...]`` list (first point repeated last, as the shapefile polygon format requires).
    """
    from scipy.spatial import ConvexHull, QhullError

    records = []
    skipped = 0
    for k, attrs in attrs_by_id.items():
        m = tree_ids == k
        if not m.any():
            skipped += 1
            continue
        pts = np.column_stack([x[m], y[m]])
        pts = np.unique(pts, axis=0)
        if len(pts) < min_points:
            skipped += 1
            continue
        try:
            hull = ConvexHull(pts)
        except QhullError:                                   # all points collinear: no 2-D hull exists
            skipped += 1
            continue
        ring = pts[hull.vertices]
        ring = np.vstack([ring, ring[0]])                     # close the ring
        signed_area = np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1])
        if signed_area > 0:                                   # ESRI shapefile spec: outer rings must be clockwise;
            ring = ring[::-1]                                 # ConvexHull returns them counter-clockwise
        records.append((ring, attrs))
    return records, skipped


def _dbf_field_header(name, typ, length, decimals):
    nm = name.encode("ascii")[:10].ljust(11, b"\x00")
    return nm + typ.encode("ascii") + b"\x00" * 4 + bytes([length]) + bytes([decimals]) + b"\x00" * 14


def _dbf_value(v, typ, length, decimals):
    blank = v is None or (isinstance(v, str) and v.strip() == "")    # tree_stats() reports "no value" as "" (NaN,
    if typ == "N":                                                   # not-applicable), same as a missing value here
        s = "" if blank else str(int(round(float(v))))
    elif typ == "F":
        s = "" if blank else f"{float(v):.{decimals}f}"
    else:
        s = "" if v is None else str(v)
    return s.encode("ascii", "replace")[:length].rjust(length) if typ in ("N", "F") else \
        s.encode("ascii", "replace")[:length].ljust(length)


def write_crowns_shp(records, out_path, crs_wkt=None):
    """Writes ``out_path`` (.shp) plus its required .shx and .dbf siblings, and a .prj when ``crs_wkt`` is given.

    ``records`` is the ``records`` list from :func:`crown_polygons`. Writes nothing (no empty shapefile) and
    returns ``False`` when ``records`` is empty, since an empty .shp/.dbf pair is more likely to confuse a user
    (an apparently-present but unopenable/empty layer) than simply not producing the file that run.
    """
    if not records:
        return False
    out_path = Path(out_path)
    shp_path = out_path.with_suffix(".shp")
    shx_path = out_path.with_suffix(".shx")
    dbf_path = out_path.with_suffix(".dbf")

    xs = np.concatenate([r[0][:, 0] for r in records])
    ys = np.concatenate([r[0][:, 1] for r in records])
    bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    shp_records = []     # (content_bytes,) per feature, built first so the header lengths are known up front
    for ring, _attrs in records:
        n = len(ring)
        rbbox = bbox_ring(ring)
        parts = struct.pack("<i", 0)
        points = b"".join(struct.pack("<dd", px, py) for px, py in ring)
        content = struct.pack("<i4dii", 5, *rbbox, 1, n) + parts + points
        shp_records.append(content)

    with open(shp_path, "wb") as f, open(shx_path, "wb") as fx:
        total_shp_len = 50 + sum(4 + len(c) // 2 for c in shp_records)   # words, per the format's own unit
        _write_main_header(f, total_shp_len, 5, bbox)
        _write_main_header(fx, 50 + 4 * len(shp_records), 5, bbox)
        offset_words = 50
        for i, content in enumerate(shp_records, start=1):
            rec_len_words = len(content) // 2
            f.write(struct.pack(">ii", i, rec_len_words))
            f.write(content)
            fx.write(struct.pack(">ii", offset_words, rec_len_words))
            offset_words += 4 + rec_len_words

    with open(dbf_path, "wb") as f:
        n = len(records)
        header_len = 32 + 32 * len(FIELDS) + 1
        rec_len = 1 + sum(length for _n, _t, length, _d in FIELDS)
        f.write(struct.pack("<BBBBIHH20x", 3, 26, 1, 1, n, header_len, rec_len))
        for name, typ, length, dec in FIELDS:
            f.write(_dbf_field_header(name, typ, length, dec))
        f.write(b"\r")
        for _ring, attrs in records:
            f.write(b" ")
            for name, typ, length, dec in FIELDS:
                f.write(_dbf_value(attrs.get(name), typ, length, dec))
        f.write(b"\x1a")

    if crs_wkt:
        out_path.with_suffix(".prj").write_text(crs_wkt, encoding="ascii", errors="replace")
    return True


def bbox_ring(ring):
    return (float(ring[:, 0].min()), float(ring[:, 1].min()), float(ring[:, 0].max()), float(ring[:, 1].max()))


def _write_main_header(f, file_len_words, shape_type, bbox):
    f.write(struct.pack(">6i", 9994, 0, 0, 0, 0, 0))
    f.write(struct.pack(">i", file_len_words))
    f.write(struct.pack("<ii", 1000, shape_type))
    f.write(struct.pack("<4d", *bbox))
    f.write(struct.pack("<4d", 0.0, 0.0, 0.0, 0.0))        # Z/M ranges, unused (2-D crowns)
