"""FAST_TREEWAVE stage: waveform tree segmentation of a height-normalised point cloud.

Reads the normalised clouds of a FAST-GC run, segments the vegetation tile by tile (a tree
belongs to the tile that holds its top, so trees crossing a tile edge stay whole), and writes
three extra dimensions -- ``tree_id`` (0 = not a tree), ``story`` (1 canopy, 2 understory) and
``stem_ladder_n`` (0/1/2, the stem-ladder pass's own confirmed-stem count for that tree -- see
``treewave_algo.refine_by_stems``) -- directly onto the run's own FAST_NORMALIZED.las (what
segmentation actually ran on) and, where the naming convention finds one beside it, the matching
FAST_GC.las. No separate tree-cloud file is created: that would be a third copy of every point
just to carry three small columns. Everything richer than those three columns (height, crown
metrics, singularity score, stem evidence, ...) goes in a CSV of the trees instead, once, not
per point.

Ported from the FAST-GC QGIS/CloudCompare plugin (``treewave_product.py``), where this method was
prototyped and benchmarked before being formalised here. The only behavioural change from that
prototype is import wiring (plain relative imports -- this module is always loaded as part of the
installed ``fastgc`` package, never run as a standalone script, so the dual-mode dynamic loader the
plugin-side copy needed is not used here).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Callable, Optional

import laspy
import numpy as np

from . import cdm as cm
from . import crownshp as cs
from . import treemetrics as tm
from . import treewave_algo as tw


def find_normalized(run, sensor: str = ""):
    """Normalised clouds of a run: merged ones when present, else the per-tile ones (``--file``/an
    explicit path bypasses this)."""
    run = Path(run)
    roots = [run] + [p for p in run.glob("*_tiles")]
    merged, tiles = [], []
    for r in roots:
        for f in r.rglob("*.la[sz]"):
            low = f.as_posix().lower()
            if "normalized" not in low or "treewave" in low:
                continue
            if any(part.lower().startswith("_previous") for part in f.relative_to(run).parts[:-1]
                   if f.is_relative_to(run)):
                continue                                         # kept results of an earlier run are not this run's cloud
            (merged if "merged_" in low or r is run and "processed_" not in low else tiles).append(f)
    seen, out = set(), []
    for f in sorted(merged) or sorted(tiles):                   # the same cloud can sit in two folders: use it once
        if f.name not in seen:
            seen.add(f.name)
            out.append(f)
    return out


def _strip_copc(header):
    """Remove the COPC records (info VLR, hierarchy EVLR) from a header that will be written as a plain LAS/LAZ."""
    for name in ("vlrs", "evlrs"):
        lst = getattr(header, name, None)
        if lst is None:
            continue
        for v in [v for v in lst if str(getattr(v, "user_id", "")).lower() == "copc"]:
            lst.remove(v)


def _write_plot(x, y, h, tree, png, title):
    """Overview figure through Qt (PySide6, offscreen). Installs PySide6 into this Python the first time if missing."""
    import subprocess
    import sys
    from . import treemaps
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6 import QtGui  # noqa: F401
    except ImportError:
        print("  installing PySide6 for the plot figure (first time only) ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "PySide6-Essentials"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("PySide6 could not be installed: " + (r.stderr or "")[-200:])
        from PySide6 import QtGui  # noqa: F401
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication([])  # noqa: F841
    keep = tree > 0
    sel = keep | (np.arange(len(x)) % 3 == 0)                   # trees in full, the rest thinned for the picture
    return treemaps.plot_overview(x[sel], y[sel], h[sel], tree[sel], png, title=title)


def segment_file(path, out_csv, min_height: float = 1.0, prominence: float = 0.0, tile: float = 60.0,
                 buffer: float = 6.0, log: Callable[[str], None] = print, method: str = "wave",
                 plots: bool = False, cdm: bool = False, res: float = 1.0, understory: bool = False,
                 refine: bool = True) -> int:
    """Segment one normalised point cloud into trees. Returns the number of trees found."""
    with laspy.open(path) as rd:
        hdr = rd.header
        n_total = hdr.point_count
        xs, ys, hs, where = [], [], [], []
        gxs, gys, ghs = [], [], []                        # ground returns, kept only for the void-corroboration check
        sxs, sys_, shs = [], [], []                        # every low return regardless of classification, kept
                                                            # only for stem detection -- segment()'s own min_height
                                                            # filter (below) excludes real stem returns from the
                                                            # tree ids entirely, so the merge-correction pass needs
                                                            # this separate, unfiltered low-point set to see them
        pos = 0
        for pts in rd.chunk_iterator(2_000_000):
            h = np.asarray(pts.z, dtype=np.float32)
            m = h >= min_height
            low = h < 10.0
            try:
                cls = np.asarray(pts.classification)
                m &= cls != 2                                       # ground is not vegetation
                gm = (cls == 2) & (h < 1.0)
            except Exception:                                       # noqa: BLE001
                gm = h < 0.3                                         # no classification: low points stand in for ground
            if m.any():
                xs.append(np.asarray(pts.x)[m]); ys.append(np.asarray(pts.y)[m]); hs.append(h[m])
                where.append(np.nonzero(m)[0] + pos)
            if gm.any():
                gxs.append(np.asarray(pts.x)[gm]); gys.append(np.asarray(pts.y)[gm]); ghs.append(h[gm])
            if low.any():
                sxs.append(np.asarray(pts.x)[low]); sys_.append(np.asarray(pts.y)[low]); shs.append(h[low])
            pos += len(pts)
    if not xs:
        log(f"  no vegetation above {min_height} m in {Path(path).name}")
        return 0
    x, y, h, where = (np.concatenate(a) for a in (xs, ys, hs, where))
    ground_xyz = (np.concatenate(gxs), np.concatenate(gys), np.concatenate(ghs)) if gxs else None
    stem_xyz = (np.concatenate(sxs), np.concatenate(sys_), np.concatenate(shs)) if sxs else None
    cell_a, sep_a, prom_a = tw.auto_scale(x, y, h, min_height)
    if prominence and prominence > 0:
        prom_a = float(prominence)
    log(f"  crest scale from point density: cell {cell_a} m, separation {sep_a} m, prominence {prom_a} m")
    tree = np.zeros(len(x), np.int32)
    story = np.zeros(len(x), np.int8)
    x0, y0 = float(x.min()), float(y.min())
    tx = np.floor((x - x0) / tile).astype(np.int64)
    ty = np.floor((y - y0) / tile).astype(np.int64)
    nxt = 1
    for cx in range(int(tx.max()) + 1):
        for cy in range(int(ty.max()) + 1):
            core = (tx == cx) & (ty == cy)
            if not core.any():
                continue
            lo_x, lo_y = x0 + cx * tile - buffer, y0 + cy * tile - buffer
            sel = np.nonzero((x >= lo_x) & (x < lo_x + tile + 2 * buffer) & (y >= lo_y) & (y < lo_y + tile + 2 * buffer))[0]
            ids, st = tw.segment(x[sel], y[sel], h[sel], min_height=min_height, cell=cell_a, min_sep=sep_a,
                                 min_prominence=prom_a, understory=understory, method=method)
            for k in np.unique(ids[ids > 0]):
                m = ids == k
                top = np.argmax(np.where(m, h[sel], -1e9))
                if not core[sel[top]]:
                    continue                                      # the tile that holds the top owns the tree
                free = m & (tree[sel] == 0)
                if free.sum() < 8:
                    continue
                tree[sel[free]] = nxt
                story[sel[free]] = st[m][0]
                nxt += 1
        log(f"  tile {cx + 1}/{int(tx.max()) + 1} x {cy + 1}/{int(ty.max()) + 1}: {nxt - 1} trees so far")
    rows = []
    sings = []
    stem_report: dict = {}      # filled below only when stem_xyz exists; stays empty (not undefined) otherwise,
                                 # so every tree's row can look it up unconditionally
    try:
        chk = tw.check_segmentation(x, y, h, tree, story)
    except Exception as e:                                         # noqa: BLE001  the check must never fail the run
        log(f"  segmentation check skipped: {e}")
        chk = {}
    nm = sum(1 for v in chk.values() if v[0] == "merge?"); ns = sum(1 for v in chk.values() if v[0] == "split?")
    log(f"  Gaussian check: {len(chk) - nm - ns} trees ok, {ns} possibly under-segmented (split?), "
        f"{nm} possibly over-segmented (merge?)")
    if refine:
        try:
            tree, refine_report = tw.refine_fused(x, y, h, tree, min_height=min_height, chk=chk, ground=ground_xyz,
                                                   stem_points=stem_xyz)
            n_split = sum(1 for v in refine_report.values() if v["flag"] == "split")
            n_stem_kept = sum(1 for v in refine_report.values()
                               if v["flag"] == "kept" and v.get("stems") and len(v["stems"]) == 1)
            if n_split:
                log(f"  re-detection pass: {n_split} called-in tree(s) resolved into separate crowns "
                    f"(of {len(refine_report)} called in)")
                nxt = int(tree.max()) + 1                           # new ids may run past the old maximum
                chk = tw.check_segmentation(x, y, h, tree, story)
            if n_stem_kept:
                log(f"  re-detection pass: {n_stem_kept} called-in tree(s) kept as one crown -- a single real stem "
                    f"under a lumpy canopy, not two trees")
        except Exception as e:                                     # noqa: BLE001  never fail the run over a diagnostic pass
            log(f"  re-detection pass skipped: {e}")
        try:
            tree, merge_report = tw.refine_merged(x, y, h, tree, chk=chk, stem_points=stem_xyz)
            n_merged = sum(1 for v in merge_report.values() if v["flag"] == "merged")
            if n_merged:
                log(f"  merge-correction pass: {n_merged} pair(s) confirmed as one crown by a genuine stem count "
                    f"(of {len(merge_report)} flagged pairs)")
                chk = tw.check_segmentation(x, y, h, tree, story)
        except Exception as e:                                     # noqa: BLE001  never fail the run over a diagnostic pass
            log(f"  merge-correction pass skipped: {e}")
        if stem_xyz is not None:
            try:
                tree, stem_report = tw.refine_by_stems(x, y, h, tree, stem_xyz)
                n_stem_split = sum(1 for v in stem_report.values() if v["flag"] == "split")
                n_stem_kept2 = sum(1 for v in stem_report.values() if v["flag"] == "kept" and v.get("stems"))
                if n_stem_split:
                    log(f"  stem-ladder pass: {n_stem_split} tree(s) split by a direct stem count under their own "
                        f"crown -- a fusion the canopy shape alone never flagged")
                    nxt = int(tree.max()) + 1                        # the split trees' new ids may run past nxt
                    chk = tw.check_segmentation(x, y, h, tree, story)
                if n_stem_kept2:
                    log(f"  stem-ladder pass: {n_stem_kept2} tree(s) corroborated by their own stem evidence "
                        f"(one trunk confirmed, crown left as-is)")
            except Exception as e:                                 # noqa: BLE001  never fail the run over a diagnostic pass
                log(f"  stem-ladder pass skipped: {e}")
    ladder_n_by_tree: dict = {}
    ladder_reach_by_tree: dict = {}
    strat_ids, strat_x, strat_y, strat_h, strat_r, strat_pts = [], [], [], [], [], []
    for k in range(1, nxt):
        m = tree == k
        if not m.any():
            continue
        top = int(np.argmax(np.where(m, h, -1e9)))
        st = tm.tree_stats(x[m], y[m], h[m])
        flag, partner, gain = chk.get(k, ("", 0, 0.0))
        dc = tm.descending_circle(x[m], y[m], h[m])
        sing = tm.singularity_score(flag, gain, dc["descending_circle_score"])
        try:
            stem = tm.stem_evidence(x[m], y[m], h[m])
        except Exception:                                   # noqa: BLE001  never fail the run over a diagnostic
            stem = {"stem_evidence": "", "stem_points": 0}
        ladder = stem_report.get(k, {}).get("stems") or []
        ladder_n = len(ladder)
        ladder_reach = round(max((s["reach_m"] for s in ladder), default=0.0), 2)
        ladder_n_by_tree[k] = ladder_n
        ladder_reach_by_tree[k] = ladder_reach
        lr_run, lr_reach = 0, 0.0
        if stem_xyz is not None:
            try:
                pad = max(st["crown_max_radius_m"] * 1.2, 1.0)
                lr_run, lr_reach = tw.stem_lowreturn_evidence(stem_xyz[0], stem_xyz[1], stem_xyz[2],
                                                              float(x[top]), float(y[top]), pad, st["height_m"])
            except Exception:                               # noqa: BLE001  never fail the run over a diagnostic
                lr_run, lr_reach = 0, 0.0
        sings.append(sing)
        strat_ids.append(k); strat_x.append(float(x[top])); strat_y.append(float(y[top]))
        strat_h.append(st["height_m"]); strat_r.append(st["crown_max_radius_m"]); strat_pts.append(int(m.sum()))
        rows.append([k, int(story[top]), round(float(x[top]), 3), round(float(y[top]), 3), st["height_m"],
                     int(m.sum())] + [st[c] for c in tm.COLUMNS[1:]]
                    + [flag, partner, round(gain, 1), dc["descending_circle_score"], dc["neck_height_m"], sing,
                       stem["stem_evidence"], stem["stem_points"], ladder_n, ladder_reach, lr_run, lr_reach])
    if rows:
        heights = [r[4] for r in rows]
        classes = tm.stratify(heights, sings)
        for r, c in zip(rows, classes):
            r.append(c)
        local_classes = tm.local_stratify(strat_ids, strat_x, strat_y, strat_h, strat_r, strat_pts)
        for r, c in zip(rows, local_classes):
            r.append(c)
    header = (["tree_id", "story", "top_x", "top_y", "height_m", "points"] + tm.COLUMNS[1:]
              + ["seg_check", "seg_partner", "seg_bic_gain", "descending_circle_score", "neck_height_m",
                 "singularity_score", "stem_evidence", "stem_points", "stem_ladder_n", "stem_ladder_reach_m",
                 "stem_lowreturn_run", "stem_lowreturn_reach_m", "crown_class", "local_crown_class"])
    import csv
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    # crowns.shp: one convex-hull polygon per tree (tree_id, story, height, points, crown radius, both crown-class
    # columns) -- written unconditionally, since a clickable crown layer is the actual deliverable this is run for.
    try:
        attrs_by_id = {}
        for r in rows:
            d = dict(zip(header, r))
            attrs_by_id[d["tree_id"]] = cs.attrs_from_csv_row(d)
        records, n_skipped = cs.crown_polygons(x, y, tree, attrs_by_id)
        crs_wkt = None
        try:
            with laspy.open(path) as rd3:
                c = rd3.header.parse_crs()
            crs_wkt = c.to_wkt() if c is not None else None
        except Exception:                                          # noqa: BLE001  no usable CRS: write without a .prj
            crs_wkt = None
        shp_path = Path(out_csv).with_name(Path(out_csv).stem.replace("_trees", "") + "_crowns.shp")
        if cs.write_crowns_shp(records, shp_path, crs_wkt=crs_wkt):
            log(f"  crown polygons: {shp_path.name}" + (f" ({n_skipped} tree(s) too small for a hull, skipped)"
                                                         if n_skipped else ""))
        else:
            log("  crown polygons skipped: no tree had enough points for a hull")
    except Exception as e:                                         # noqa: BLE001  never fail the run over this output
        log(f"  crown polygons skipped: {e}")
    if cdm:
        try:
            crs = None
            try:
                with laspy.open(path) as rd2:
                    c = rd2.header.parse_crs()
                crs = c.to_wkt() if c is not None else None
            except Exception:                                      # noqa: BLE001  no usable CRS: a local-metre raster
                crs = None
            stem_ = Path(out_csv).stem.replace("_trees", "")
            files = cm.build(x, y, h, tree, Path(out_csv).with_name(stem_ + "_cdm.tif"), res=res, crs=crs)
            log(f"  canopy depth model: {files[0]}")
        except Exception as e:                                     # noqa: BLE001
            log(f"  canopy depth model skipped: {e}")
    if plots:
        try:
            png = _write_plot(x, y, h, tree, Path(out_csv).with_name(Path(out_csv).stem.replace("_trees", "") + "_treeplot.png"),
                              Path(path).stem.replace("_FAST_NORMALIZED", ""))
            log(f"  plot figure: {png}")
        except Exception as e:                                     # noqa: BLE001  never fail the run for a figure
            log(f"  plot figure skipped: {e}")
    full_tree = np.zeros(n_total, np.int32)
    full_story = np.zeros(n_total, np.uint8)
    full_tree[where] = tree
    full_story[where] = story
    ladder_lut = np.zeros(nxt, np.uint8)
    for k, n in ladder_n_by_tree.items():
        if 0 <= k < nxt:
            ladder_lut[k] = min(n, 255)
    full_stem_n = np.zeros(n_total, np.uint8)
    full_stem_n[where] = ladder_lut[tree]

    def _gc_sibling(normalized_path):
        p = Path(normalized_path)
        if "_FAST_NORMALIZED" not in p.stem:
            return None
        sib = p.with_name(p.stem.replace("_FAST_NORMALIZED", "_FAST_GC") + p.suffix)
        return sib if sib.is_file() and sib != p else None

    def _write_tree_attrs(target_path):
        target_path = Path(target_path)
        with laspy.open(target_path) as rd:
            if rd.header.point_count != n_total:
                log(f"  skipping tree attributes on {target_path.name}: {rd.header.point_count} points there, "
                    f"{n_total} in the segmented cloud -- not the same file set, won't guess the alignment")
                return
            h2 = copy.deepcopy(rd.header)
            h2.point_count = 0
            _strip_copc(h2)
            names = set(rd.header.point_format.dimension_names)
            if "tree_id" not in names:
                h2.add_extra_dim(laspy.ExtraBytesParams(name="tree_id", type=np.int32))
            if "story" not in names:
                h2.add_extra_dim(laspy.ExtraBytesParams(name="story", type=np.uint8))
            if "stem_ladder_n" not in names:
                h2.add_extra_dim(laspy.ExtraBytesParams(name="stem_ladder_n", type=np.uint8))
            tmp = target_path.with_name(target_path.stem + ".tree_attrs_tmp" + target_path.suffix)
            pos = 0
            with laspy.open(tmp, mode="w", header=h2) as wr:
                for pts in rd.chunk_iterator(2_000_000):
                    rec = laspy.PackedPointRecord.zeros(len(pts), h2.point_format)
                    for dim in rd.header.point_format.dimension_names:
                        rec[dim] = pts[dim]
                    rec["tree_id"] = full_tree[pos:pos + len(pts)]
                    rec["story"] = full_story[pos:pos + len(pts)]
                    rec["stem_ladder_n"] = full_stem_n[pos:pos + len(pts)]
                    wr.write_points(rec)
                    pos += len(pts)
        os.replace(tmp, target_path)                   # atomic on both POSIX and Windows: never a half-written file

    _write_tree_attrs(path)
    sib = _gc_sibling(path)
    if sib is not None:
        _write_tree_attrs(sib)
        log(f"  tree_id/story/stem_ladder_n written into {Path(path).name} and its {sib.name} sibling")
    else:
        log(f"  tree_id/story/stem_ladder_n written into {Path(path).name} (no FAST_GC sibling found beside it)")
    return len(rows)
