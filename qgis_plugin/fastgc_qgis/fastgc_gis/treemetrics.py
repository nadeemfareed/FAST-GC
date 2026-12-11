"""Tree-level statistics from the points of one segmented tree (numpy + scipy only; loadable stand-alone).

``tree_stats(x, y, hag)`` returns height, crown base, crown extents, projected area, volume and the best-fitting
crown shape (cone, paraboloid, ellipsoid or cylinder) with its error. ``COLUMNS`` is the CSV column order."""
import numpy as np

SHAPES = ("cone", "paraboloid", "ellipsoid", "cylinder")
COLUMNS = ["height_m", "crown_base_m", "crown_length_m", "crown_diameter_m", "crown_width_max_m", "crown_width_x_m",
           "crown_width_y_m", "crown_max_radius_m", "crown_area_m2", "crown_volume_m3", "crown_shape", "shape_rmse_m",
           "profile_p_base", "profile_p_top", "profile_sigma_max_m", "stem_seen", "crown_base_profile_m", "base_x", "base_y", "lean_m"]


def _hull(px, py):
    """(area, vertices (k, 2)) of the convex hull; degenerate sets give area 0."""
    pts = np.column_stack([px, py])
    if len(pts) < 3:
        return 0.0, pts
    try:
        from scipy.spatial import ConvexHull
        h = ConvexHull(pts)
        return float(h.volume), pts[h.vertices]
    except Exception:                                   # collinear / too few distinct points
        return 0.0, pts


def _model(shape, t):
    """Unit radius profile along relative crown depth t (0 = top of the tree, 1 = crown base)."""
    t = np.clip(t, 0.0, 1.0)
    if shape == "cone":
        return t
    if shape == "paraboloid":
        return np.sqrt(t)
    if shape == "ellipsoid":
        return np.sqrt(np.clip(1.0 - (2.0 * t - 1.0) ** 2, 0.0, None))
    return np.ones_like(t)


def tree_stats(x, y, hag, base_pct=2.0, slice_m=0.5):
    x, y, hag = (np.asarray(a, dtype=float) for a in (x, y, hag))
    top = int(np.argmax(hag))
    height = float(hag[top])
    base = float(np.percentile(hag, base_pct))
    base = min(base, height)
    area, hv = _hull(x, y)
    if len(hv) >= 2:
        d = np.hypot(hv[:, None, 0] - hv[None, :, 0], hv[:, None, 1] - hv[None, :, 1])
        wmax = float(d.max())
    else:
        wmax = 0.0
    wx, wy = float(np.ptp(x)), float(np.ptp(y))
    rmax = float(np.hypot(x - x[top], y - y[top]).max())
    length = max(height - base, 0.0)
    # radius profile: equivalent radius of the hull of all points in each height slice, measured from the top
    shape, rmse, vol = "", float("nan"), 0.0
    if length > 1.0 and len(x) >= 12:
        edges = np.arange(base, height + slice_m, slice_m)
        cz, rr = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (hag >= a) & (hag < b + (1e-9 if b < height else 1.0))
            if m.sum() >= 3:
                ar, _ = _hull(x[m], y[m])
                if ar > 0:
                    cz.append(0.5 * (a + b)); rr.append(np.sqrt(ar / np.pi))
        if len(cz) >= 3:
            cz, rr = np.array(cz), np.array(rr)
            vol = float(np.sum(np.pi * rr ** 2) * slice_m)
            t = (height - cz) / length
            best = None
            for s in SHAPES:
                u = _model(s, t)
                scale_k = float((u @ rr) / max(float(u @ u), 1e-12))    # least-squares crown radius scale
                e = float(np.sqrt(np.mean((rr - scale_k * u) ** 2)))
                if best is None or e < best[1]:
                    best = (s, e)
            shape, rmse = best
    ph, ps, pp, pc = crown_profile(x, y, hag, with_centers=True)
    if len(ph) >= 3:
        third = max(1, len(ph) // 3)
        p_base, p_top, sig_max = float(np.mean(pp[:third])), float(np.mean(pp[-third:])), float(ps.max())
        # a very narrow plateau right above the ground is the stem; the crown starts where the width jumps up
        narrow = ps < 0.35 * float(ps.max())
        k = int(np.argmin(narrow)) if narrow.any() and not narrow.all() else 0       # first wide slice
        stem = bool(narrow[0]) and k > 0
        crown_base_prof = float(ph[k] - 0.5) if stem else float(ph[0] - 0.5)
        bx, by = (float(v) for v in (pc[:k].mean(axis=0) if stem else pc[:2].mean(axis=0)))
        lean = float(np.hypot(bx - x[top], by - y[top]))
    else:
        p_base = p_top = sig_max = bx = by = lean = crown_base_prof = float("nan"); stem = False
    _r = lambda v, n: round(v, n) if v == v else ""        # noqa: E731
    return {"height_m": round(height, 2), "crown_base_m": round(base, 2), "crown_length_m": round(length, 2),
            "crown_diameter_m": round(0.5 * (wx + wy), 2), "crown_width_max_m": round(wmax, 2),
            "crown_width_x_m": round(wx, 2), "crown_width_y_m": round(wy, 2), "crown_max_radius_m": round(rmax, 2),
            "crown_area_m2": round(area, 2), "crown_volume_m3": round(vol, 2), "crown_shape": shape,
            "shape_rmse_m": round(rmse, 3) if rmse == rmse else "",
            "profile_p_base": _r(p_base, 2), "profile_p_top": _r(p_top, 2), "profile_sigma_max_m": _r(sig_max, 2),
            "stem_seen": "yes" if stem else "no", "crown_base_profile_m": _r(crown_base_prof, 2),
            "base_x": _r(bx, 2), "base_y": _r(by, 2), "lean_m": _r(lean, 2)}


def descending_circle(x, y, hag, slice_m=1.0, min_pts=12):
    """Conservative add-on crown-consistency check, run on top of the stable waveform segmentation (not a
    replacement for it): starting at the tree top and stepping down, check whether the crown's horizontal footprint
    stays one round blob -- a genuine individual "sustains its crown exposed to sun" -- or progressively splits into
    two separated lobes (a dumbbell / "chicken-neck" shape), which is evidence the id actually covers two touching
    crowns. Returns a 0 (clearly splits into two lobes) .. 1 (stays single all the way down) score, and the height
    (descending from the top) where a split first appears, if any. Parameter-free beyond the height window and the
    slice thickness; uses the same grid-connected-components trick as the whole-tree region growing elsewhere."""
    from scipy import ndimage as ndi
    x, y, hag = (np.asarray(a, dtype=float) for a in (x, y, hag))
    if len(x) < min_pts:
        return {"descending_circle_score": "", "neck_height_m": ""}
    top = float(hag.max())
    lo = float(max(hag.min(), top - 0.7 * (top - hag.min())))    # stop 70% of the way down to the base: near-ground
    if top - lo < slice_m:                                        # mixing with neighbours is not a crown-shape signal
        return {"descending_circle_score": "", "neck_height_m": ""}
    n_bands = n_split = 0
    split_h = None
    for a in np.arange(top, lo - 1e-9, -slice_m):
        m = (hag < a + 1e-9) & (hag >= a - slice_m)
        if m.sum() < min_pts:
            continue
        n_bands += 1
        px, py = x[m], y[m]
        span = max(float(px.max() - px.min()), float(py.max() - py.min()), 1e-6)
        cell = float(np.clip(span / max(np.sqrt(m.sum()), 1.0), 0.3, 1.0))
        ix = np.floor((px - px.min()) / cell).astype(np.int64)
        iy = np.floor((py - py.min()) / cell).astype(np.int64)
        grid = np.zeros((int(ix.max()) + 3, int(iy.max()) + 3), bool)
        grid[ix + 1, iy + 1] = True
        grid = ndi.binary_dilation(grid, iterations=1)
        lab, ncomp = ndi.label(grid, structure=np.ones((3, 3), bool))
        if ncomp < 2:
            continue
        counts = np.sort(np.bincount(lab[ix + 1, iy + 1])[1:])[::-1]
        if len(counts) >= 2 and counts[1] >= 0.2 * counts[0] and counts[1] >= max(3, min_pts * 0.5):
            n_split += 1
            if split_h is None:
                split_h = float(a)
    if n_bands == 0:
        return {"descending_circle_score": "", "neck_height_m": ""}
    return {"descending_circle_score": round(1.0 - n_split / n_bands, 2),
            "neck_height_m": round(split_h, 2) if split_h is not None else ""}


def singularity_score(seg_flag, bic_gain, descending_circle_score, delta=10.0):
    """Combine the whole-tile Gaussian split/merge check (``treewave.check_segmentation``, already parameter-free
    and BIC-based) with the per-tree descending-circle check into one 0 (confidently two fused crowns) .. 1
    (confidently a single tree) number. Purely a diagnostic on top of the existing, stable segmentation."""
    if seg_flag == "ok":
        s_gauss = 1.0
    elif seg_flag == "split?":
        s_gauss = max(0.0, 0.5 - 0.5 * min(float(bic_gain) / (4.0 * delta), 1.0))
    elif seg_flag == "merge?":
        s_gauss = 0.5                        # this tree's own shape is fine; the flagged neighbour is the suspect one
    else:
        s_gauss = 0.75
    s_circ = float(descending_circle_score) if descending_circle_score != "" else s_gauss
    return round(0.5 * s_gauss + 0.5 * s_circ, 2)


def stratify(heights, scores):
    """Height-based crown class (dominant / co-dominant / suppressed) for a set of trees from the same tile. DBH is
    not available from the point cloud, so stratification uses height percentile within the tile, nudged by the
    singularity score: a tree that is tall but not confidently a single crown is not called dominant outright."""
    h = np.asarray([v if v == v else np.nan for v in heights], float)
    if not np.isfinite(h).any():
        return [""] * len(heights)
    p50, p80 = np.nanpercentile(h, [50, 80])
    out = []
    for hv, sv in zip(heights, scores):
        if not (hv == hv):
            out.append(""); continue
        s = sv if isinstance(sv, (int, float)) and sv == sv else 0.75
        if hv >= p80 and s >= 0.6:
            out.append("dominant")
        elif hv >= p50:
            out.append("co-dominant")
        else:
            out.append("suppressed")
    return out


def local_stratify(ids, xs, ys, heights, radii, points, touch_margin=1.0):
    """Dominant / co-dominant / understory stratification local to each cluster of crown-touching trees, as a
    supplement to the tile-wide ``stratify()`` above, not a replacement -- both are kept as their own CSV column.
    A single tile-wide height percentile treats a sparse, open-grown patch and a dense, multi-layered one with the
    same yardstick; this instead only ever compares a tree against the other trees its own crown actually touches,
    which is what "dominant" / "co-dominant" / "understory" mean in the field (position relative to immediate
    neighbours, not a rank across the whole tile).

    Two trees are in the same cluster when their crown footprints actually touch: circles of radius ``radii``
    (``crown_max_radius_m`` from ``tree_stats``, so this must be called with ``xs``/``ys`` as each tree's own
    (top_x, top_y) to match) centred on each tree's own position, overlapping within ``touch_margin`` metres --
    found by single-linkage connected components, the same idea as ``_voxel_tails()``'s ground-anchor clustering in
    ``treewave.py`` but at crown scale instead of stem scale. A tree with no crown-touching neighbour has nothing to
    compare itself against -- there is no local notion of "tallest" or "shortest" for a lone tree -- so it is
    labelled "single" rather than forced into the 3-class scheme: an isolated, single-story patch should read as
    exactly that, not get an arbitrary dominant/co-dominant/understory call the data cannot support.

    Within an actual cluster (>= 2 crown-touching trees), both height and point count (``points``, the only stand-in
    for total foliage available from the cloud -- there is no leaf-area measurement here) decide the class, each
    relative to the cluster's own tallest / most-populated member, not the tile's: a tree at >= 85% of the
    cluster's own max height with a real share (>= 30%) of its own max point count is "dominant" (more than one
    tree can qualify, which is intended -- a tight group of similar-height, similar-foliage trees are co-dominant
    with each other precisely because none of them clearly rises above the rest); a tree at >= 50% of the cluster's
    max height, or with >= 35% of its max point count, but short of the dominant bar, is "co-dominant"; everything
    else -- distinctly shorter, with a much smaller share of the cluster's own points, lying inside the cluster's
    own footprint but clearly beneath its canopy rather than beside it -- is "understory". These ratios are a first
    cut, not validated against real multi-story stand data; they are deliberately simple and documented here so
    they are easy to retune once real stand structure is available to check them against.

    Returns a list of labels aligned with ``ids`` (only used to size the output; clustering runs on position)."""
    n = len(ids)
    out = ["single"] * n
    if n < 2:
        return out
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    heights = np.asarray([v if v == v else 0.0 for v in heights], float)
    radii = np.asarray([v if (v == v and v > 0) else 0.5 for v in radii], float)
    points = np.asarray([v if v == v else 0.0 for v in points], float)
    d = np.hypot(xs[:, None] - xs[None, :], ys[:, None] - ys[None, :])
    thresh = radii[:, None] + radii[None, :] + touch_margin
    adj = (d <= thresh) & ~np.eye(n, dtype=bool)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        for j in np.nonzero(adj[i])[0]:
            union(i, int(j))
    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    for members in clusters.values():
        if len(members) < 2:
            continue                                      # no crown-touching neighbour -- stays "single"
        hmax = float(heights[members].max())
        pmax = max(float(points[members].max()), 1.0)
        for idx in members:
            hv, pv = float(heights[idx]), float(points[idx])
            hfrac = hv / hmax if hmax > 0 else 0.0
            pfrac = pv / pmax
            if hfrac >= 0.85 and pfrac >= 0.3:
                out[idx] = "dominant"
            elif hfrac >= 0.5 or pfrac >= 0.35:
                out[idx] = "co-dominant"
            else:
                out[idx] = "understory"
    return out


def stem_evidence(x, y, hag, radius=0.3, bin_m=1.0, target_reach_m=4.0, anchor_abs=2.5, anchor_frac=0.15,
                  min_anchor_pts=5, min_pts_per_bin=2, max_gap_bins=1):
    """Diagnostic only -- never used to split, merge or otherwise change a tree. On most ALS collections a crown's
    own foliage intercepts almost every downward pulse long before it reaches the trunk, so a tree's points almost
    never include genuine stem returns; a dense, modern sensor occasionally lets some through anyway (an off-nadir
    pulse slipping in through a canopy gap). This looks for that: a thin, sparse vertical column of points, anchored
    on points that are genuinely near the ground under this tree (not just "low relative to this tree's height",
    which a drooping crown-base branch can satisfy too), that then walks upward in ``bin_m`` steps and requires at
    least ``min_pts_per_bin`` points in (almost) every step -- a single stray point from elsewhere in the crown
    falling within ``radius`` must not be allowed to silently stretch how far "up" is checked, which is what a
    naive min/max-height version of this check gets wrong. Returns a 0 (no such column) .. 1 (reaches at least
    ``target_reach_m`` continuously) score, how many points were actually within that reach, its continuous height,
    and its (x, y). Validated on synthetic data only insofar as confirming it does NOT fire on the drooping-crown-
    base points a naive version of this check mistook for a stem (median error 1.5-2.8 m from the true stem), nor
    on a single far-away stray point stretching the range (confirmed with an injected, unambiguous dense column) --
    the synthetic sensor model's own canopy occlusion is too strong to generate a single genuine under-canopy stem
    return to check recall against, so real data is the only way to validate an actual hit."""
    x, y, hag = (np.asarray(a, dtype=float) for a in (x, y, hag))
    empty = {"stem_evidence": "", "stem_points": 0, "stem_reach_m": "", "stem_xy": ""}
    if len(x) < min_anchor_pts:
        return empty
    top = float(hag.max())
    anchor_h = min(anchor_abs, anchor_frac * top)
    near_ground = hag <= anchor_h
    if near_ground.sum() < min_anchor_pts:
        return {**empty, "stem_evidence": 0.0}
    bx, by = float(np.median(x[near_ground])), float(np.median(y[near_ground]))
    lo_h = float(np.median(hag[near_ground]))
    col = np.hypot(x - bx, y - by) <= radius
    h_col = hag[col]
    reach, gap, a = 0, 0, lo_h
    while True:
        cnt = int(((h_col >= a) & (h_col < a + bin_m)).sum())
        if cnt >= min_pts_per_bin:
            reach += 1
            gap = 0
        else:
            gap += 1
            if gap > max_gap_bins:
                break
        a += bin_m
        if a > lo_h + 60.0:                                 # safety cap: no tree this tall
            break
    reach_m = reach * bin_m
    n = int(((h_col >= lo_h) & (h_col < lo_h + reach_m + bin_m)).sum())
    return {"stem_evidence": round(min(reach_m / target_reach_m, 1.0), 2), "stem_points": n,
            "stem_reach_m": round(reach_m, 2), "stem_xy": (round(bx, 2), round(by, 2))}


def _super_gauss(r, a, sig, p):
    return a * np.exp(-np.power(np.maximum(r, 0) / sig, 2.0 * p))


def _pav_nonincreasing(v, w=None):
    """Weighted pool-adjacent-violators: the closest non-increasing sequence (p may only fall as height rises).
    Weights are the slice point counts, so the well-sampled upper canopy decides and the sparse base follows."""
    v = list(map(float, v)); w = [1.0] * len(v) if w is None else list(map(float, w)); out = []
    for i, (x, wt) in enumerate(zip(v, w)):
        out.append([x, wt, 1])
        while len(out) > 1 and out[-2][0] < out[-1][0]:      # an increase violates "non-increasing"
            x2, w2, n2 = out.pop(); x1, w1, n1 = out.pop()
            out.append([(x1 * w1 + x2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    res = []
    for x, _wt, n in out:
        res += [x] * n
    return np.array(res)


def crown_profile(x, y, hag, slice_m=1.0, min_pts=25, with_centers=False):
    """Per height slice, fit a radial super-Gaussian ``exp(-(r/sigma)^(2p))`` to the crown cross-section.
    p = 1 is an ordinary Gaussian (peaked), larger p is a flat plateau. p is forced to fall with height.
    Returns (heights, sigma, p); empty arrays when the tree has too few points."""
    from scipy.optimize import curve_fit
    x, y, hag = (np.asarray(a, float) for a in (x, y, hag))
    hs, sg, pp, nn, cc = [], [], [], [], []
    lo = float(np.floor(hag.min())); hi = float(hag.max())
    for a in np.arange(lo, hi, slice_m):
        m = (hag >= a) & (hag < a + slice_m)
        if m.sum() < min_pts:
            continue
        cx, cy = np.median(x[m]), np.median(y[m])
        r = np.hypot(x[m] - cx, y[m] - cy)
        rmax = float(np.percentile(r, 99)) * 1.15
        edges = np.linspace(0, rmax, 13)
        cnt, _ = np.histogram(r, edges)
        area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
        dens = cnt / area
        rc = 0.5 * (edges[1:] + edges[:-1])
        try:
            (A, sig, pw), _c = curve_fit(_super_gauss, rc, dens, p0=[dens.max(), max(rmax * 0.6, 0.3), 1.5],
                                         bounds=([0, 0.05, 0.6], [np.inf, 50.0, 8.0]), maxfev=2000)
        except Exception:  # nosec B112 -- a slice the curve fit can't converge on is just skipped, not fatal
            continue
        hs.append(a + slice_m / 2); sg.append(sig); pp.append(pw); nn.append(int(m.sum())); cc.append((cx, cy))
    if len(hs) < 3:
        e = np.array([])
        return (e, e, e, np.zeros((0, 2))) if with_centers else (e, e, e)
    o = np.argsort(hs)
    hs, sg, pp, nn = np.array(hs)[o], np.array(sg)[o], np.array(pp)[o], np.array(nn)[o]
    pf = _pav_nonincreasing(pp, nn)
    return (hs, sg, pf, np.array(cc)[o]) if with_centers else (hs, sg, pf)
