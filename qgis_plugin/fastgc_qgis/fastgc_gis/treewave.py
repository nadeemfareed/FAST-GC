"""Waveform tree segmentation of height-normalised points (experimental).

Idea: along many overlapping vertical transects (strips, 4 m wide, 2 m step, in four directions) the upper canopy
profile is a wave: tree tops are its maxima, the valleys where one crown ends and the next begins are its minima.
Each crown between two valleys is modelled by half a sine period (zero at the valleys, peak at the top). The
transect waves are interpolated onto a grid and added over strips and directions: where they reinforce each other
(constructive interference) there is one tree; valleys cancel. The maxima of the summed field are the tree tops, a
marker watershed on the field draws the contour between neighbouring trees, and the contour at a fraction of each
tree's own peak closes the crown. The same procedure is repeated for the points below a vertical gap (understory).
Needs numpy and scipy only."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks


def _field(x, y, h, x0, y0, nx, ny, cell, strip=4.0, step=2.0, dirs=(0, 45, 90, 135), min_prom=1.0, sigma_m=0.5):
    gx = x0 + (np.arange(nx) + 0.5) * cell
    gy = y0 + (np.arange(ny) + 0.5) * cell
    GX, GY = np.meshgrid(gx, gy)                                  # shape (ny, nx)
    total = np.zeros((ny, nx), dtype=np.float64)
    for ang in dirs:
        th = np.deg2rad(ang)
        c, s = np.cos(th), np.sin(th)
        u, w = x * c + y * s, -x * s + y * c
        gu, gw = GX * c + GY * s, -GX * s + GY * c
        u0, w0 = float(min(u.min(), gu.min())), float(min(w.min(), gw.min()))
        nu = int(np.ceil((max(u.max(), gu.max()) - u0) / cell)) + 2
        K = int(np.ceil((max(w.max(), gw.max()) - w0) / step)) + 2
        wave = np.zeros((K, nu))
        ub = np.floor((u - u0) / cell).astype(np.int64)
        for k in range(K):
            cw = w0 + k * step
            m = np.abs(w - cw) <= strip / 2
            if not m.any():
                continue
            prof = np.zeros(nu)
            np.maximum.at(prof, ub[m], h[m])                      # upper envelope of the strip
            prof = ndi.gaussian_filter1d(prof, sigma_m / cell)
            peaks, _ = find_peaks(prof, prominence=min_prom)
            if not len(peaks):
                continue
            # valleys: the minimum between consecutive tops. The outer crowns end where the profile falls to
            # (almost) nothing.
            lows = []
            for a_, b_ in zip(peaks[:-1], peaks[1:]):
                lows.append(a_ + int(np.argmin(prof[a_:b_ + 1])))
            p0, p1 = peaks[0], peaks[-1]
            left = np.nonzero(prof[:p0 + 1] < 0.05 * prof[p0])[0]
            right = np.nonzero(prof[p1:] < 0.05 * prof[p1])[0]
            bounds = [int(left[-1]) if len(left) else 0] + lows + [int(p1 + right[0]) if len(right) else nu - 1]
            for i, pk in enumerate(peaks):
                lo, hi = bounds[i], bounds[i + 1]
                amp = prof[pk]
                if pk > lo:                                       # rising half-wave: valley -> top
                    t = (np.arange(lo, pk + 1) - lo) / (pk - lo)
                    wave[k, lo:pk + 1] = np.maximum(wave[k, lo:pk + 1], amp * np.sin(0.5 * np.pi * t) ** 2)
                if hi > pk:                                       # falling half-wave: top -> valley
                    t = (np.arange(pk, hi + 1) - pk) / (hi - pk)
                    wave[k, pk:hi + 1] = np.maximum(wave[k, pk:hi + 1], amp * np.cos(0.5 * np.pi * t) ** 2)
        kk = (gw - w0) / step
        k0 = np.clip(np.floor(kk).astype(np.int64), 0, K - 2)
        t = np.clip(kk - k0, 0, 1)
        ui = np.clip(np.floor((gu - u0) / cell).astype(np.int64), 0, nu - 1)
        total += (1 - t) * wave[k0, ui] + t * wave[k0 + 1, ui]
    return total / len(dirs)


def _flood(F, markers):
    """Marker watershed on -F: cells are claimed highest-first, each by the neighbouring tree that reached it.
    (scipy's watershed_ift scores height *differences*, which lets basins leak across valleys.)"""
    import heapq
    ny, nx = F.shape
    lab = markers.astype(np.int32).copy()
    heap = [(-float(F[r, c]), int(r), int(c)) for r, c in np.argwhere(lab > 0)]
    heapq.heapify(heap)
    while heap:
        _, r, c = heapq.heappop(heap)
        lbl = lab[r, c]
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < ny and 0 <= cc < nx and lab[rr, cc] == 0:
                lab[rr, cc] = lbl
                heapq.heappush(heap, (-float(F[rr, cc]), rr, cc))
    return lab


def _segment(x, y, h, cell, min_sep, alpha, min_prom):
    if len(x) < 10:
        return np.zeros(len(x), np.int32), 0, np.zeros((1, 1)), (0, 0)
    x0, y0 = float(x.min()) - cell, float(y.min()) - cell
    nx = int(np.ceil((x.max() - x0) / cell)) + 2
    ny = int(np.ceil((y.max() - y0) / cell)) + 2
    F = _field(x, y, h, x0, y0, nx, ny, cell, min_prom=min_prom)
    F = ndi.gaussian_filter(F, 0.5 / cell)
    size = max(3, int(round(min_sep / cell)) | 1)
    mx = (F == ndi.maximum_filter(F, size=size)) & (F >= max(0.3 * min_prom, 0.15 * F.max()))   # relative: short understory counts
    markers, n = ndi.label(mx)
    if n == 0:
        return np.zeros(len(x), np.int32), 0, F, (x0, y0)
    lab = _flood(F, markers)
    peak = ndi.maximum(F, lab, index=np.arange(1, n + 1))
    keep = F >= alpha * np.asarray(peak)[np.clip(lab - 1, 0, n - 1)]
    lab = np.where(keep & (F > 0), lab, 0)
    ci = np.clip(((x - x0) / cell).astype(np.int64), 0, nx - 1)
    ri = np.clip(((y - y0) / cell).astype(np.int64), 0, ny - 1)
    return lab[ri, ci].astype(np.int32), n, F, (x0, y0)


def _understory_mask(x, y, h, gap=2.0, cell=1.0, neighbor_frac=0.5, margin=0.5, min_neighbors=3):
    """Points below a vertical gap of at least ``gap`` m in their own 1 m column (canopy above, empty space
    between) -- but only when that gap is AREAL, not just a one-column dropout: a majority of the column's own
    8 neighbours must ALSO have nothing reaching above the same height. A single column's gap on its own is weak
    evidence -- real foliage is never perfectly dense, so a dominant tree's own crown routinely has a sparse
    patch partway down from ordinary self-shading or branch clustering, and the single-column version of this
    test (the only test that used to run here) cannot tell that apart from a genuine opening between two crowns.
    A gap that several NEIGHBOURING columns share at the same height is the real signature of an actual canopy
    opening with something shorter underneath; a gap only one column sees, while its neighbours still reach
    higher, is almost always still that same tree's own foliage. This was not a hypothetical: on a labelled
    89-tree benchmark plot, the single-column test raised recall (catching real suppressed trees sitting in
    genuine gaps) but manufactured far more false trees than it found real ones, by carving spurious fragments
    out of otherwise-correct dominant crowns -- this areal-coherence requirement is the fix for that, not a
    separate feature. A column with fewer than ``min_neighbors`` occupied neighbours (plot edges, sparse data)
    can't be judged either way and is conservatively treated as not a real gap."""
    if len(h) == 0:
        return np.zeros(0, bool)
    ix = np.floor((x - x.min()) / cell).astype(np.int64)
    iy = np.floor((y - y.min()) / cell).astype(np.int64)
    nxg, nyg = int(ix.max()) + 1, int(iy.max()) + 1
    key = ix * nyg + iy
    order = np.lexsort((h, key))
    ks, hs = key[order], h[order]
    new = np.r_[True, ks[1:] != ks[:-1]]
    gaps = np.r_[0.0, np.diff(hs)]
    gaps[new] = 0.0
    big = gaps >= gap
    grp = np.cumsum(new) - 1
    first_gap = np.full(int(grp[-1]) + 1, np.inf)
    idxb = np.nonzero(big)[0]
    for i in idxb[::-1]:                                          # lowest gap of each column wins
        first_gap[grp[i]] = hs[i - 1]

    # per-column max height, and the candidate gap height (if any), both as dense (nxg, nyg) grids so the
    # areal-coherence check below is a handful of shifted array comparisons rather than a per-point loop
    colmax = np.full((nxg, nyg), -np.inf)
    np.maximum.at(colmax, (ix, iy), h)
    key_of_grp = ks[new]
    gcix, gciy = (key_of_grp // nyg).astype(np.int64), (key_of_grp % nyg).astype(np.int64)
    gap_h = np.full((nxg, nyg), np.inf)
    gap_h[gcix, gciy] = first_gap

    occupied = colmax > -np.inf
    pad_colmax = np.pad(colmax, 1, constant_values=-np.inf)
    pad_occ = np.pad(occupied, 1, constant_values=False)
    count_valid = np.zeros((nxg, nyg))
    count_low = np.zeros((nxg, nyg))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = pad_colmax[1 + dx:1 + dx + nxg, 1 + dy:1 + dy + nyg]
            shifted_occ = pad_occ[1 + dx:1 + dx + nxg, 1 + dy:1 + dy + nyg]
            count_valid += shifted_occ
            count_low += shifted_occ & (shifted <= gap_h + margin)
    frac = count_low / np.maximum(count_valid, 1)
    coherent = np.isfinite(gap_h) & (count_valid >= min_neighbors) & (frac >= neighbor_frac)
    gap_h_final = np.where(coherent, gap_h, np.inf)

    thr = gap_h_final[ix, iy]
    return (h <= thr) & np.isfinite(thr)      # a column with no qualifying gap has thr == inf, which h <= thr
                                               # would satisfy for every point in it without this guard


def auto_scale(x, y, hag, min_height=1.0):
    """Crest-detection scale from the point density, so one setting serves sparse ALS and dense ULS/TLS clouds.
    Returns (cell, min_sep, min_prominence). Density is points per m2 over the occupied 1 m cells of the vegetation.
    Benchmarks (EvoMS plots, TreeLearn L1W, Weiser BR01 ALS/ULS): the fine setting raised F1 on every dense cloud
    (e.g. 0.67 to 0.85, 0.33 to 0.54) and left the sparse synthetic easy/medium forests unchanged."""
    v = hag >= min_height
    if v.sum() < 50:
        return 0.5, 1.5, 1.0
    ix = np.floor((x[v] - x[v].min())).astype(np.int64)
    iy = np.floor((y[v] - y[v].min())).astype(np.int64)
    occ = len(np.unique(ix * (iy.max() + 1) + iy))
    dens = v.sum() / max(occ, 1)
    if dens >= 30:
        return 0.25, 0.6, 0.2
    if dens >= 10:
        return 0.35, 1.0, 0.5
    return 0.5, 1.5, 1.0


def segment(x, y, hag, min_height=1.0, cell=None, min_sep=None, alpha=0.3, min_prominence=None, understory=False,
            method="wave", understory_height=None, min_cluster_points=8, min_cluster_points_understory=3,
            recover_leftover=False, recover_min_points=3):
    """Returns (tree id per point, story per point 0=none 1=canopy 2=understory). Ids are 1..N over both stories.
    cell / min_sep / min_prominence default to None = chosen from the point density (see auto_scale). The gap-based
    understory pass is off by default: on every real benchmark it split mature crowns (BR01, EvoMS, TreeLearn); pass
    understory=True to use it.

    understory_height: simpler alternative story split. When set (meters), bypasses the gap-based
    ``_understory_mask()`` test entirely and routes every veg point by a flat height threshold instead: hag <
    understory_height -> understory pass, hag >= understory_height -> overstory/canopy pass. Each story is then
    crest-detected independently, so a short, suppressed tree sitting under tall neighbours gets its own
    uncontested detection pass instead of competing against (and losing to) the tall trees' crests in one shared
    pass. Trade-off: a tall tree's own lower, shaded branches (also below the threshold) can get picked up as a
    separate small "tree" in the understory pass -- accepted here in exchange for not silently dropping real small
    trees. understory_height takes priority over understory when both are given.

    min_cluster_points / min_cluster_points_understory: minimum point count for a crest-detected cluster to be kept
    as its own tree, for the canopy and understory passes respectively (a lower floor for understory lets genuinely
    tiny trees through that would otherwise be discarded as a crest with too few points).

    recover_leftover: off by default (on every real call site tried so far -- treefuse's own synthetic benchmark
    included -- it traded a real precision drop for recovering zero additional ground-truth-matched trees; see
    plot_1.las benchmark notes). When turned on: after both story passes, any veg point still unassigned (id==0)
    -- dropped by either pass, or never covered by a pass at all -- is grid-clustered with ``_cluster_xy`` and
    every resulting coherent cluster of at least recover_min_points points is promoted to its own new tree id
    (story set to whichever of canopy/understory the cluster's median height falls into, if understory_height is
    set, else story=1). This is a deliberately low bar: the goal is that no real vegetation point is left
    "grey"/unassigned in the viewer, however small the tree, at the cost of occasionally keeping a noisy sliver
    as its own tiny tree -- worth turning on only for a caller that specifically wants that trade."""
    a = auto_scale(x, y, hag, min_height)
    cell = a[0] if cell is None else cell
    min_sep = a[1] if min_sep is None else min_sep
    min_prominence = a[2] if min_prominence is None else min_prominence
    n = len(x)
    ids = np.zeros(n, np.int32)
    story = np.zeros(n, np.int8)
    veg = hag >= min_height
    if veg.sum() < 10:
        return ids, story
    under = np.zeros(n, bool)
    if understory_height is not None:
        under[veg] = hag[veg] < understory_height
    elif understory:
        under[veg] = _understory_mask(x[veg], y[veg], hag[veg])
    canopy = veg & ~under
    nxt = 1
    for sel, st, min_pts in ((canopy, 1, min_cluster_points), (under & veg, 2, min_cluster_points_understory)):
        if sel.sum() < 10:
            continue
        if method == "gmm":
            lab, cnt = _segment_gmm(x[sel], y[sel], hag[sel], cell, min_prominence)
        else:
            lab, cnt, _F, _o = _segment(x[sel], y[sel], hag[sel], cell, min_sep, alpha, min_prominence)
        if cnt == 0:
            continue
        # compact numbering, and drop crowns with too few points
        out = np.zeros(len(lab), np.int32)
        for lbl in np.unique(lab[lab > 0]):
            m = lab == lbl
            if m.sum() >= min_pts:
                out[m] = nxt
                nxt += 1
        ids[sel] = out
        story[sel] = np.where(out > 0, st, 0)

    if recover_leftover:
        leftover = veg & (ids == 0)
        if leftover.sum() >= recover_min_points:
            clusters = _cluster_xy(x[leftover], y[leftover], min_sep)
            leftover_idx = np.flatnonzero(leftover)
            leftover_h = hag[leftover]
            for cnt, _cx, _cy, cm in clusters:
                if cnt < recover_min_points:
                    continue
                rows = leftover_idx[cm]
                ids[rows] = nxt
                if understory_height is not None:
                    story[rows] = 2 if np.median(leftover_h[cm]) < understory_height else 1
                else:
                    story[rows] = 1
                nxt += 1
    return ids, story


# ---------------------------------------------------------------------------------------------------------------
# Gaussian-mixture method: every tree is one local 2D Gaussian of the canopy surface; the number of trees is chosen
# by the data (BIC), so there is nothing to tune.
# ---------------------------------------------------------------------------------------------------------------
def _gm_loglik(P, w, mu, cov, pi):
    """Per-cell log of each weighted component density, shape (n, K)."""
    n, K = len(P), len(pi)
    out = np.empty((n, K))
    for k in range(K):
        d = P - mu[k]
        a, b, c = cov[k][0, 0], cov[k][0, 1], cov[k][1, 1]
        det = max(a * c - b * b, 1e-9)
        q = (c * d[:, 0] ** 2 - 2 * b * d[:, 0] * d[:, 1] + a * d[:, 1] ** 2) / det
        out[:, k] = np.log(max(pi[k], 1e-12)) - 0.5 * q - 0.5 * np.log(det) - np.log(2 * np.pi)
    return out


def _gm_em(P, w, mu, cov, pi, iters=40, floor=0.25):
    for _ in range(iters):
        L = _gm_loglik(P, w, mu, cov, pi)
        m = L.max(axis=1, keepdims=True)
        R = np.exp(L - m)
        s = R.sum(axis=1, keepdims=True)
        R /= np.maximum(s, 1e-300)
        Rw = R * w[:, None]
        nk = Rw.sum(axis=0) + 1e-9
        pi = nk / nk.sum()
        mu = (Rw.T @ P) / nk[:, None]
        for k in range(len(pi)):
            d = P - mu[k]
            c = (Rw[:, k, None] * d).T @ d / nk[k]
            c[0, 0] += floor; c[1, 1] += floor                  # no crown narrower than ~0.5 m
            cov[k] = c
    L = _gm_loglik(P, w, mu, cov, pi)
    m = L.max(axis=1)
    ll = float((w * (m + np.log(np.exp(L - m[:, None]).sum(axis=1)))).sum())
    return mu, cov, pi, ll, L


def _gm_bic(ll, K, n):
    return -2.0 * ll + (6 * K - 1) * np.log(max(n, 2))


def _gmm_component(P, w, seeds, sig0):
    """Mixture on one connected canopy patch: start with one Gaussian per local maximum, then merge neighbours while
    the BIC improves. Returns the component index per cell."""
    K = len(seeds)
    mu = seeds.astype(float).copy()
    cov = np.array([np.eye(2) * sig0 ** 2 for _ in range(K)])
    pi = np.full(K, 1.0 / K)
    n = len(P)
    mu, cov, pi, ll, L = _gm_em(P, w, mu, cov, pi)
    bic = _gm_bic(ll, K, n)
    while K > 1:
        d = np.hypot(mu[:, None, 0] - mu[None, :, 0], mu[:, None, 1] - mu[None, :, 1]) + np.eye(K) * 1e9
        pairs = sorted({tuple(sorted((i, int(d[i].argmin())))) for i in range(K)}, key=lambda p: d[p])
        best = None
        for i, j in pairs[:8]:
            keep = [k for k in range(K) if k not in (i, j)]
            wi, wj = pi[i], pi[j]
            m = (wi * mu[i] + wj * mu[j]) / (wi + wj)
            c = (wi * (cov[i] + np.outer(mu[i] - m, mu[i] - m)) + wj * (cov[j] + np.outer(mu[j] - m, mu[j] - m))) / (wi + wj)
            mu2 = np.vstack([mu[keep], m]); cov2 = np.concatenate([cov[keep], c[None]]); pi2 = np.append(pi[keep], wi + wj)
            r = _gm_em(P, w, mu2, cov2, pi2, iters=12)
            b = _gm_bic(r[3], K - 1, n)
            if best is None or b < best[0]:
                best = (b, r)
        if best is None or best[0] >= bic:
            break
        bic, (mu, cov, pi, ll, L) = best[0], best[1]
        K -= 1
    return mu, cov


def _segment_gmm(x, y, h, cell=0.5, min_prom=1.0):
    """Same contract as ``_segment`` (labels per point, tree count) using the Gaussian-mixture model."""
    if len(x) < 10:
        return np.zeros(len(x), np.int32), 0
    cell = max(cell, 0.5)
    x0, y0 = float(x.min()) - cell, float(y.min()) - cell
    nx = int(np.ceil((x.max() - x0) / cell)) + 2
    ny = int(np.ceil((y.max() - y0) / cell)) + 2
    ci = np.clip(((x - x0) / cell).astype(np.int64), 0, nx - 1)
    ri = np.clip(((y - y0) / cell).astype(np.int64), 0, ny - 1)
    S = np.zeros((ny, nx))
    np.maximum.at(S, (ri, ci), h)                              # canopy surface = highest point per cell
    Ss = ndi.gaussian_filter(S, 1.0 / cell)
    occ = ndi.binary_closing(S > 0, structure=np.ones((3, 3)), iterations=2)
    mx = (Ss == ndi.maximum_filter(Ss, size=max(3, int(round(2.0 / cell)) | 1))) & (Ss >= max(0.3 * min_prom, 0.15 * Ss.max()))
    patches, npatch = ndi.label(occ)
    lab = np.zeros((ny, nx), np.int32)
    nxt = 0
    for p in range(1, npatch + 1):
        cells = patches == p
        seeds_rc = np.argwhere(mx & cells)
        if len(seeds_rc) == 0:
            continue
        rr, cc = np.nonzero(cells & (S > 0))
        if len(rr) < 6:
            continue
        P = np.column_stack([x0 + (cc + 0.5) * cell, y0 + (rr + 0.5) * cell])
        w = S[rr, cc]
        w = w / w.mean()
        seeds = np.column_stack([x0 + (seeds_rc[:, 1] + 0.5) * cell, y0 + (seeds_rc[:, 0] + 0.5) * cell])
        sig0 = max(1.0, 0.5 * np.sqrt(cells.sum() * cell * cell / max(len(seeds), 1) / np.pi))
        mu, cov = _gmm_component(P, w, seeds, sig0)
        # region growing from the fitted tree centres over the canopy surface (marker watershed), limited to the
        # crown extent of each Gaussian (Mahalanobis distance <= 3)
        mk = np.zeros((ny, nx), np.int32)
        for k in range(len(mu)):
            c = int(np.clip((mu[k, 0] - x0) / cell, 0, nx - 1)); r = int(np.clip((mu[k, 1] - y0) / cell, 0, ny - 1))
            rr2, cc2 = np.nonzero(cells & (S > 0))
            j = int(np.argmin((cc2 - c) ** 2 + (rr2 - r) ** 2))
            mk[rr2[j], cc2[j]] = k + 1
        F = np.where(cells & (S > 0), Ss, 0.0)
        g = _flood(F, mk)
        for k in range(len(mu)):
            m = (g == k + 1)
            if not m.any():
                continue
            ry, cx_ = np.nonzero(m)
            d = np.column_stack([x0 + (cx_ + 0.5) * cell, y0 + (ry + 0.5) * cell]) - mu[k]
            a, b, c2 = cov[k][0, 0], cov[k][0, 1], cov[k][1, 1]
            det = max(a * c2 - b * b, 1e-9)
            q = (c2 * d[:, 0] ** 2 - 2 * b * d[:, 0] * d[:, 1] + a * d[:, 1] ** 2) / det
            ok = q <= 9.0
            if ok.sum() >= 3:
                lab[ry[ok], cx_[ok]] = nxt + 1
                nxt += 1
    return lab[ri, ci].astype(np.int32), nxt


# ---------------------------------------------------------------------------------------------------------------
# Gaussian check of a finished segmentation: does each tree look like one Gaussian crown, and do neighbouring
# trees look like two? Parameter-free: decided by BIC (a difference of 10 or more is strong evidence).
# ---------------------------------------------------------------------------------------------------------------
def _surface(x, y, h, cell=0.5):
    x0, y0 = float(x.min()), float(y.min())
    ci = ((x - x0) / cell).astype(np.int64); ri = ((y - y0) / cell).astype(np.int64)
    key = ri * (int(ci.max()) + 2) + ci
    order = np.argsort(key, kind="stable")
    ks = key[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    grp = np.cumsum(first) - 1
    hmax = np.zeros(grp[-1] + 1)
    np.maximum.at(hmax, grp, h[order])
    cx = ci[order][first]; cy = ri[order][first]
    return np.column_stack([x0 + (cx + 0.5) * cell, y0 + (cy + 0.5) * cell]), hmax / max(hmax.mean(), 1e-9)


def _moment_gauss(P, w):
    sw = w.sum()
    mu = (w[:, None] * P).sum(axis=0) / sw
    d = P - mu
    cov = (w[:, None, None] * d[:, :, None] * d[:, None, :]).sum(axis=0) / sw + np.eye(2) * 0.25
    return mu, cov


def check_segmentation(x, y, h, ids, story=None, delta=10.0, min_cells=12):
    """{tree id: (flag, partner id, bic gain)}; flag is 'ok', 'merge?' (probably over-segmented: this tree and its
    partner look like one crown) or 'split?' (probably under-segmented: this tree looks like two crowns). The
    'split?' call used to come only from a two-Gaussian BIC test on the tree's own top-surface shape, gated by a
    fixed 2.0 m floor on how far apart the two fitted components had to land -- see the comment at its call site
    below for why that floor is now replaced by _voxel_tails()'s independent near-ground point-density check,
    rather than just loosened."""
    out = {}
    trees = [int(k) for k in np.unique(ids[ids > 0])]
    tstory = {k: (int(np.bincount(story[ids == k].astype(int)).argmax()) if story is not None else 1) for k in trees}
    surf = {}
    for k in trees:
        m = ids == k
        surf[k] = _surface(x[m], y[m], h[m]) if m.sum() >= 8 else None
    for k in trees:
        out[k] = ("ok", 0, 0.0)
        s = surf[k]
        if s is None or len(s[0]) < min_cells:
            continue
        m = ids == k
        P, w = s
        n = len(P)
        mu1, c1 = _moment_gauss(P, w)
        r1 = _gm_em(P, w, mu1[None], c1[None].copy(), np.ones(1), iters=0)
        b1 = _gm_bic(r1[3], 1, n)
        gain = 0.0
        # two Gaussians seeded on the two highest surface points that are at least ~2 m apart
        o = np.argsort(-w)
        a = o[0]
        far = [i for i in o if np.hypot(*(P[i] - P[a])) >= 2.0]
        if far:
            mu2 = np.vstack([P[a], P[far[0]]])
            cov2 = np.array([np.eye(2) * 1.0, np.eye(2) * 1.0])
            r2 = _gm_em(P, w, mu2, cov2, np.array([0.5, 0.5]), iters=30)
            b2 = _gm_bic(r2[3], 2, n)
            gain = b1 - b2
            sep = np.hypot(*(r2[0][0] - r2[0][1]))
            # this used to be "gain > delta and sep >= 2.0 and r2[2].min() >= 0.2" -- a fixed 2.0 m floor on the
            # fitted components' own separation, meant to reject BIC overfitting noise on an otherwise-single
            # crown. It also rejected genuinely fused, closely spaced multi-stem crowns the same way, and it
            # cannot fire at all when two real crowns overlap so completely from above that their combined
            # surface reads as one smooth blob (no canopy-shape evidence exists to seed or reward a split, no
            # matter how real the two trunks underneath are). Kept here only for the case it still gets right:
            # a wide, canopy-visible split, trusted on the Gaussian evidence alone.
            if gain > delta and sep >= 2.0 and r2[2].min() >= 0.2:
                out[k] = ("split?", 0, float(gain))
                continue
        # _voxel_tails() is the replacement: it looks at near-ground point density instead of top-surface shape,
        # so it still catches a real multi-stem crown here even when the canopy above gives no shape to go on at
        # all (the common failure mode above) -- validated down to ~1.2 m stem separation with zero false
        # positives across 274 synthetic trees (see its own docstring). It is an independent, sufficient signal
        # on its own, not just corroboration for the Gaussian test, since that test can be blind to exactly the
        # cases this exists to catch.
        if len(_voxel_tails(x[m], y[m], h[m])) >= 2:
            out[k] = ("split?", 0, float(gain if gain > 0 else delta))
    # neighbours: trees whose cells touch (bounding boxes first, so large plots stay fast)
    bb = {k: (surf[k][0].min(axis=0) - 1.0, surf[k][0].max(axis=0) + 1.0) for k in trees if surf[k] is not None}
    for i, a in enumerate(trees):
        sa = surf[a]
        if sa is None or len(sa[0]) < min_cells:
            continue
        for b in trees[i + 1:]:
            sb = surf[b]
            if sb is None or len(sb[0]) < min_cells or tstory[a] != tstory[b]:
                continue                                       # crowns of different stories overlap on purpose
            if (bb[a][0] > bb[b][1]).any() or (bb[b][0] > bb[a][1]).any():
                continue
            da = np.hypot(sa[0][:, None, 0] - sb[0][None, :, 0], sa[0][:, None, 1] - sb[0][None, :, 1]).min()
            if da > 1.0:
                continue
            P = np.vstack([sa[0], sb[0]]); w = np.concatenate([sa[1], sb[1]]); n = len(P)
            m1, c1 = _moment_gauss(P, w)
            l1 = _gm_em(P, w, m1[None], c1[None].copy(), np.ones(1), iters=0)[3]
            ma, ca = _moment_gauss(*sa); mb, cb = _moment_gauss(*sb)
            pa = w[:len(sa[0])].sum() / w.sum()
            l2 = _gm_em(P, w, np.vstack([ma, mb]), np.array([ca, cb]), np.array([pa, 1 - pa]), iters=0)[3]
            gain = _gm_bic(l2, 2, n) - _gm_bic(l1, 1, n)        # > 0: one Gaussian explains both crowns better
            if gain > 0:
                for t, p in ((a, b), (b, a)):
                    if out[t][0] == "ok" or gain > out[t][2]:
                        out[t] = ("merge?", p, float(gain))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Re-detection pass: on top of a finished, stable segmentation, only the trees check_segmentation already flagged
# as possibly fused ('split?') are "called in" and re-examined with a more sensitive local waveform pass. Every
# other tree -- the vast majority on real data -- is left exactly as the stable pass produced it. Nothing here
# changes auto_scale(), segment() or check_segmentation() themselves.
# ---------------------------------------------------------------------------------------------------------------
def _crown_shape_signals(P, w, cell=0.5):
    """Three forest-ecology-motivated shape signals computed off one tree's own top-surface cells (``P``, ``w``
    from ``_surface()``), each flagging the kind of crown a confident two-peak Gaussian test can still miss: a
    subordinate tree pushed up against a bigger neighbour does not always grow a second distinct summit (what
    ``check_segmentation``'s BIC test looks for) -- competitive asymmetry more often shows up as one-sided,
    lopsided growth into whatever gap is open, which is a SHAPE signature, not a height signature.

      solidity    footprint area / its own convex-hull area -- a well-established, open-grown crown is close to
                  round and convex (solidity near 1); a crown with a neighbour's canopy cutting into one side
                  reads as concave, i.e. a lower solidity, right at that "subduction zone" on its perimeter.
      asym_offset || apex - mass-centroid || / effective radius -- a symmetric crown's highest point sits near
                  the middle of its own footprint; a crown growing lopsidedly around a neighbour has its apex
                  pulled off to one side of its own mass.
      major_skew  standardized third moment of the footprint's mass along its own principal (PCA) axis -- near
                  zero for a symmetric crown, large in magnitude for a footprint with a long "tail" extending to
                  one side (exactly the shape a suppressed tree's crown makes as it reaches around its neighbour).

    Returns (solidity, asym_offset, major_skew), or None if there are too few cells to fit a hull/PCA to."""
    if len(P) < 5:
        return None
    from scipy.spatial import ConvexHull
    area = len(P) * cell * cell
    try:
        hull = ConvexHull(P)
        hull_area = max(float(hull.volume), area, 1e-9)        # 2-D ConvexHull.volume is the polygon's area
    except Exception:                                          # noqa: BLE001  degenerate (collinear) footprint
        return None
    solidity = float(np.clip(area / hull_area, 0.0, 1.0))
    centroid = (w[:, None] * P).sum(axis=0) / max(w.sum(), 1e-9)
    apex = P[int(np.argmax(w))]
    eff_r = max(float(np.sqrt(area / np.pi)), 1e-6)
    asym_offset = float(np.hypot(*(apex - centroid)) / eff_r)
    d = P - centroid
    cov = (d.T * w) @ d / max(w.sum(), 1e-9)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, int(np.argmax(evals))]
    proj = d @ axis
    sd = float(np.sqrt((w * proj ** 2).sum() / max(w.sum(), 1e-9)))
    major_skew = float((w * proj ** 3).sum() / max(w.sum(), 1e-9) / max(sd ** 3, 1e-9)) if sd > 1e-6 else 0.0
    return solidity, asym_offset, major_skew


def _vertical_skew_reversal(px, py, ph, n_bands=4, min_per_band=5):
    """Checks whether a tree's own horizontal mass offset reverses direction from top to bottom. A single real
    tree, even a lopsided one growing around an obstruction, leans fairly consistently the same way at every
    height: its crown's horizontal offset from the tree's overall centroid points roughly the same direction near
    the top as it does lower down. A footprint built out of two separate neighbouring trees instead tends to skew
    toward whichever one of them is denser at a given height -- one side near the top, the opposite side lower
    down -- because the two real crowns are not concentric, just overlapping in this footprint. A reversal in the
    offset DIRECTION across height (not just its magnitude) is therefore the signature of a shared/merged crown
    rather than one real, lopsided tree.

    Bins the tree's own points into ``n_bands`` height bands by point count (top-heaviest band first, so a sparse
    crown tip or base doesn't get its own unreliable, near-empty band), computes each band's horizontal centroid
    offset from the tree's overall centroid, and returns the most negative cosine similarity found between any
    pair of band offsets: near -1 means two bands point in opposite directions (consistent with two merged crowns
    pulling different ways at different heights); near +1 means the crown leans the same way throughout (one real,
    lopsided tree); values near 0 are ambiguous. Returns None if there are too few points, or too few bands end up
    with enough points, to judge."""
    n = len(px)
    if n < min_per_band * 2:
        return None
    cx0, cy0 = float(np.mean(px)), float(np.mean(py))
    order = np.argsort(-ph)                              # top (max height) first
    edges = np.linspace(0, n, n_bands + 1).astype(int)
    offsets = []
    for i in range(n_bands):
        idx = order[edges[i]:edges[i + 1]]
        if len(idx) < min_per_band:
            continue
        offsets.append((float(px[idx].mean()) - cx0, float(py[idx].mean()) - cy0))
    if len(offsets) < 2:
        return None
    offs = np.array(offsets)
    norms = np.linalg.norm(offs, axis=1)
    valid = norms > 1e-6
    if valid.sum() < 2:
        return None
    offs = offs[valid] / norms[valid, None]
    cos = offs @ offs.T
    iu = np.triu_indices(len(offs), k=1)
    return float(cos[iu].min())


def _directed_split_seeds(xs, ys, hs, min_solidity=0.72, max_asym_offset=0.55, max_major_skew=1.1,
                           max_skew_reversal=-0.3):
    """When refine_fused()'s own generic, more-sensitive crest re-detection still finds only one bump, this turns
    the SAME shape evidence that got the tree called in into a concrete split hypothesis instead of giving up --
    the hierarchical-integration step: the shape signals computed in ``_candidates`` are not just a yes/no gate
    that a dumber, direction-blind crest search can then veto outright; when that search comes back empty, their
    own geometry is reused to propose exactly where to look. A reversal in top-to-bottom horizontal lean already
    names two concrete locations (the two most-opposed height bands' own centroids); a skewed/off-centre footprint
    names a direction (its own PCA major axis). Either way this only PROPOSES a 2-way split of the tree's points;
    the proposal still has to clear the same Gaussian-BIC / void-dip / stem-count confirmation bar as every other
    candidate in refine_fused() before anything is actually split -- so a wrong guess here costs nothing, it is
    just one more hypothesis that evidence downstream is free to reject.

    Returns two (x, y) seed points to bipartition the tree's own points around (reversal evidence preferred, since
    it reads the full 3-D point distribution rather than the flattened top surface the other three signals use),
    or None if neither kind of evidence is strong enough to propose a direction."""
    rev = _vertical_skew_reversal(xs, ys, hs)
    if rev is not None and rev < max_skew_reversal:
        n = len(xs)
        order = np.argsort(-hs)
        n_bands = 4
        edges = np.linspace(0, n, n_bands + 1).astype(int)
        offsets = []
        for i in range(n_bands):
            idx = order[edges[i]:edges[i + 1]]
            if len(idx) < 5:
                continue
            offsets.append((float(xs[idx].mean()), float(ys[idx].mean())))
        if len(offsets) >= 2:
            cx0, cy0 = float(np.mean(xs)), float(np.mean(ys))
            offs = np.array(offsets) - np.array([cx0, cy0])
            norms = np.linalg.norm(offs, axis=1)
            valid = norms > 1e-6
            if valid.sum() >= 2:
                vo = offs[valid] / norms[valid, None]
                cos = vo @ vo.T
                iu = np.triu_indices(len(vo), k=1)
                j = int(np.argmin(cos[iu]))
                ii, jj = int(iu[0][j]), int(iu[1][j])
                pts = np.array(offsets)[valid]
                return tuple(pts[ii]), tuple(pts[jj])
    P, w = _surface(xs, ys, hs)
    sig = _crown_shape_signals(P, w)
    if sig is not None:
        solidity, asym_offset, major_skew = sig
        if solidity < min_solidity or asym_offset > max_asym_offset or abs(major_skew) > max_major_skew:
            centroid = (w[:, None] * P).sum(axis=0) / max(w.sum(), 1e-9)
            d = P - centroid
            cov = (d.T * w) @ d / max(w.sum(), 1e-9)
            evals, evecs = np.linalg.eigh(cov)
            axis = evecs[:, int(np.argmax(evals))]
            proj = d @ axis
            sd = float(np.sqrt((w * proj ** 2).sum() / max(w.sum(), 1e-9)))
            if sd > 1e-6:
                return tuple(centroid + axis * sd), tuple(centroid - axis * sd)
    return None


def _nearest_seed_labels(xs, ys, seeds, iters=3):
    """Bipartitions (xs, ys) by nearest of two seed points, refined a couple of k-means-style iterations (each
    side's seed recomputed as its own current centroid) so the boundary isn't pinned to the two literal seed
    locations -- those are only a starting hypothesis for where the two masses are, not the final split line.
    Returns an int array of 1/2 labels, one per point."""
    seed_a = np.array(seeds[0], dtype=float)
    seed_b = np.array(seeds[1], dtype=float)
    P = np.column_stack([xs, ys])
    lab = np.ones(len(xs), dtype=np.int32)
    for _ in range(max(iters, 1)):
        da = np.hypot(*(P - seed_a).T)
        db = np.hypot(*(P - seed_b).T)
        lab = np.where(da <= db, 1, 2)
        if (lab == 1).sum() < 3 or (lab == 2).sum() < 3:
            break
        seed_a = P[lab == 1].mean(axis=0)
        seed_b = P[lab == 2].mean(axis=0)
    return lab


def _candidates(x, y, hag, tree_ids, chk, widen=1.8, min_solidity=0.72, max_asym_offset=0.55, max_major_skew=1.1,
                 max_skew_reversal=-0.3):
    """Which trees to call in for a second look: the ones ``check_segmentation`` already flags 'split?' (a strong,
    confident signal), plus several weaker signals that a confident Gaussian test can miss on a diffuse,
    low-contrast crown -- the kind where two tops are visible by eye but do not clear check_segmentation's own
    threshold: a visibly oversized crown footprint or volume (an outlier against the other trees' crown width or
    depth-weighted volume for their height -- two trees of the same height and base can still carry very different
    crown volumes, and the bigger one is the more likely fusion), or a crown whose own SHAPE looks competitively
    asymmetric rather than merely tall -- low solidity (a concave notch where a neighbour's crown cuts in), a
    high apex-to-centroid offset, or a skewed mass distribution along its own principal axis (see
    ``_crown_shape_signals``), or a crown whose horizontal lean reverses direction from top to bottom (see
    ``_vertical_skew_reversal``) -- a real, single tree's own top-surface footprint can look round and only mildly
    off-centre even while its 3-D mass leans toward two different neighbours at two different heights (the 2-D
    footprint signals above average that away; this one looks through the crown's own height instead). Every
    weaker candidate still has to pass the same Gaussian re-check and local re-detection as a 'split?' tree before
    anything is changed -- this only widens who gets a second look (and, for the local waveform re-pass in
    ``refine_fused``, where in the footprint to look for a second crest), not who gets split."""
    ids = [int(k) for k in np.unique(tree_ids[tree_ids > 0])]
    strong = {k for k in ids if chk.get(k, ("ok",))[0] == "split?"}
    widths, heights, depths, areas = {}, {}, {}, {}
    shapes = {}
    reversals = {}
    for k in ids:
        m = tree_ids == k
        if m.sum() < 8:
            continue
        hk = hag[m]
        heights[k] = float(hk.max())
        widths[k] = float(max(np.ptp(x[m]), np.ptp(y[m])))
        depths[k] = float(hk.max() - hk.min())                 # crude per-tree crown depth proxy (no ground/base
        areas[k] = float(np.ptp(x[m]) * np.ptp(y[m]))          # fit needed here -- just this tree's own points)
        P, w = _surface(x[m], y[m], hk)
        sig = _crown_shape_signals(P, w)
        if sig is not None:
            shapes[k] = sig
        rev = _vertical_skew_reversal(x[m], y[m], hk)
        if rev is not None:
            reversals[k] = rev
    weak = set()
    if len(widths) >= 4:
        hs = np.array(list(heights.values())); ws = np.array(list(widths.values()))
        # expected crown width grows with height; an outlier is a candidate even without a confident Gaussian split
        order = np.argsort(hs)
        med_ratio = float(np.median(ws[order] / np.maximum(hs[order], 1.0)))
        vols = {k: areas[k] * max(depths[k], 0.5) for k in depths}
        hs_v = np.array([heights[k] for k in vols]); vs = np.array([vols[k] for k in vols])
        order_v = np.argsort(hs_v)
        med_vol_ratio = float(np.median(vs[order_v] / np.maximum(hs_v[order_v], 1.0)))
        for k in ids:
            if k in widths and widths[k] > widen * med_ratio * max(heights[k], 1.0):
                weak.add(k)
            if k in vols and vols[k] > widen * med_vol_ratio * max(heights[k], 1.0):
                weak.add(k)
    for k, (solidity, asym_offset, major_skew) in shapes.items():
        if solidity < min_solidity or asym_offset > max_asym_offset or abs(major_skew) > max_major_skew:
            weak.add(k)
    for k, rev in reversals.items():
        if rev < max_skew_reversal:
            weak.add(k)
    return sorted(strong | weak), strong


def _ground_void_ratio(gx, gy, points, cell=1.0, sigma_m=6.0):
    """Ground-return density ratio under each (x, y) in ``points`` vs. the local open-area background (a
    gaussian-smoothed density a few metres across, so a lone noisy cell doesn't decide it). < 1 means the ground is
    darker there than its surroundings -- a void, consistent with something overhead blocking pulses; this is what
    an individual crown's own footprint should look like, not just the saddle between two crowns. Returns None (no
    opinion) if there are too few ground points nearby to judge."""
    if gx is None or len(gx) < 20:
        return None
    x0, y0 = float(gx.min()), float(gy.min())
    nx = int(np.ceil((gx.max() - x0) / cell)) + 2
    ny = int(np.ceil((gy.max() - y0) / cell)) + 2
    ix = np.clip(((gx - x0) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(((gy - y0) / cell).astype(np.int64), 0, ny - 1)
    G = np.zeros((nx, ny)); np.add.at(G, (ix, iy), 1)
    bg = ndi.gaussian_filter(G, sigma_m / cell)
    out = []
    for px, py in points:
        i = int(np.clip((px - x0) / cell, 0, nx - 1)); j = int(np.clip((py - y0) / cell, 0, ny - 1))
        out.append(float(G[i, j] / max(bg[i, j], 0.5)))
    return out


def refine_fused(x, y, hag, tree_ids, min_height=1.0, min_points=8, sensitivity=2.0, min_sep_floor=0.5, delta=10.0,
                 chk=None, widen=1.8, ground=None, stem_points=None, stem_pad=1.5, neighbor_pad=1.5):
    """Call in every tree ``check_segmentation`` flags 'split?', plus any tree whose crown footprint is an outsized
    outlier for its height (a diffuse, low-contrast fusion a strict Gaussian test alone can miss), and re-run the
    waveform detector on just that tree's own points, at ``sensitivity``x the crest sensitivity (smaller min_sep,
    lower min_prominence) than the tile-wide auto_scale() pass used. If that local, more sensitive pass resolves
    >= 2 sub-crowns that are each well populated and a parameter-free 1-vs-2 Gaussian BIC test (the same test
    check_segmentation uses, at a lower bar for the weaker, outlier-only candidates since they already carry other
    evidence) prefers two over one, the tree is split into new ids appended after the current maximum; otherwise it
    is left exactly as it was. ``ground`` is the file's own (x, y, height) ground returns, if available: when given,
    each of the two accepted crowns must also sit over its own patch of suppressed ground density (not just the
    saddle between them) -- validated on synthetic data where every real split showed this on both new crowns, and
    the one borderline split that didn't was the one to be most sceptical of.

    A single real crown can carry several small local maxima of its own -- a lumpy top, a couple of codominant
    branches -- which is exactly the shape this function's local re-detection pass is built to find, so canopy
    evidence alone cannot always tell "one tree with a bumpy crown" from "two trees that happen to touch". When
    ``stem_points`` is given (the unfiltered low returns, any classification -- see refine_merged for why this has
    to be separate from ``tree_ids``), a region-wide stem count (see ``_find_stems``) is used as a decisive
    override in one direction only: finding exactly one real stem under the combined footprint means this is one
    tree regardless of how many bumps its crown has, and the split is called off even if the canopy evidence looked
    convincing. Two or more distinct stems corroborates a split already accepted on canopy evidence (recorded in
    the report, does not loosen the canopy bar itself). No stem found is "cannot confirm either way", same as
    everywhere else this evidence is used, and changes nothing.

    For the weaker, shape/outlier-only candidates (not a confident ``check_segmentation`` 'split?'), the local
    re-detection pass is run over a CLUSTER NEIGHBOURHOOD rather than just the tree's own already-assigned
    points: its own points plus any currently-unassigned ('noise', id 0) point within ``neighbor_pad`` of its
    footprint. This matters specifically for a suppressed tree hiding under a dominant neighbour's canopy: its
    own points are often too few or too sparse to survive ``segment()``'s own min-point compaction and get
    dropped to id 0 rather than merged into any tree id at all -- so restricting re-detection to id == k's own
    points can never recover them, no matter how sensitive the local pass is, since they were never there to
    find. Pulling in the nearby noise gives the local pass the full neighbourhood a human reviewer would also
    look at. A tree this doesn't actually split leaves those neighbourhood points at id 0 exactly as they were
    (nothing is written back except into the newly accepted sub-crowns), so a false trigger costs nothing.
    Confident 'split?' candidates are left on their own points only, unchanged, since that path is already
    validated and widening it isn't needed to fix this particular gap.

    Returns (new_ids, report) where report maps the original tree id to a dict with at least a "flag" of
    'split' or 'kept', for every tree that was called in."""
    ids = tree_ids.copy()
    gx, gy, _gh = ground if ground is not None else (None, None, None)
    sx, sy, sh = stem_points if stem_points is not None else (None, None, None)
    chk = chk if chk is not None else check_segmentation(x, y, hag, ids)
    called_in, strong = _candidates(x, y, hag, ids, chk, widen=widen)
    report = {}
    nxt = int(ids.max()) + 1 if ids.size else 1
    for k in called_in:
        base_m = ids == k
        m = base_m
        if k not in strong and base_m.any():
            bx0, bx1 = x[base_m].min() - neighbor_pad, x[base_m].max() + neighbor_pad
            by0, by1 = y[base_m].min() - neighbor_pad, y[base_m].max() + neighbor_pad
            noise_nearby = (ids == 0) & (hag >= min_height) & (x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1)
            m = base_m | noise_nearby
        n = int(m.sum())
        if n < 2 * min_points:
            report[k] = {"flag": "kept", "reason": "too few points to split safely"}
            continue
        xs, ys, hs = x[m], y[m], hag[m]
        cell, min_sep, min_prom = auto_scale(xs, ys, hs, min_height)
        min_sep = max(min_sep / sensitivity, min_sep_floor)
        min_prom = max(min_prom / sensitivity, 0.1)
        sub, n_sub, _F, _o = _segment(xs, ys, hs, cell, min_sep, 0.3, min_prom)
        keep = [s for s in np.unique(sub[sub > 0]) if (sub == s).sum() >= min_points]
        directed = False
        if len(keep) < 2:
            # hierarchical integration, not override: the generic crest search found no second bump, but the
            # same shape evidence that called this tree in already names a concrete place to look -- try that
            # directly instead of giving up here, whether this tree was called in on a confident 'split?' or a
            # weaker shape/outlier signal. Still just a proposal: it goes through the identical Gaussian-BIC /
            # void-dip / stem-count gate below (at the same bar this tree would otherwise face) as any other
            # candidate, so a wrong guess here is rejected by that evidence, not accepted on its own say-so.
            seeds = _directed_split_seeds(xs, ys, hs)
            if seeds is not None:
                cand_sub = _nearest_seed_labels(xs, ys, seeds)
                cand_keep = [s for s in (1, 2) if (cand_sub == s).sum() >= min_points]
                if len(cand_keep) == 2:
                    sub, keep, directed = cand_sub, cand_keep, True
        if len(keep) < 2:
            report[k] = {"flag": "kept", "reason": "local pass found only one crown"}
            continue
        # confirm with the same parameter-free 1-vs-2 Gaussian BIC test check_segmentation uses, on this tree's
        # own canopy surface, so a local-maxima split is not accepted on local-maxima evidence alone; a tree called
        # in only on the weaker outlier-crown-size evidence still needs this to agree, just at a gentler bar, since
        # check_segmentation already looked at it once with the strict bar and did not flag it
        P, w = _surface(xs, ys, hs)
        if len(P) < 12:
            report[k] = {"flag": "kept", "reason": "too few surface cells for a Gaussian check"}
            continue
        mu1, c1 = _moment_gauss(P, w)
        b1 = _gm_bic(_gm_em(P, w, mu1[None], c1[None].copy(), np.ones(1), iters=0)[3], 1, len(P))
        tops = []
        for s in keep:
            sm = sub == s
            top = np.argmax(np.where(sm, hs, -1e9))
            tops.append((xs[top], ys[top]))
        tops = np.array(tops[:2])                             # a tile-wide check only ever tests the two tallest
        cov2 = np.array([np.eye(2), np.eye(2)])
        r2 = _gm_em(P, w, tops, cov2, np.full(2, 0.5), iters=30)
        b2 = _gm_bic(r2[3], 2, len(P))
        gain = b1 - b2
        sep = np.hypot(*(r2[0][0] - r2[0][1]))
        bar = delta if k in strong else max(2.0, delta * 0.3)
        # void corroboration: if these really are two separate crowns, the canopy surface should dip (a saddle, or
        # a void right below it) somewhere between their two tops, not stay as high as the tops themselves -- the
        # ground/super-void evidence idea. Sampled as the lowest surface level anywhere on the segment joining the
        # two fitted centres (averaged over a small neighbourhood at each sample, since a single grid cell is
        # noisy), compared with the lower of the two peaks. Used only to back up the *weaker*, outlier-crown-size
        # candidates (check_segmentation's own Gaussian test is already strong evidence on its own for 'split?'
        # trees, so it is not re-gated here).
        cell_r = max(float(np.median(np.diff(np.unique(np.round(P[:, 0], 2))))) if len(P) > 3 else 0.5, 0.5)
        ja = int(np.argmin(np.hypot(P[:, 0] - r2[0][0, 0], P[:, 1] - r2[0][0, 1])))
        jb = int(np.argmin(np.hypot(P[:, 0] - r2[0][1, 0], P[:, 1] - r2[0][1, 1])))
        peak_level = min(w[ja], w[jb])
        saddle = peak_level
        for t in (0.35, 0.5, 0.65):
            pt = r2[0][0] * (1 - t) + r2[0][1] * t
            near = np.hypot(P[:, 0] - pt[0], P[:, 1] - pt[1]) <= 1.5 * cell_r
            if near.any():
                saddle = min(saddle, float(w[near].mean()))
        void_evidence = bool(peak_level > 0 and saddle < 0.85 * peak_level)
        # per-lobe ground-void corroboration: a genuine individual crown should cast its own shadow on the ground,
        # not just share a saddle with its neighbour. When real ground returns are available, require this too --
        # it is cheap, real evidence, and the one synthetic case without it was the weakest split found.
        lobe_ratios = _ground_void_ratio(gx, gy, [tuple(r2[0][0]), tuple(r2[0][1])]) if gx is not None else None
        lobe_void = all(r < 0.9 for r in lobe_ratios) if lobe_ratios else None
        if k in strong:
            # check_segmentation's own confident Gaussian test already is strong evidence for this tree -- that
            # path stays a plain, validated gate rather than being folded into the softer combination below.
            ok = gain > bar and sep >= 1.5 and r2[2].min() >= 0.15
            if ok and lobe_void is False:                     # ground data actively argues against it: raise the bar
                ok = gain > 3 * delta
            split_confidence = 1.0 if ok else 0.0
        else:
            # supportive combination, not a single hard AND: the old gate let one weak reading (most often
            # void_evidence, a single noisy saddle sample) veto a tree outright even when every other signal --
            # BIC gain, cluster separation, mixture balance, per-lobe ground shadow -- was strong. Each piece is
            # instead scored 0..1 and combined so a decisive reading on one axis can outweigh a borderline one on
            # another, the same "evidence should support, not override" principle the directed-split proposal
            # above is built on.
            gain_score = float(np.clip(gain / bar, 0.0, 1.5) / 1.5)
            sep_score = float(np.clip(sep / 1.5, 0.0, 1.5) / 1.5)
            balance_score = float(np.clip(r2[2].min() / 0.15, 0.0, 1.5) / 1.5)
            void_score = 1.0 if void_evidence else 0.25
            lobe_score = 1.0 if lobe_void else (0.2 if lobe_void is False else 0.6)
            split_confidence = (0.35 * gain_score + 0.15 * sep_score + 0.15 * balance_score
                                 + 0.20 * void_score + 0.15 * lobe_score)
            # floor, not another veto-by-itself: the other signals can support a borderline-but-positive gain over
            # the line, but a *negative* gain means the one-crown model is the objectively better fit, which no
            # amount of void/lobe/balance support should be allowed to outvote.
            ok = split_confidence >= 0.55 and gain > 0
        # bottom-up override: a decisive stem count beats the canopy's opinion of itself. One real stem under this
        # whole footprint means the "two bumps" the local pass found are one tree's own crown shape, not two trees.
        stems = None
        if ok and sx is not None:
            lo_x, hi_x = xs.min() - stem_pad, xs.max() + stem_pad
            lo_y, hi_y = ys.min() - stem_pad, ys.max() + stem_pad
            near = (sx >= lo_x) & (sx <= hi_x) & (sy >= lo_y) & (sy <= hi_y)
            fx = np.concatenate([xs, sx[near]]); fy = np.concatenate([ys, sy[near]]); fh = np.concatenate([hs, sh[near]])
            stems = _ground_anchored_stems(fx, fy, fh, _find_stems(fx, fy, fh))
            if len(stems) == 1:
                ok = False
        if not ok:
            reason = ("one real stem under the whole footprint -- a single tree's own crown shape, not two trees"
                      if stems is not None and len(stems) == 1 else
                      "Gaussian check / void dip did not confirm the local split")
            report[k] = {"flag": "kept", "reason": reason, "bic_gain": float(gain), "void_evidence": void_evidence,
                        "lobe_void_ratios": lobe_ratios, "stems": stems, "split_confidence": split_confidence}
            continue
        idx = np.nonzero(m)[0]
        for j, s in enumerate(keep):
            new_id = k if j == 0 else nxt
            if j > 0:
                nxt += 1
            ids[idx[sub == s]] = new_id
        ids[idx[~np.isin(sub, keep)]] = 0                     # thin noise the local pass could not assign
        report[k] = {"flag": "split", "n_new": len(keep), "bic_gain": float(gain), "void_evidence": void_evidence,
                     "lobe_void_ratios": lobe_ratios, "stems": stems, "split_confidence": split_confidence,
                     "evidence": "gaussian" if k in strong else ("directed shape split" if directed else "outsized crown")}
    return ids, report


# ---------------------------------------------------------------------------------------------------------------
# Merge correction: the mirror image of refine_fused() above, for check_segmentation()'s 'merge?' side. A pair is
# flagged the moment its BIC gain crosses 0, which is sensitive but, on real point clouds, noisy: two merely
# adjacent trees cross it by chance far more often than two genuinely touching crowns do. Nothing here is actually
# merged on the flag alone -- it is corroborated the same way refine_fused corroborates a split, just mirrored.
# ---------------------------------------------------------------------------------------------------------------
def _ring_score(x, y, hag, slice_m=1.0, min_pts=12):
    """Self-contained copy of treemetrics.descending_circle()'s grid-connected-components idea, kept local so
    treewave.py stays loadable standalone (dynloaded, or run as a bare script) without importing a sibling module.
    Returns a 0 (the combined footprint clearly splits into two lobes somewhere between top and base) .. 1 (stays
    one blob all the way down) score, or None if there are too few points / too little height range to judge."""
    x, y, hag = (np.asarray(a, dtype=float) for a in (x, y, hag))
    if len(x) < min_pts:
        return None
    top = float(hag.max())
    lo = float(max(hag.min(), top - 0.7 * (top - hag.min())))
    if top - lo < slice_m:
        return None
    n_bands = n_split = 0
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
    return None if n_bands == 0 else round(1.0 - n_split / n_bands, 2)


def _cluster_xy(px, py, gap):
    """Group 2D points into separate horizontal locations with a grid-connected-components pass (the same idea
    used throughout this module for ground-anchor clustering and ring scoring). Returns a list of (count, cx, cy,
    mask) for each cluster found, largest first; empty if there are no points. ``mask`` is the exact boolean
    membership into (px, py) -- callers needing "which of my original points are in this cluster" must use it
    rather than re-deriving membership with a distance threshold from (cx, cy), which is not reliable: an
    elongated or multi-lobed cluster (an entirely normal shape for this grid-connected-components pass to produce)
    can have points genuinely further from its own median than the clustering ``gap`` itself, which would silently
    produce an empty re-derived set."""
    if len(px) == 0:
        return []
    cell = max(gap / 1.5, 1e-6)
    ix = np.floor((px - px.min()) / cell).astype(np.int64)
    iy = np.floor((py - py.min()) / cell).astype(np.int64)
    grid = np.zeros((int(ix.max()) + 3, int(iy.max()) + 3), bool)
    grid[ix + 1, iy + 1] = True
    grid = ndi.binary_dilation(grid, iterations=1)
    lab, ncomp = ndi.label(grid, structure=np.ones((3, 3), bool))
    point_lab = lab[ix + 1, iy + 1]
    out = []
    for c in range(1, ncomp + 1):
        cm = point_lab == c
        out.append((int(cm.sum()), float(np.median(px[cm])), float(np.median(py[cm])), cm))
    out.sort(key=lambda t: -t[0])
    return out


_PRECISE_CLUSTERS_DENSE_N = 50_000   # above this, query_pairs' own pair-count can run away on TLS-density input
                                      # (sub-cm point spacing near a scanned trunk base means a 0.4 m radius query
                                      # can neighbour many thousands of points each, producing an unbounded number
                                      # of pairs -- this is what actually throws std::bad_alloc on real dense TLS
                                      # plots, not tree count or plot size) -- see _voxel_grid_reduce() below.


def _voxel_grid_reduce(px, py, cell):
    """Collapses (px, py) to one representative point per occupied ``cell``-sized grid cell (mean position), plus
    ``inv``, the per-input-point index of its cell's row in the reduced arrays -- the same grid-grouping trick
    ``_surface()`` uses, generalised to return the inverse mapping so a caller can push a result computed on the
    (far fewer) reduced points back onto every original point. Used by ``_precise_clusters`` to keep connectivity
    graphs built from real TLS-density point counts (hundreds of thousands to millions of points within a single
    tree's near-ground footprint) from blowing up a cKDTree radius query's own pair count -- the actual cause of
    the std::bad_alloc crashes this exists to avoid, not a precision concession: a grid several times finer than
    any ``gap`` this module clusters at still preserves the connectivity result almost exactly (see
    ``_precise_clusters``'s own widened query radius for the small, deliberately-conservative margin that covers
    the rest)."""
    x0, y0 = float(px.min()), float(py.min())
    ci = ((px - x0) / cell).astype(np.int64); ri = ((py - y0) / cell).astype(np.int64)
    key = ri * (int(ci.max()) + 2) + ci
    uniq, inv = np.unique(key, return_inverse=True)
    n_cells = len(uniq)
    cx = np.bincount(inv, weights=px, minlength=n_cells) / np.bincount(inv, minlength=n_cells)
    cy = np.bincount(inv, weights=py, minlength=n_cells) / np.bincount(inv, minlength=n_cells)
    return cx, cy, inv


def _precise_clusters(px, py, gap):
    """Precise single-linkage connectivity at ``gap`` (a cKDTree radius graph + connected components), unlike
    ``_cluster_xy``'s grid-and-dilate approach, which bridges real separations several times wider than its own
    ``gap`` parameter -- validated during this function's development (``_cluster_xy`` bridged separations up to
    2.5 m+ at gap=0.8 and behaved inconsistently at smaller gaps), which makes it unsuitable wherever resolving a
    sub-2 m separation actually matters, as it does for every caller of this helper. Returns a list of
    (count, mean_x, mean_y, mask) per cluster, largest first; ``mask`` is boolean membership into (px, py).

    Above ``_PRECISE_CLUSTERS_DENSE_N`` points, the radius graph is built on a voxel-reduced stand-in (one point
    per small grid cell, see ``_voxel_grid_reduce``) rather than every raw point, and the resulting component
    labels are mapped back onto every original point -- real TLS near-ground data can pack hundreds of thousands
    of points into one tree's base footprint, and running ``cKDTree.query_pairs`` directly on that many points at
    this function's sub-metre ``gap`` is what throws ``std::bad_alloc`` (the query's own pair count, not the tree
    count or plot size, is what runs away). The reduction cell is kept well under ``gap`` and the query radius is
    widened by the cell's own diagonal, so two points connected (or not) by the full-resolution graph are, to a
    negligible margin, connected (or not) by the reduced one too."""
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    px, py = np.asarray(px, float), np.asarray(py, float)
    n = len(px)
    if n == 0:
        return []
    if n > _PRECISE_CLUSTERS_DENSE_N:
        cell = max(gap / 8.0, 0.02)
        cx, cy, inv = _voxel_grid_reduce(px, py, cell)
        n_cells = len(cx)
        if n_cells > _PRECISE_CLUSTERS_DENSE_N:           # pathological: even the reduced grid is still huge --
            cell = gap / 3.0                              # fall back to a coarser cell rather than risk the same
            cx, cy, inv = _voxel_grid_reduce(px, py, cell)  # crash one level down
        radius = gap + cell * 2 ** 0.5
        pairs = cKDTree(np.column_stack([cx, cy])).query_pairs(radius, output_type="ndarray")
        if len(pairs) == 0:
            lab_cells, ncomp = np.arange(len(cx)), len(cx)
        else:
            g = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(cx), len(cx)))
            ncomp, lab_cells = connected_components(g, directed=False)
        lab = lab_cells[inv]                              # every original point inherits its cell's component
    else:
        pairs = cKDTree(np.column_stack([px, py])).query_pairs(gap, output_type="ndarray")
        if len(pairs) == 0:
            lab, ncomp = np.arange(n), n
        else:
            g = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            ncomp, lab = connected_components(g, directed=False)
    out = []
    for c in range(ncomp):
        m = lab == c
        if not m.any():                                   # a component can vanish from the point-level labels if
            continue                                       # every point mapping to it happens to sit in a cell
        out.append((int(m.sum()), float(px[m].mean()), float(py[m].mean()), m))
    out.sort(key=lambda t: -t[0])
    return out


def _void_profile_valley(px, py, c1, c2, strip=0.5, step=0.15, valley_frac=0.3):
    """The same "strip profile, peaks and valleys" idiom ``_field()`` uses to separate two crowns from the canopy
    surface (overlapping strips across the tile, upper envelope, ``find_peaks`` + the minimum between consecutive
    peaks as the valley) -- applied here to one stem footprint's own horizontal point density instead, at
    trunk/strip scale rather than crown/tile scale, as the decisive check for a candidate split: a true empty void
    between two trunks is the real decision boundary, not merely "two point clusters happened to fall into
    different connectivity components" (``_precise_clusters``, used only to propose where the two candidate
    centres are) -- a profile built from counts along the axis, not a single nearest-neighbour hop, is far less
    easily fooled by one stray bridging point than a pure connectivity graph is, and a real void reads as a clear,
    near-zero trough between two real humps rather than a borderline single-point gap.

    Bins point counts in a ``strip``-wide corridor along the line from ``c1`` to ``c2`` into ``step``-wide steps,
    and requires the lowest bin in the middle half of that line (where a real void between two distinct trunks
    must sit, not at either end where one trunk's own point scatter simply thins out) to fall to no more than
    ``valley_frac`` of the stronger of the two end thirds' own peaks -- the same relative-depth idea
    ``_field()``'s valley-finding uses, just without needing a smoothed continuous profile at this much smaller,
    noisier scale."""
    d = float(np.hypot(c2[0] - c1[0], c2[1] - c1[1]))
    if d < step * 3:
        return False
    ux, uy = (c2[0] - c1[0]) / d, (c2[1] - c1[1]) / d
    u = (px - c1[0]) * ux + (py - c1[1]) * uy
    w = -(px - c1[0]) * uy + (py - c1[1]) * ux
    m = np.abs(w) <= strip / 2
    if m.sum() < 4:
        return False
    edges = np.arange(0.0, d + step, step)
    if len(edges) < 4:
        return False
    cnt, _ = np.histogram(u[m], edges)
    third = max(1, len(cnt) // 3)
    mid = cnt[third:len(cnt) - third]
    if len(mid) == 0:
        return False
    peak = max(float(cnt[:third].max()), float(cnt[-third:].max()), 1.0)
    return float(mid.min()) <= valley_frac * peak


def _climb_tails(x, y, hag, cx, cy, pad_radius, anchor_h, base_gap=0.4, bin_m=1.0, climb_m=3.0, min_bin_pts=2,
                 min_split_bins=2, min_bin_frac=0.15):
    """Catches the one real case ``_voxel_tails()``'s own flat base band cannot: two trunks standing close enough
    at the very base to read as one blob there, but that visibly pull apart into two separate columns within the
    first few metres above it -- exactly what tracing trunks by eye in a dense, bunched cluster shows (confirmed
    against real QGIS screenshots of closely bunched trunks this was built to check), and a one-slice base check
    structurally cannot see. Scoped to just ``cx``, ``cy``'s own padded footprint (``pad_radius``) so this never
    pulls in an unrelated neighbouring tree's points, and capped at a shallow ``climb_m`` above the base band:
    further up, ordinary crown foliage is dense enough that any trunk-scale connectivity collapses into one blob
    regardless of how many real stems are underneath, which is exactly why ``_find_stems`` and ``check_segmentation``
    exist to pick up from here, not this function.

    Climbs ``bin_m`` at a time. ``_precise_clusters`` only proposes where the candidate trunk centres might be at
    each slice -- however many there are, not just two: a dense, packed clump can hold three or more real stems,
    and this checks every pairwise gap among whatever clusters a slice shows, not only the two biggest. The actual
    decision is ``_void_profile_valley``'s check for a genuine empty corridor between each pair (see its own
    docstring for why a density valley is used over raw point connectivity) -- every pair must show one, not just
    the largest two, or the slice does not count as split at all that bin. A candidate cluster must also clear
    ``min_bin_frac`` of that one slice's own point count, not just the absolute ``min_bin_pts`` floor: at the low
    ``min_bin_pts`` needed to find anything at realistic sparse-ALS trunk-return counts, a handful of stray points
    inside an ordinary clump of near-ground litter can otherwise register as a second "cluster" by pure chance --
    caught on a real synthetic tree carrying an unrelated understory clump folded into its own base footprint,
    which this fraction floor rejects and the absolute floor alone did not. A split only counts once that full set
    of pairwise voids holds for ``min_split_bins`` consecutive bins -- one noisy slice opening a gap by chance
    (bark texture, an incidental low branch stub, sparse sampling) must not flip the call on its own -- and, even
    then, only once every side has its own genuine near-ground return under it (``_true_ground_anchor_ok``, at its
    own candidate position, not the original merged blob's) -- a stray low branch on one side of a genuinely
    single trunk can bulk up a slice there without that side ever being rooted itself. Returns [] (stays one tree)
    or one ``{"x", "y", "n"}`` dict per confirmed stem (two or more) once a persistent, void-corroborated,
    independently ground-anchored split is confirmed. Validated on synthetic data only; treat as an estimate the
    same way ``_voxel_tails()``'s own 1.2 m figure is, not a guarantee, until checked against real multi-stem data."""
    run = 0
    last_big = None
    m0 = np.hypot(x - cx, y - cy) <= pad_radius
    a = anchor_h
    while a < anchor_h + climb_m:
        msl = m0 & (hag >= a) & (hag < a + bin_m)
        idx = np.nonzero(msl)[0]
        if len(idx) < min_bin_pts * 2:
            run = 0
            last_big = None
            a += bin_m
            continue
        px, py = x[idx], y[idx]
        clumps = _precise_clusters(px, py, base_gap)
        # both an absolute floor and a share of this one slice's own points: min_bin_pts alone, loosened enough to
        # find anything at realistic sparse ALS trunk-return counts, also lets a handful of stray points inside an
        # otherwise-ordinary clump of near-ground litter (bark texture, understory leaf litter folded into this
        # tree's own footprint) register as a second "cluster" purely by chance -- confirmed on a real synthetic
        # tree carrying an unrelated understory clump as part of its own base, which this fraction floor rejects.
        big = [c for c in clumps if c[0] >= min_bin_pts and c[0] >= min_bin_frac * len(idx)]
        all_void = len(big) >= 2 and all(_void_profile_valley(px, py, big[i][1:3], big[j][1:3])
                                         for i in range(len(big)) for j in range(i + 1, len(big)))
        if all_void:
            run += 1
            last_big = big
            if run >= min_split_bins:
                out = []
                for n, cx_, cy_, _m in last_big:
                    if not _true_ground_anchor_ok(x, y, hag, cx_, cy_, radius=pad_radius):
                        out = None
                        break
                    out.append({"x": round(cx_, 2), "y": round(cy_, 2), "n": n})
                if out:
                    return out
        else:
            run = 0
            last_big = None
        a += bin_m
    return []


def _voxel_tails(x, y, hag, gap=0.4, min_tail_pts=10, min_tail_frac=0.25, anchor_abs=2.5, anchor_frac=0.15,
                 climb_m=3.0):
    """Shape-only evidence of more than one stem under a single crown id, independent of both the canopy-top
    Gaussian split test (``check_segmentation``, which structurally cannot separate two real tops closer than its
    own 2 m seed-distance floor) and the point-density stem ladder (``_find_stems``, which needs an actual trunk
    return reaching up through the canopy -- rare at ALS density). Looks only at the base of the tree: the same
    genuinely-near-true-ground band used everywhere else in this module (``anchor_abs``/``anchor_frac``, as in
    ``_find_stems``/``_true_ground_anchor_ok``), where two real, separately-rooted trunks leave two separate low
    point masses even when their crowns fully merge higher up, and a genuinely single tree does not.

    A fraction of the tree's own total height, tried first, is the wrong band: for a tall tree that reaches well up
    into the lower crown itself, where real foliage is naturally sparse and clumped from canopy self-shading --
    producing exactly the kind of multi-blob false split this function exists to avoid, confirmed on a real
    synthetic forest (26 of 63 single, genuinely one-stem trees falsely split). The ground-anchor band stays inside
    the narrow bare-stem zone below any real crown on every tree checked.

    Clustering here is a true single-linkage connectivity at ``gap`` (a cKDTree radius graph, not
    ``_cluster_xy``'s grid-and-dilate approach -- that grid bridges real separations several times wider than its
    own ``gap`` parameter, which is fine for its own, coarser ground-anchor use but hides exactly the 1-2 m
    separations this function exists to resolve). ``gap`` is kept well under the Gaussian test's 2 m floor so two
    real, separately-rooted trunks as close as ~1.2 m (validated on synthetic trunk-width-scale base scatter) still
    come out as two distinct, unbridged components, while a single real trunk's own narrow base footprint -- plus
    whatever small gaps sparse ALS sampling leaves in it -- stays one.

    A component only counts as a real tail -- not sampling noise or a stray low branch -- if it holds at least
    ``min_tail_pts`` points AND at least ``min_tail_frac`` of all the base points; a single tree's own slightly
    uneven base litter almost never splits that evenly. Returns a list of {"x", "y", "n"} for each tail found (empty
    if there is only one, i.e. nothing here contradicts the existing single-tree id). The 1.2 m figure above comes
    from a synthetic base-scatter width chosen to look like a real trunk footprint, not from real-data validation --
    treat the exact resolvable separation as an estimate, not a guarantee, until checked against real labelled
    multi-stem trees.

    One real case this flat band structurally cannot see: two trunks standing closer together than ``gap`` right
    at the ground, so their base litter never separates into two components here at all, but that visibly pull
    apart within the first metre or two above it (exactly what a person tracing trunks by eye in a dense, bunched
    real cluster sees). When exactly one valid base cluster survives the filtering above, ``_climb_tails`` checks
    that one specific case -- climbing just that footprint a little further up and looking for a persistent,
    void-corroborated split -- before this settles for "one tree"; see its own docstring for how."""
    x, y, hag = np.asarray(x, float), np.asarray(y, float), np.asarray(hag, float)
    if len(x) < min_tail_pts * 2:
        return []
    top = float(hag.max())
    anchor_h = min(anchor_abs, anchor_frac * top)
    base = hag < anchor_h
    bx, by, bh = x[base], y[base], hag[base]
    n = len(bx)
    if n < min_tail_pts * 2:
        return []
    clusters = []
    for cnt, cx, cy, m in _precise_clusters(bx, by, gap):
        if cnt < min_tail_pts or cnt < min_tail_frac * n:
            continue
        # the same branch-vs-trunk corroboration used everywhere else a "stem" is confirmed (_true_ground_anchor_ok):
        # a drooping branch can sag into this same anchor band and build a cluster here purely from its own foliage,
        # without ever reaching genuinely near the true ground the way a real trunk's own base always does -- so a
        # cluster only counts as a tail once it has its own real near-ground return, not just enough points
        # somewhere in the wider anchor band.
        if not _true_ground_anchor_ok(bx[m], by[m], bh[m], cx, cy, radius=1e9):
            continue
        clusters.append((cnt, cx, cy, m))
    if len(clusters) >= 2:
        clusters.sort(key=lambda t: -t[0])
        return [{"x": round(cx, 2), "y": round(cy, 2), "n": cnt} for cnt, cx, cy, _m in clusters]
    if len(clusters) == 1:
        cnt, cx, cy, m = clusters[0]
        # pad wide enough to catch both halves of a touching-at-base pair once they start to diverge, but still
        # scoped to this one footprint, not the whole tree -- a multiple of the single blob's own spread, with a
        # floor so a very tight, low-point-count base still gets a workable window to climb within.
        pad_radius = max(2.5 * float(np.hypot(bx[m].std(), by[m].std())), 1.5)
        climbed = _climb_tails(x, y, hag, cx, cy, pad_radius, anchor_h, base_gap=gap, climb_m=climb_m)
        if climbed:
            return climbed
    return []


def stem_lowreturn_evidence(x, y, hag, cx, cy, radius, tree_height_m, bin_m=0.5, xy_tol=0.3, void_radius=1.0,
                            void_ratio=0.4, min_bin_pts=1, max_low_frac=0.5, abs_cap_m=6.0, min_run=3):
    """Diagnostic only -- like ``stem_evidence``/``stem_ladder_n``, this never splits, merges or otherwise changes
    a tree. It exists for exactly the case every splitting mechanism in this module gives up on: real ALS under
    canopy dense enough that almost no light -- and so almost no sensor pulse -- reaches the ground at all, down
    to a literal handful of returns total in the tree's whole lower half (confirmed against hand-traced real BR01
    screenshots where a person can still follow a faint vertical streak by eye that no density-based clustering
    here can act on safely). Too weak and too easily confused with ordinary sparse noise to drive a segmentation
    decision -- which is exactly why this is additive-only, a corroborating score column next to the ones that
    already exist, not a new splitting pass.

    Scoped to the tree's own *lower half* (``max_low_frac`` of its own ``tree_height_m``, capped at ``abs_cap_m``):
    a stem is only ever genuinely visible below the live crown, and scaling the band to each tree's own height
    (rather than a fixed metre figure, as every other check in this module uses) matters specifically here because
    this runs on trees short enough that a fixed band would reach into mid-crown, and on trees tall enough that a
    fixed band would stop short of the ground-floor sparsity this is built for.

    Climbs that band in ``bin_m`` slices from the ground up, carrying forward a single candidate (x, y) -- the
    mean of whatever points fall within ``xy_tol`` of the previous slice's column, or any point in the first slice
    that has one at all, since a column this sparse cannot afford to demand two points to start one. A slice keeps
    the column alive only when the void check corroborates it, the same idea ``_void_profile_valley`` uses
    elsewhere in this module but applied radially around one candidate rather than between two: the density of
    points immediately around the candidate (within ``xy_tol``) must clearly exceed the density in the ring just
    outside it (out to ``void_radius``), by at least ``void_ratio`` -- a real thin stem returns a few points
    surrounded by air, while an ordinary patch of sparse litter or low foliage returns points at roughly even
    density in every direction, voids included. Breaks the run (not the whole climb) whenever a slice has too few
    points or fails the void check; a single bad slice should not erase a real column either side of it, so the
    *longest* run is what is returned, not merely a run that must last to the top of the band.

    Returns ``(run, reach_m)`` -- the number of bins in the longest void-corroborated run and the height it
    reached -- both ``0``/``0.0`` when nothing persists for at least ``min_run`` bins. ``min_run`` defaults to 3,
    not 2: at the point counts this is meant for (as few as ten-odd returns across the whole checked band), two
    consecutive bins can satisfy the void check by pure chance on ordinary diffuse litter with no real column at
    all -- measured directly (0/200 false positives at ``min_run=3`` vs. 13/200 at ``min_run=2`` on synthetic
    diffuse-litter trials), at the cost of real recall on the true-stem case (roughly 40% vs. 75% in the same
    trials). That trade is taken deliberately here, the same way it was for every splitting mechanism in this
    module: a corroborating score a user might actually act on is worse wrong than it is incomplete. Validated on
    synthetic data only; treat as a soft corroborating signal, never a confirmation, until checked against real
    labelled sparse-canopy data."""
    x, y, hag = np.asarray(x, float), np.asarray(y, float), np.asarray(hag, float)
    m0 = np.hypot(x - cx, y - cy) <= radius
    if not m0.any():
        return 0, 0.0
    xl, yl, hl = x[m0], y[m0], hag[m0]
    low_max = min(max_low_frac * tree_height_m, abs_cap_m)
    if low_max <= 0:
        return 0, 0.0
    core_area = np.pi * xy_tol ** 2
    ring_area = np.pi * (void_radius ** 2 - xy_tol ** 2)
    col = None
    run = 0
    best_run, best_reach = 0, 0.0
    a = 0.0
    while a < low_max:
        msl = (hl >= a) & (hl < a + bin_m)
        idx = np.nonzero(msl)[0]
        if len(idx) < min_bin_pts:
            col, run = None, 0
            a += bin_m
            continue
        px, py = xl[idx], yl[idx]
        if col is None:
            near = np.arange(len(px))                       # first live slice: anything in the band can seed a column
        else:
            near = np.nonzero(np.hypot(px - col[0], py - col[1]) <= xy_tol)[0]
        if len(near) == 0:
            col, run = None, 0
            a += bin_m
            continue
        ccx, ccy = float(px[near].mean()), float(py[near].mean())
        d = np.hypot(xl - ccx, yl - ccy)
        core_n = int(np.count_nonzero((d <= xy_tol) & msl))
        ring_n = int(np.count_nonzero((d > xy_tol) & (d <= void_radius) & msl))
        core_density = core_n / core_area
        ring_density = (ring_n / ring_area) if ring_area > 0 else 0.0
        if core_density > 0 and ring_density <= void_ratio * core_density:
            run += 1
            col = (ccx, ccy)
            if run > best_run:
                best_run = run
                best_reach = a + bin_m
        else:
            col, run = None, 0
        a += bin_m
    if best_run < min_run:
        return 0, 0.0
    return best_run, round(best_reach, 2)


def stem_heat_raster(x, y, hag, cell=0.5, low_max_m=6.0, radius=None, **evidence_kw):
    """A top-down "heat map" view of ``stem_lowreturn_evidence``, evaluated at every occupied grid cell of the
    sub-canopy points in this area -- not just at one already-segmented tree's own apex, the way the per-tree CSV
    column uses it. Built for exactly what gets hand-traced on a screenshot: "is there a tail of the canopy here,
    even a noisy one" -- answered by scanning a whole area at once rather than one candidate location someone
    already picked out, so a real stem that landed under the wrong tree id, straddled a tree boundary, or never
    got assigned to any crown at all (ground/understory noise, in segmentation terms) still shows up wherever it
    actually sits.

    Reuses ``stem_lowreturn_evidence`` exactly, cell by cell, rather than a second implementation of the same
    check -- everything already validated and tuned there (the void-ring corroboration, the 3-bin persistence
    floor that keeps diffuse litter from reading as a stem) applies here unchanged; this is a different way of
    looking at the same evidence, not a different, less-tested one. ``low_max_m`` plays the same role as
    ``stem_lowreturn_evidence``'s own height-scaled band, but fixed rather than per-tree here, since a raster
    has no single tree to scale against -- pick it to roughly match the shortest live crown base in the area
    being scanned, the same reasoning that function's own docstring gives for why a fixed band is the wrong
    choice when a per-tree height is available and the right one when it is not.

    Only cells that hold at least one point are evaluated; an empty cell is ``NODATA`` (``-1``), not ``0`` --
    "no data to check" and "checked, found nothing" are kept apart on the raster rather than folded into the same
    zero. One evidence check per occupied cell makes this expensive on a dense tile: meant for a focused area
    someone is already looking at closely (a drawn transect, one suspect tree's footprint), not a default part of
    a full run across every tile.

    Returns ``(x0, y0, cell, grid)``: ``grid[row, col]`` is the run length centred on that cell (see
    ``stem_lowreturn_evidence``'s own return value), row 0 at the lowest y. ``x0``, ``y0`` are the grid's own
    lower-left corner, so ``grid[row, col]`` covers ``(x0 + col*cell, y0 + row*cell)`` to ``(... + cell, ... +
    cell)`` -- the same corner-origin convention as a north-up raster, for a caller that wants to write this
    straight out as a GeoTIFF alongside the run's existing CDM."""
    x, y, hag = np.asarray(x, float), np.asarray(y, float), np.asarray(hag, float)
    NODATA = -1
    low = hag < low_max_m
    if not low.any():
        return 0.0, 0.0, cell, np.zeros((0, 0), np.int16)
    xl, yl, hl = x[low], y[low], hag[low]
    x0, y0 = float(xl.min()), float(yl.min())
    col_i = np.floor((xl - x0) / cell).astype(np.int64)
    row_i = np.floor((yl - y0) / cell).astype(np.int64)
    ncols, nrows = int(col_i.max()) + 1, int(row_i.max()) + 1
    grid = np.full((nrows, ncols), NODATA, np.int16)
    occupied = sorted(set(zip(row_i.tolist(), col_i.tolist())))
    # radius generous enough to see the void ring around any cell's own candidate column, not just the cell's
    # own exact footprint -- a column can legitimately sit nearer one edge of its cell than its centre.
    r = radius if radius is not None else evidence_kw.get("void_radius", 1.0) + cell
    for row, c in occupied:
        ccx, ccy = x0 + (c + 0.5) * cell, y0 + (row + 0.5) * cell
        run, _reach = stem_lowreturn_evidence(xl, yl, hl, ccx, ccy, r, low_max_m,
                                              max_low_frac=1.0, abs_cap_m=low_max_m, **evidence_kw)
        grid[row, c] = run
    return x0, y0, cell, grid


def _density_scaled_min_pts(x, y, hag, min_height=1.0, base=2):
    """Scale the stem walk's "is this bin occupied" bar to point density, the same density tiers ``auto_scale``
    already uses for crest detection, but only upward from ``base``. A dense TLS/ULS collection can put many
    points from ordinary foliage noise into any small 0.25-0.3 m-radius column by chance, so the bar for calling a
    slice of that column "occupied" has to rise with density or that noise starts reading as a stem; a sparse ALS
    cloud is left at ``base`` rather than loosened further, since loosening was never validated and this whole
    feature's safety rests on the 0-false-positive guarantee measured at that fixed bar. Reuses auto_scale's own
    cell-size tiers (0.25 m = dense, 0.35 m = medium, 0.5 m = sparse) rather than recomputing density separately."""
    try:
        cell, _min_sep, _min_prom = auto_scale(x, y, hag, min_height)
    except Exception:                                           # noqa: BLE001  density read is best-effort
        return base
    if cell <= 0.25:
        return max(base, 4)
    if cell <= 0.35:
        return max(base, 3)
    return base


def _true_ground_anchor_ok(x, y, hag, cx, cy, radius=0.3, ground_h=1.3, min_pts=2):
    """True if (cx, cy) has at least ``min_pts`` points genuinely near the true ground (``hag < ground_h``,
    breast height by default) within ``radius`` -- not just below ``_find_stems``'s own ``anchor_abs`` ceiling,
    which for a tall tree can sit as high as 2.5 m and so can be satisfied by a drooping branch's own lowest
    foliage without that branch ever actually reaching the ground. A real trunk's base always leaves at least a
    few returns this close to the ground (sparse and noisy as they may be -- see ``_stem_under_point``'s own
    docstring on exactly that noise); a branch, which starts well above the ground and hangs in open air, does
    not. Used as a second, independent check on a stem ``_find_stems`` already reports, never to find a stem on
    its own -- so a real stem that happens to fail it changes nothing (``_find_stems`` already required a longer,
    harder-to-fake continuous run), while a branch's false stem is correctly downgraded to no evidence."""
    col = np.hypot(x - cx, y - cy) <= radius
    return int((hag[col] < ground_h).sum()) >= min_pts


def _ground_anchored_stems(x, y, hag, stems, **kw):
    """Filter a ``_find_stems`` result down to the ones with a genuine near-ground return under them (see
    ``_true_ground_anchor_ok``) -- the same branch-vs-trunk corroboration ``_stem_under_point`` applies to its own
    top-down candidates, applied here to the bottom-up ladder's output before any caller treats its count as
    decisive evidence for a split or a merge."""
    return [s for s in stems if _true_ground_anchor_ok(x, y, hag, s["x"], s["y"], **kw)]


def _find_stems(x, y, hag, radius=0.3, bin_m=1.0, min_reach_m=4.0, anchor_abs=2.5, anchor_frac=0.15,
                min_anchor_pts=5, cluster_gap=1.0, min_pts_per_bin=2, max_gap_bins=1, max_ladders=4,
                search_radius=None):
    """Count the distinct, genuine stems visible in a region of points -- not one tree's worth, a whole patch that
    may hold several trees. A modern, dense ALS/ULS collection occasionally lets enough pulses slip past the
    canopy at an angle to register real returns down the trunk, all the way to the ground; most collections never
    do. Where it does, this is much more direct evidence of how many trees are really here than any amount of
    canopy-shape inference.

    Works as a literal voxel ladder: clusters the region's near-ground points (genuinely near the ground, not just
    low relative to a tall tree, which a drooping branch can also satisfy) into separate horizontal anchor
    locations with a grid-connected-components pass, then, from each anchor, climbs one ``bin_m``-tall voxel slice
    at a time, re-centring on wherever the trunk's own points actually are in that slice rather than assuming a
    fixed (x, y) all the way up -- a real trunk sways a little, and tracking it is what makes this a voxel *ladder*
    (each rung's position follows from the one below it) rather than one static column, which also means a trunk
    that genuinely wanders more than ``radius`` between slices breaks the ladder there instead of being silently
    accepted. If a rung's points resolve into two separated clumps (the same grid-connected-components check,
    applied within this one slice) each carrying at least half of ``min_pts_per_bin``, the ladder branches into two
    independent ladders from there -- two trunks that touched at the ground but diverge going up are two stems,
    not one, even though the ground-anchor clustering below could not tell them apart (and conversely, a ladder
    that climbs straight through ``min_reach_m`` without ever splitting is one stem, however many small local
    maxima its eventual crown has). ``max_gap_bins`` lets one occluded slice through without ending a ladder.
    Returns a list of confirmed stems, each ``{"x", "y", "reach_m", "n"}``; an empty list means no stem evidence
    either way (the normal case for most sensors), not that there is only one tree -- callers must not treat "no
    stems found" as "found one stem". Tuned against synthetic data to produce zero false stems on 80 real
    'merge?'-flagged regions (none of which have a genuine stem in the simulator) while still detecting an injected
    dense column, correctly rejecting a handful of scattered low noise points, and correctly resolving two stems
    that touch at the ground into two ladders once they diverge."""
    x, y, hag = (np.asarray(a, dtype=float) for a in (x, y, hag))
    if len(x) < min_anchor_pts:
        return []
    # a wider gather window would let two real stems standing further apart than `radius` both show up in the same
    # slice instead of the second one simply falling outside the circle -- but tried at 2x-3x radius, that same
    # widening pulled in enough unrelated near-ground noise on synthetic data to produce false stems where there
    # were none (validated: 0 false positives at radius, several at a widened radius), which is the one guarantee
    # this function cannot give up, since callers treat a false "confirmed stem" as license to merge or split real
    # trees. So the gather stays at the same tight `radius` a single trunk is tracked with: this catches two trunks
    # that diverge by more than `radius` while still within one anchor cluster, not two that stay closer together
    # than that the whole way up -- those are only caught when the base-anchor clustering below already separates
    # them (i.e. their ground positions are more than `cluster_gap` apart), which is the common real case.
    search_radius = search_radius if search_radius is not None else radius
    top = float(hag.max())
    anchor_h = min(anchor_abs, anchor_frac * top)
    near = hag <= anchor_h
    if near.sum() < min_anchor_pts:
        return []
    anchors = _cluster_xy(x[near], y[near], cluster_gap)
    stems = []
    for n_anchor, bx, by, anchor_mask in anchors:
        if n_anchor < min_anchor_pts:
            continue
        lo_h = float(np.median(hag[near][anchor_mask]))
        # one ladder per branch point: each is a dict tracking its current head position and climb so far
        ladders = [{"x": bx, "y": by, "reach": 0, "gap": 0, "n": 0, "x0": bx, "y0": by}]
        finished = []
        a = lo_h
        while ladders and a <= lo_h + 60.0:                 # safety cap: no tree this tall
            next_ladders = []
            for rung in ladders:
                if len(next_ladders) + len(finished) >= max_ladders:   # cap branching so one noisy patch
                    finished.append(rung)                               # can't blow up into dozens of "stems"
                    continue
                # gather wide (to catch a possible second trunk) but cluster tight (so the two have to be genuinely
                # separated, not just two ends of one noisy blob) -- see the note on search_radius above.
                m = (hag >= a) & (hag < a + bin_m) & (np.hypot(x - rung["x"], y - rung["y"]) <= search_radius)
                if int(m.sum()) < min_pts_per_bin:
                    rung["gap"] += 1
                    if rung["gap"] > max_gap_bins:
                        finished.append(rung)
                    else:
                        next_ladders.append(rung)
                    continue
                clumps = _cluster_xy(x[m], y[m], radius)
                major = [c for c in clumps if c[0] >= max(2, min_pts_per_bin / 2)]
                if len(major) >= 2:                          # the trunk(s) here resolve into >= 2 separate rungs
                    for j, (cnt_c, cx_, cy_, _cm) in enumerate(major[:2]):
                        branch = rung if j == 0 else dict(rung, x0=rung["x0"], y0=rung["y0"])
                        branch["x"], branch["y"] = cx_, cy_
                        branch["reach"] += 1
                        branch["gap"] = 0
                        branch["n"] += cnt_c
                        next_ladders.append(branch)
                elif len(major) == 1:                        # follow the one real clump's own position, not the
                    cnt_c, cx_, cy_, _cm = major[0]           # raw window total -- the wider gather can otherwise
                    rung["x"], rung["y"] = cx_, cy_           # pull in unrelated noise that inflates the count
                    rung["reach"] += 1
                    rung["gap"] = 0
                    rung["n"] += cnt_c
                    next_ladders.append(rung)
                else:                                         # nothing in the window reached "major" on its own
                    rung["gap"] += 1
                    if rung["gap"] > max_gap_bins:
                        finished.append(rung)
                    else:
                        next_ladders.append(rung)
            ladders = next_ladders
            a += bin_m
        finished.extend(ladders)
        for rung in finished:
            reach_m = rung["reach"] * bin_m
            if reach_m >= min_reach_m:
                stems.append({"x": round(rung["x0"], 2), "y": round(rung["y0"], 2),
                             "reach_m": round(reach_m, 1), "n": rung["n"]})
    return stems


def _stem_under_point(x, y, hag, cx, cy, radius=0.25, dbh_h=1.3, check_span_m=4.0, bin_m=1.0, min_pts_per_bin=2,
                      max_gap_bins=1, require_ground_anchor=True, anchor_abs=2.5, anchor_frac=0.15, min_anchor_pts=2):
    """Check for a stem directly beneath a known point -- typically a crown's own local maximum, projected
    straight down to the ground -- rather than discovering a ground-anchor location independently the way
    ``_find_stems`` does. This sidesteps that function's own ambiguity: two real trunks standing closer together
    at the base than the ground-anchor clustering's grid can resolve still get checked here as two separate
    columns, because the column position comes from the crown above, not from re-clustering the ground below.

    The window checked starts at ``dbh_h`` (1.3 m, the standard breast-height trunk measurement) rather than at
    the ground itself, and runs ``check_span_m`` further up: root flare and ground litter right at 0 m are the
    noisiest part of a real trunk return, while the first few metres above breast height are the cleanest,
    straightest run of any real stem. Radius defaults tighter than ``_find_stems`` (0.25 m vs 0.3 m) to match a
    typical trunk's own diameter rather than the wider margin a ground-anchor cluster needs.

    A column that passes the dbh_h-to-check_span_m run on its own is not yet trustworthy by itself: a drooping
    branch of the *same* tree, foliage hanging below the point it is checked at, can leave exactly this kind of
    continuous vertical return without ever being a second tree's trunk. The one thing a branch practically never
    does is leave a return near the true ground the way a real trunk's own base does -- so when
    ``require_ground_anchor`` is set (the default), a confirmed-looking column is only accepted once this same
    column also has at least ``min_anchor_pts`` points in a near-ground band (``_find_stems``'s own ``anchor_abs``/
    ``anchor_frac`` convention: whichever is lower of an absolute ceiling and a fraction of this tree's own
    height), exactly the corroboration a hanging branch's foliage, which starts well above the ground and never
    reaches it, cannot produce. This can only turn an existing false "confirmed" into a correct "not confirmed" --
    a genuine trunk's own sparse root-flare returns almost always clear so low a bar -- never the other way, so it
    cannot introduce a false split that was not already possible before. Returns (reach_m, n); reach_m capped at
    check_span_m, 0 means no evidence (the tree may simply be shorter than dbh_h + check_span_m, or the ground
    anchor was missing, neither of which is itself evidence against a stem -- callers should treat 0 here the
    same as an empty list from ``_find_stems``: "cannot confirm", not "no stem")."""
    col = np.hypot(x - cx, y - cy) <= radius
    h_col = hag[col]
    reach, gap, a = 0, 0, dbh_h
    while a < dbh_h + check_span_m + 1e-9:
        cnt = int(((h_col >= a) & (h_col < a + bin_m)).sum())
        if cnt >= min_pts_per_bin:
            reach += 1
            gap = 0
        else:
            gap += 1
            if gap > max_gap_bins:
                break
        a += bin_m
    reach_m = reach * bin_m
    n = int(((h_col >= dbh_h) & (h_col < dbh_h + reach_m)).sum())
    if reach_m > 0 and require_ground_anchor:
        top = float(hag.max()) if hag.size else dbh_h
        anchor_h = min(anchor_abs, anchor_frac * top)
        anchor_n = int(((h_col >= 0) & (h_col < anchor_h)).sum())
        if anchor_n < min_anchor_pts:
            return 0.0, 0
    return round(reach_m, 1), n


def refine_by_stems(x, y, hag, tree_ids, stem_points, min_points=8, stem_pad=1.0, max_new=2, min_height=1.0,
                    sensitivity=2.0, min_sep_floor=0.5):
    """Voxelize every already-segmented tree's own footprint and check it for a stem ladder (see ``_find_stems``),
    entirely independent of ``check_segmentation``'s canopy-shape test -- a crown can look like one smooth blob
    from above (so the Gaussian test never calls it in, and refine_fused never gets a chance to look) while two
    real trunks stand underneath it, and this is the only one of this module's checks built to catch exactly that.
    ``stem_points`` is the unfiltered low-return set (any classification, not just this tree's own min_height-
    filtered points -- see refine_merged for why that separation matters), widened by ``stem_pad`` around the
    tree's own footprint so a stem just outside its margin still counts.

    No evidence found is the ordinary case for most sensors and leaves the tree untouched. Two independent lines
    of bottom-up evidence feed the same decision, since ``_find_stems``'s ground-anchor clustering has one real
    blind spot: two trunks standing closer together at their base than its grid can resolve read as a single
    anchor, so a ladder it discovers from the ground up can miss them. Where the canopy's own crest detection
    (the same ``_segment`` ``refine_fused`` uses, run again at ``sensitivity``x finer on just this tree's own
    points) already resolves >= 2 local maxima, each one is checked directly: ``_stem_under_point`` projects it
    straight down to the ground and looks for a stem in that exact column, sidestepping the ground-clustering
    ambiguity entirely, because the column position comes from the crown above rather than from re-clustering the
    ground below. Two local maxima that each confirm their own stem this way is decisive on its own. Failing that,
    ``_find_stems``'s ground-up ladder count is still checked (it catches the common case -- two trees far enough
    apart to cluster cleanly -- that the canopy test might miss if the fused crown reads as one blob from above).
    Either way, once two real stems are confirmed, the crown is split along the canopy's own watershed boundary
    when local maxima were found (the ridge where the two basins' gradient descents meet, not a straight cut), or
    a flat nearest-stem split when the canopy gave no shape to follow at all. One stem found by either method
    corroborates the id as already correct and changes nothing; more than ``max_new`` is at least as likely to be
    noise as that many real trunks, so it is left alone. Returns (new_ids, report) keyed by the original tree id,
    for every tree with enough points to be worth checking."""
    ids = tree_ids.copy()
    sx, sy, sh = stem_points
    report = {}
    nxt = int(ids.max()) + 1 if ids.size else 1
    for k in sorted(int(v) for v in np.unique(ids) if v > 0):
        m = ids == k
        n = int(m.sum())
        if n < min_points:
            continue
        xs, ys, hs = x[m], y[m], hag[m]
        idx = np.nonzero(m)[0]
        lo_x, hi_x = xs.min() - stem_pad, xs.max() + stem_pad
        lo_y, hi_y = ys.min() - stem_pad, ys.max() + stem_pad
        near = (sx >= lo_x) & (sx <= hi_x) & (sy >= lo_y) & (sy <= hi_y)
        fx = np.concatenate([xs, sx[near]]); fy = np.concatenate([ys, sy[near]]); fh = np.concatenate([hs, sh[near]])
        mpb = _density_scaled_min_pts(fx, fy, fh, min_height)

        comps, tops, sub = [], {}, None
        if n >= 2 * min_points:
            try:
                cell, min_sep, min_prom = auto_scale(xs, ys, hs, min_height)
                min_sep = max(min_sep / sensitivity, min_sep_floor)
                min_prom = max(min_prom / sensitivity, 0.1)
                sub, n_sub, _F, _o = _segment(xs, ys, hs, cell, min_sep, 0.3, min_prom)
                comps = [c for c in np.unique(sub[sub > 0]) if (sub == c).sum() >= max(4, min_points // 2)]
                for c in comps:
                    cm = sub == c
                    ti = np.argmax(np.where(cm, hs, -1e9))
                    tops[c] = (xs[ti], ys[ti])
            except Exception:                                   # noqa: BLE001  canopy re-detection is best-effort
                comps, tops, sub = [], {}, None

        boundary = stems_out = evidence = None
        td_note = None                                       # a single top-down confirmation, kept in case the
                                                               # bottom-up ladder below finds nothing at all -- one
                                                               # real stem is still worth recording on the tree, even
                                                               # though it is not enough on its own to split anything
        if len(comps) >= 2:
            # top-down: each local maximum checked independently right beneath itself, not via a shared ground-
            # anchor cluster that two close trunks could bridge together the same way _find_stems's grid can.
            reach = {c: _stem_under_point(fx, fy, fh, *tops[c], min_pts_per_bin=mpb) for c in comps}
            confirmed = sorted([c for c in comps if reach[c][0] > 0], key=lambda c: -reach[c][0])
            if len(confirmed) == 1:
                c1 = confirmed[0]
                td_note = {"flag": "kept", "stems": [{"x": round(tops[c1][0], 2), "y": round(tops[c1][1], 2),
                           "reach_m": reach[c1][0], "n": reach[c1][1]}],
                           "reason": "1 local maximum confirmed a stem beneath it -- one tree, crown left as-is"}
            if len(confirmed) >= 2:
                c1, c2 = confirmed[:2]
                side2 = [c for c in comps if np.hypot(*(np.subtract(tops[c], tops[c2]))) <
                         np.hypot(*(np.subtract(tops[c], tops[c1])))]
                boundary = np.isin(sub, side2)
                unassigned = sub == 0
                if unassigned.any():
                    du1 = np.hypot(xs[unassigned] - tops[c1][0], ys[unassigned] - tops[c1][1])
                    du2 = np.hypot(xs[unassigned] - tops[c2][0], ys[unassigned] - tops[c2][1])
                    boundary[unassigned] = du2 < du1
                stems_out = [{"x": round(tops[c1][0], 2), "y": round(tops[c1][1], 2), "reach_m": reach[c1][0],
                             "n": reach[c1][1]}, {"x": round(tops[c2][0], 2), "y": round(tops[c2][1], 2),
                             "reach_m": reach[c2][0], "n": reach[c2][1]}]
                evidence = "two local maxima, each independently confirmed by a direct stem projection beneath it"

        if boundary is None:
            stems = _ground_anchored_stems(fx, fy, fh, _find_stems(fx, fy, fh, min_pts_per_bin=mpb))
            if len(stems) != 2:
                if stems:
                    report[k] = {"flag": "kept", "reason": f"{len(stems)} stem ladder(s) -- "
                                 + ("one tree, crown left as-is" if len(stems) == 1 else "ambiguous, left as-is"),
                                 "stems": stems}
                elif td_note is not None:
                    report[k] = td_note
                continue
            s1, s2 = stems
            stems_out = stems
            # try the canopy's watershed boundary (if local maxima were found above) before falling back to a
            # flat split: project each stem up to the local maximum closest to it, then follow the flood-fill's
            # own basin membership -- the actual seam between the two crowns, not a straight cut through them.
            if len(comps) >= 2:
                d1 = {c: np.hypot(tops[c][0] - s1["x"], tops[c][1] - s1["y"]) for c in comps}
                d2 = {c: np.hypot(tops[c][0] - s2["x"], tops[c][1] - s2["y"]) for c in comps}
                claim1 = min(comps, key=lambda c: d1[c])
                claim2 = min(comps, key=lambda c: d2[c])
                if claim1 != claim2:
                    side2 = [c for c in comps if d2[c] < d1[c]]
                    boundary = np.isin(sub, side2)
                    unassigned = sub == 0
                    if unassigned.any():
                        du1 = np.hypot(xs[unassigned] - s1["x"], ys[unassigned] - s1["y"])
                        du2 = np.hypot(xs[unassigned] - s2["x"], ys[unassigned] - s2["y"])
                        boundary[unassigned] = du2 < du1
                    evidence = "two stem ladders, each matched to its own local-maximum crown via the canopy's watershed"
            if boundary is None:
                d1 = np.hypot(xs - s1["x"], ys - s1["y"])
                d2 = np.hypot(xs - s2["x"], ys - s2["y"])
                boundary = d2 < d1
                evidence = "two stem ladders under one crown (flat split, canopy gave no shape to follow)"

        new_id = nxt; nxt += 1
        ids[idx[boundary]] = new_id
        report[k] = {"flag": "split", "n_new": 2, "new_id": new_id, "stems": stems_out, "evidence": evidence}
    return ids, report


def refine_merged(x, y, hag, tree_ids, chk=None, delta=10.0, min_gain=None, local_quantile=0.8, ring_bar=0.55,
                   ground=None, min_points=8, require_stem=True, stem_points=None, stem_pad=1.5):
    """Decide, with corroborated evidence, which of check_segmentation()'s 'merge?' pairs are really one crown.
    check_segmentation flags a pair the instant its 1-vs-2 Gaussian BIC gain crosses 0 -- a cheap, sensitive first
    pass, but on real, noisy point clouds that bar alone is crossed by chance far more often than it is crossed by
    a genuine fusion (a forest tile can flag hundreds of merely-adjacent pairs this way). Before actually merging
    two ids, three things have to agree: (1) the gain clears a real margin, not just 0 -- the same ``delta`` margin
    check_segmentation's own split test uses, OR, if that is stricter than what this tile's own flagged pairs look
    like, the ``local_quantile`` of this tile's own merge-candidate gains (the "use the other trees as a proxy for
    what is normal here" idea: a sparse, easy tile and a dense, confusing one do not share one global noise floor);
    (2) the combined footprint's ring/descending-circle score (see ``_ring_score``) stays a single blob most of the
    way down, not a dumbbell; and (3) -- the decisive check, when ``require_stem`` is true (the default) -- a
    region-wide stem count (see ``_find_stems``) finds exactly one real stem in the combined footprint. Canopy
    shape and ground shadow (the ``ground=`` / per-lobe-void check, still run as a fallback when a caller sets
    ``require_stem=False``) cannot tell two touching real crowns apart from one fused one -- validated on synthetic
    data, where that evidence alone merged real trees together on roughly half of the tiles it fired on. A stem
    count is direct evidence instead of an inference, but most sensors never register one at all: no stem evidence
    is treated as "cannot confirm", not as "one stem", so most 'merge?' pairs are correctly left untouched. The
    stem count itself can only see what ``tree_ids`` carries, but the caller's own ``min_height`` filter (the one
    ``segment()`` applies) throws out real near-ground stem returns before they ever get an id -- so for the stem
    check to see anything in practice, pass the raw, unfiltered low returns (any classification, not just this
    pair's assigned points) as ``stem_points=(x, y, h)``; they are restricted to a ``stem_pad``-metre-padded box
    around the pair's combined footprint before being handed to ``_find_stems``. Without ``stem_points``, the stem
    check runs on the pair's already-assigned points alone, which in practice almost never contains a real stem.
    Each tree merges at most once per call, strongest-gain pair first. Returns (new_ids, report) keyed by the
    (lower, higher) original id pair, with a "flag" of 'merged' or 'kept'."""
    ids = tree_ids.copy()
    gx, gy, _gh = ground if ground is not None else (None, None, None)
    sx, sy, sh = stem_points if stem_points is not None else (None, None, None)
    chk = chk if chk is not None else check_segmentation(x, y, hag, ids)
    pairs = {}
    for k, v in chk.items():
        flag, partner, gain = v[0], v[1], v[2]
        if flag != "merge?" or not partner:
            continue
        a, b = (int(k), int(partner)) if k < partner else (int(partner), int(k))
        if (a, b) not in pairs or gain > pairs[(a, b)]:
            pairs[(a, b)] = float(gain)
    report = {}
    if not pairs:
        return ids, report
    gains = np.array(list(pairs.values()))
    bar = max(delta, float(np.quantile(gains, local_quantile))) if min_gain is None else min_gain
    order = sorted(pairs, key=lambda p: -pairs[p])
    merged_away = set()
    for a, b in order:
        if a in merged_away or b in merged_away:
            report[(a, b)] = {"flag": "kept", "reason": "one side already merged with a stronger pair this pass"}
            continue
        gain = pairs[(a, b)]
        ma, mb = ids == a, ids == b
        na, nb = int(ma.sum()), int(mb.sum())
        if na < min_points or nb < min_points:
            report[(a, b)] = {"flag": "kept", "reason": "too few points on one side to confirm safely", "bic_gain": gain}
            continue
        if gain < bar:
            report[(a, b)] = {"flag": "kept", "reason": "BIC gain below the confirmation bar", "bic_gain": gain, "bar": round(bar, 2)}
            continue
        mx, my, mh = x[ma | mb], y[ma | mb], hag[ma | mb]
        ring = _ring_score(mx, my, mh)
        if ring is not None and ring < ring_bar:
            report[(a, b)] = {"flag": "kept", "reason": "ring/descending-circle check still sees two lobes",
                              "bic_gain": gain, "ring_score": ring}
            continue
        # the decisive check: count the actual stems in the combined footprint, where a dense enough sensor makes
        # that possible at all. Canopy shape and a shared ground shadow cannot tell two touching real crowns apart
        # from one fused one -- validated on synthetic data, where that evidence alone merged real trees together
        # about half the time on dense tiles. A genuine stem count is direct evidence instead of an inference:
        # exactly one stem confirms it, two or more rejects it outright (even overriding a high BIC gain), and no
        # stem evidence at all (by far the most common case -- most sensors never register this) falls back to not
        # merging, rather than falling back to the canopy-only evidence that was shown unreliable. segment()'s own
        # min_height filter excludes real low stem returns from ever getting a tree id in the first place, so the
        # combined tree-id points alone (mx, my, mh) would never show a stem at all; stem_points is the unfiltered
        # low-return set collected separately for exactly this, restricted here to the pair's local footprint.
        if sx is not None:
            lo_x, hi_x = mx.min() - stem_pad, mx.max() + stem_pad
            lo_y, hi_y = my.min() - stem_pad, my.max() + stem_pad
            near_region = (sx >= lo_x) & (sx <= hi_x) & (sy >= lo_y) & (sy <= hi_y)
            fx = np.concatenate([mx, sx[near_region]])
            fy = np.concatenate([my, sy[near_region]])
            fh = np.concatenate([mh, sh[near_region]])
        else:
            fx, fy, fh = mx, my, mh
        stems = _ground_anchored_stems(fx, fy, fh, _find_stems(fx, fy, fh))
        if require_stem:
            if len(stems) == 1:
                pass                                          # exactly one stem: proceed to merge below
            elif len(stems) >= 2:
                report[(a, b)] = {"flag": "kept", "reason": f"{len(stems)} distinct stems found in the combined footprint -- two real trees",
                                  "bic_gain": gain, "ring_score": ring, "stems": stems}
                continue
            else:
                report[(a, b)] = {"flag": "kept", "reason": "no stem evidence available to confirm a merge "
                                  "(canopy/ring agreement alone was validated as unreliable)", "bic_gain": gain, "ring_score": ring}
                continue
        void_ratio = None
        if gx is not None:
            top_a = (float(x[ma][np.argmax(hag[ma])]), float(y[ma][np.argmax(hag[ma])]))
            top_b = (float(x[mb][np.argmax(hag[mb])]), float(y[mb][np.argmax(hag[mb])]))
            mid = ((top_a[0] + top_b[0]) / 2, (top_a[1] + top_b[1]) / 2)
            r = _ground_void_ratio(gx, gy, [mid])
            void_ratio = r[0] if r else None
            if void_ratio is not None and void_ratio >= 0.9:
                report[(a, b)] = {"flag": "kept", "reason": "ground between the two tops is not suppressed (an open gap, not a shared shadow)",
                                  "bic_gain": gain, "ring_score": ring, "mid_void_ratio": void_ratio}
                continue
        ids[mb] = a
        merged_away.add(b)
        report[(a, b)] = {"flag": "merged", "bic_gain": gain, "ring_score": ring, "mid_void_ratio": void_ratio, "stems": stems}
    return ids, report


# ---------------------------------------------------------------------------------------------------------------
# Continuous tree acceptability: everything above decides, for each tree id, whether and how to re-cut its own
# footprint. This instead scores the id you are left with at the end of all of that -- not a second split/merge
# decision, just "how much does this one look like a real, single tree" -- as one continuous number per id, the
# same supportive-combination idea used for split_confidence above: several partial, individually-fallible signals
# averaged together rather than any one of them vetoing the score outright.
# ---------------------------------------------------------------------------------------------------------------
def tree_confidence(x, y, hag, tree_ids, min_points=8, ground=None, stem_points=None):
    """A continuous 0..1 "how acceptable is this as one real tree" score per tree id, instead of the hard
    accept/keep-as-is calls the split/merge refinement passes above make. Every signal here is something this
    module already computes for other purposes, reused and normalised to 0..1, then combined by a weighted
    average so no single borderline reading can veto the score by itself -- a sparse but otherwise clean, well
    formed crown should not drop to near-zero just because it has few points, nor should one missing stem anchor
    alone sink an otherwise textbook crown. Trees this is least confident about are the ones most worth a human
    (or a stricter automated pass) looking at again; it does not relabel or split anything itself.

      shape      mean of solidity, (1 - asym_offset) and (1 - |major_skew|) from ``_crown_shape_signals`` -- a
                 round, centred, symmetric footprint scores high; a lopsided, concave one (exactly what
                 ``_candidates`` calls in for a second look) scores low.
      vertical   ``_vertical_skew_reversal`` rescaled from [-1, 1] to [0, 1] -- a crown that leans the same way
                 from top to bottom scores high; one whose lean reverses direction (the merged-crown signature)
                 scores low.
      density    this tree's own point count against ``min_points``, saturating at 3x the floor -- a crown barely
                 above the minimum that let it survive at all is less trustworthy than a well-sampled one, but
                 this is capped at 1.0 quickly rather than rewarding "more points" indefinitely.
      depth      crown depth (top - bottom) against height, clipped to a plausible 0.1..0.9 band -- a "crown"
                 that is almost perfectly flat (a thin slice, not a real crown volume) or spans its entire own
                 height (base touching apex, no discernible crown break) scores low.
      stem       when ``stem_points`` is given: exactly one real stem under this footprint scores high (strong
                 corroboration this is one real tree); two or more scores low (this id itself may be an
                 unresolved merge); none found is treated as weakly neutral, not penalised outright, since sparse
                 or occluded stem returns are common and absence of evidence here is not strong evidence of
                 absence. Left out of the average entirely (not scored) when ``stem_points`` is not supplied.

    Returns {tree_id: score}, for every id with >= 1 point; ids too small for a given signal to compute just drop
    that signal from their own average rather than penalising them with a default."""
    ids = [int(k) for k in np.unique(tree_ids[tree_ids > 0])]
    gx, gy, _gh = ground if ground is not None else (None, None, None)
    sx, sy, sh = stem_points if stem_points is not None else (None, None, None)
    out = {}
    for k in ids:
        m = tree_ids == k
        n = int(m.sum())
        if n < 1:
            continue
        xs, ys, hs = x[m], y[m], hag[m]
        scores, weights = [], []

        sig = None
        if n >= 5:
            P, w = _surface(xs, ys, hs)
            sig = _crown_shape_signals(P, w)
        if sig is not None:
            solidity, asym_offset, major_skew = sig
            shape_score = float(np.clip(
                (solidity + (1 - np.clip(asym_offset, 0, 1)) + (1 - np.clip(abs(major_skew), 0, 1))) / 3, 0, 1))
            scores.append(shape_score); weights.append(0.30)

        rev = _vertical_skew_reversal(xs, ys, hs) if n >= 10 else None
        if rev is not None:
            scores.append(float(np.clip((rev + 1) / 2, 0, 1))); weights.append(0.25)

        density_score = float(np.clip(n / max(3 * min_points, 1), 0, 1))
        scores.append(density_score); weights.append(0.15)

        height = float(hs.max())
        if height > 1e-6:
            depth_frac = float((hs.max() - hs.min()) / height)
            depth_score = float(np.clip(1 - abs(depth_frac - 0.5) / 0.4, 0, 1))
            scores.append(depth_score); weights.append(0.10)

        if sx is not None:
            lo_x, hi_x = xs.min() - 1.5, xs.max() + 1.5
            lo_y, hi_y = ys.min() - 1.5, ys.max() + 1.5
            near = (sx >= lo_x) & (sx <= hi_x) & (sy >= lo_y) & (sy <= hi_y)
            fx = np.concatenate([xs, sx[near]]); fy = np.concatenate([ys, sy[near]]); fh = np.concatenate([hs, sh[near]])
            stems = _ground_anchored_stems(fx, fy, fh, _find_stems(fx, fy, fh))
            if len(stems) == 1:
                scores.append(1.0); weights.append(0.20)
            elif len(stems) >= 2:
                scores.append(0.1); weights.append(0.20)
            # len(stems) == 0: no opinion, left out of the average rather than penalised

        out[k] = float(np.average(scores, weights=weights)) if scores else 0.5
    return out
