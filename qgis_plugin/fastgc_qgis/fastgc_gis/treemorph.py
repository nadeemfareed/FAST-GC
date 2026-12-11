"""Morphology test for segmented trees: every tree is a Gaussian, so its sides must not protrude.

Each canopy segment gets a robust super-Gaussian surface z = H*exp(-(r/s)^(2p)) centred on its top. Surface cells
that stand clearly above that Gaussian are protrusions: a crown part that does not belong to this tree. A protrusion
is returned to the neighbour whose own Gaussian explains it (it was stolen from that tree), or, when no neighbour
explains it and it has a peak of its own, it becomes a new, smaller tree (typically at the foot of a taller one).
Understory segments that lie completely inside a crown Gaussian above them are the lower parts of that crown and are
given back to it. Needs numpy and scipy only."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares


def _cells(x, y, h, cell):
    ix = np.floor((x - x.min()) / cell).astype(np.int64)
    iy = np.floor((y - y.min()) / cell).astype(np.int64)
    nx, ny = ix.max() + 1, iy.max() + 1
    top = np.full(nx * ny, -1.0)
    flat = ix * ny + iy
    np.maximum.at(top, flat, h)
    have = top > -0.5
    cx = x.min() + (np.arange(nx * ny) // ny + 0.5) * cell
    cy = y.min() + (np.arange(nx * ny) % ny + 0.5) * cell
    return cx[have], cy[have], top[have]


def gauss(r, H, s, p):
    return H * np.exp(-(np.maximum(r, 0.0) / s) ** (2.0 * p))


def fit_tree(x, y, h, cell=0.5):
    """Robust Gaussian surface of one segment: returns dict(cx, cy, H, s, p, rmse) or None."""
    if len(x) < 12:
        return None
    k = int(np.argmax(h))
    cx0, cy0, H = float(x[k]), float(y[k]), float(h[k])
    gx, gy, gz = _cells(x, y, h, cell)
    if len(gx) < 6:
        return None
    r = np.hypot(gx - cx0, gy - cy0)
    rmax = max(r.max(), 1.0)

    def res(q):
        s, p = q
        return gz - gauss(r, H, s, p)

    best = None
    for s0 in (0.35 * rmax, 0.6 * rmax, rmax):
        sol = least_squares(res, [s0, 1.0], bounds=([0.3, 0.5], [3.0 * rmax + 1, 3.0]), loss="soft_l1", f_scale=0.6)
        if best is None or sol.cost < best.cost:
            best = sol
    s, p = best.x
    e = gz - gauss(r, H, s, p)
    return dict(cx=cx0, cy=cy0, H=H, s=float(s), p=float(p), rmse=float(np.sqrt(np.mean(np.minimum(e, 0) ** 2))),
                rmax=float(rmax))


def predict(fit, x, y):
    return gauss(np.hypot(x - fit["cx"], y - fit["cy"]), fit["H"], fit["s"], fit["p"])


def refine(x, y, h, ids, story, tol_abs=1.2, tol_rel=0.08, min_cells=5, min_pts=15, cell=0.5, give_back=True,
           support=None, allow_new=True, hosts=None):
    """Applies the morphology test. `support(x, y)` may be a function returning True where an independent source
    (a void peak) confirms a tree at that place. Returns new ids, story, and a log (list of dicts)."""
    ids = ids.copy()
    story = story.copy()
    log = []
    nxt = int(ids.max()) + 1
    fits = {}
    for i in np.unique(ids[(ids > 0) & (story == 1)]):
        m = ids == i
        f = fit_tree(x[m], y[m], h[m], cell)
        if f:
            fits[int(i)] = f
    # 1. understory segments that sit inside a crown above them are lower crown parts: give them back
    if give_back:
        for i in np.unique(ids[(ids > 0) & (story == 2)]):
            m = np.nonzero(ids == i)[0]
            cxm, cym, hm = x[m].mean(), y[m].mean(), h[m].max()
            host, hbest = None, 0.0
            for j, f in fits.items():
                d = np.hypot(cxm - f["cx"], cym - f["cy"])
                above = predict(f, x[m], y[m])
                inside = float(np.mean(above > h[m] + 0.5))
                if d <= 1.2 * f["rmax"] and inside > 0.8 and inside > hbest:
                    host, hbest = j, inside
            if host is not None:
                ids[m] = host
                story[m] = 1
                log.append(dict(kind="give_back", seg=int(i), to=host, n=int(len(m))))
    # 2. protrusions of canopy segments
    for i, f in list(fits.items()):
        if hosts is not None and i not in hosts:
            continue
        m = np.nonzero(ids == i)[0]
        if len(m) < 20:
            continue
        pred = predict(f, x[m], y[m])
        e = h[m] - pred
        tol = max(tol_abs, tol_rel * f["H"])
        prot = e > tol
        if prot.sum() < min_pts:
            continue
        # cluster the protruding points on a coarse grid
        gx = np.floor((x[m][prot] - x.min()) / cell).astype(int)
        gy = np.floor((y[m][prot] - y.min()) / cell).astype(int)
        nx, ny = gx.max() + 3, gy.max() + 3
        occ = np.zeros((nx, ny), bool)
        occ[gx + 1, gy + 1] = True
        occ = ndi.binary_dilation(occ, iterations=1)
        lab, n = ndi.label(occ)
        pl = lab[gx + 1, gy + 1]
        for c in range(1, n + 1):
            sel = np.nonzero(m[prot] * 0 + (pl == c))[0]
            if len(sel) < min_pts:
                continue
            idx = m[prot][sel]
            # neighbour whose Gaussian explains the points?
            best_j, best_err = None, 1e9
            for j, g in fits.items():
                if j == i:
                    continue
                pj = predict(g, x[idx], y[idx])
                err = float(np.mean(np.abs(h[idx] - pj)))
                if err < best_err:
                    best_j, best_err = j, err
            if best_j is not None and best_err <= tol:
                ids[idx] = best_j
                log.append(dict(kind="to_neighbour", seg=i, to=best_j, n=int(len(idx))))
                continue
            kx = idx[np.argmax(h[idx])]
            ok = True
            if support is not None:
                ok = bool(support(x[kx], y[kx]))
            if ok and allow_new:
                ids[idx] = nxt
                story[idx] = 1
                log.append(dict(kind="new_tree", seg=i, new=nxt, n=int(len(idx))))
                nxt += 1
    return ids, story, log
