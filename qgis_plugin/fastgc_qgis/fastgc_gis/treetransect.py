"""Transect waveform: a strip through the forest read as one waveform, decomposed into a variable number of Gaussians.

For a strip of width `w` the canopy points are binned along the strip into a 1D profile (the transect "waveform"; each
crown is an echo). Components are added one at a time at the largest residual peak and kept only while BIC improves, so
the number of trees is not set in advance. Peaks of neighbouring strips that line up across the strip direction are one
tree; both strip directions are pooled."""
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def _model(p, t):
    out = np.zeros_like(t)
    for a, m, s in p.reshape(-1, 3):
        out += a * np.exp(-0.5 * ((t - m) / s) ** 2)
    return out


def decompose(t, y, smin=0.7, smax=3.5, kmax=12):
    """Greedy variable-component Gaussian decomposition with BIC stopping. Returns list of (amp, centre, sigma)."""
    n = len(t)
    sd = max(y.std(), 1e-6)
    p = np.zeros(0)
    best = n * np.log(max((y ** 2).mean(), 1e-9)) 
    for _ in range(kmax):
        res = y - (_model(p, t) if len(p) else 0)
        pk, _ = find_peaks(gaussian_filter1d(res, 1.0), height=0.25 * y.max() if y.max() > 0 else 1)
        if not len(pk):
            break
        k = pk[np.argmax(res[pk])]
        q = np.r_[p, res[k], t[k], 1.5]
        lo = np.tile([0, t[0], smin], len(q) // 3)
        hi = np.tile([y.max() * 1.5, t[-1], smax], len(q) // 3)
        q = np.clip(q, lo + 1e-6, hi - 1e-6)
        f = least_squares(lambda z: _model(z, t) - y, q, bounds=(lo, hi))
        rss = (f.fun ** 2).sum()
        bic = n * np.log(max(rss / n, 1e-9)) + 3 * (len(q) // 3) * np.log(n)
        if bic < best - 2:
            best, p = bic, f.x
        else:
            break
    return [tuple(r) for r in p.reshape(-1, 3)]


def candidates(x, y, h, hmin=1.0, w=2.0, step=1.0, bin_=0.25, axis=0, mode='height'):
    m = h >= hmin
    u, v = (x[m], y[m]) if axis == 0 else (y[m], x[m])
    hh = h[m]
    lo, hi = u.min(), u.max()
    edges = np.arange(lo, hi + bin_, bin_)
    t = 0.5 * (edges[1:] + edges[:-1])
    out = []
    for c in np.arange(v.min() + w / 2, v.max() - w / 2 + 1e-9, step):
        s = np.abs(v - c) <= w / 2
        if s.sum() < 80:
            continue
        if mode == 'count':
            prof, _ = np.histogram(u[s], edges)
        else:                                   # canopy-top profile along the strip: highest return per bin
            prof = np.zeros(len(t))
            b = np.clip(((u[s] - lo) / bin_).astype(int), 0, len(t) - 1)
            np.maximum.at(prof, b, hh[s])
        prof = gaussian_filter1d(prof.astype(float), 1.0)
        for a, mu, sg in decompose(t, prof):
            out.append((mu, c, a, sg) if axis == 0 else (c, mu, a, sg))
    return np.array(out)


def trees(x, y, h, eps=1.6, min_strips=2, **kw):
    """Pool both strip directions; a tree is a cluster of components seen in at least `min_strips` strips."""
    from sklearn.cluster import DBSCAN
    C = [candidates(x, y, h, axis=a, **kw) for a in (0, 1)]
    C = [c for c in C if len(c)]
    if not C:
        return []
    out = []
    # a tree must be seen in both directions: cluster each direction, then pair the cluster centres
    cl = []
    for c in C:
        lab = DBSCAN(eps=eps, min_samples=min_strips).fit_predict(c[:, :2], sample_weight=None)
        cl.append(np.array([c[lab == k, :2].mean(0) for k in set(lab) if k >= 0]))
    A, B = cl[0], cl[1] if len(cl) > 1 else cl[0]
    from scipy.optimize import linear_sum_assignment
    D = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
    r, c_ = linear_sum_assignment(np.where(D <= 2.5, D, 1e6))
    for i, j in zip(r, c_):
        if D[i, j] <= 2.5:
            out.append(tuple(0.5 * (A[i] + B[j])))
    return out


def strip_pairs(x, y, h, geom, hmin=1.0, w=2.0, step=1.0, bin_=0.25, axis=0, match=2.5, hgt_default=15.0):
    """Both waves of the same strips. Canopy wave: highest return per bin. Ground wave: void depth V = 1 - ground
    density / open density (peaks where ground returns are missing). Each void peak is carried back along the pulse to
    the crown height of the crest it pairs with (or a default height) so crests and voids share one frame.
    Returns array rows (x, y, kind) with kind 0 crest+void, 1 crest only, 2 void only."""
    lines = np.asarray(geom["lines_x"], float)
    alt = geom["altitude"]
    can = h >= hmin
    gnd = h < 0.4
    u, v = (x, y) if axis == 0 else (y, x)
    lo, hi = u.min(), u.max()
    edges = np.arange(lo, hi + bin_, bin_)
    t = 0.5 * (edges[1:] + edges[:-1])
    # open-ground density: high percentile of ground counts over all strips
    cnts = []
    cs = np.arange(v.min() + w / 2, v.max() - w / 2 + 1e-9, step)
    for c in cs:
        s = gnd & (np.abs(v - c) <= w / 2)
        cnts.append(np.histogram(u[s], edges)[0])
    rho0 = max(np.percentile(np.concatenate(cnts), 90), 1.0)
    rows = []
    for c, gc in zip(cs, cnts):
        s = can & (np.abs(v - c) <= w / 2)
        if s.sum() < 80:
            continue
        prof = np.zeros(len(t))
        b = np.clip(((u[s] - lo) / bin_).astype(int), 0, len(t) - 1)
        np.maximum.at(prof, b, h[s])
        crest = decompose(t, gaussian_filter1d(prof, 1.0))
        V = gaussian_filter1d(np.clip(1 - gc / rho0, 0, 1), 1.5)
        void = decompose(t, V, smin=0.5) if V.max() > 0.3 else []
        used = set()
        for a, mu, sg in crest:
            best, bj = 1e9, -1
            for j, (va, vm, vs) in enumerate(void):
                if j in used:
                    continue
                if axis == 0:                       # strip along the scan direction: shadow shifts along the strip
                    s_ = lines[np.argmin(np.abs(lines - vm))]
                    d = abs(vm - (mu + (mu - s_) * a / alt))
                else:
                    d = abs(vm - mu)
                if d < best:
                    best, bj = d, j
            if bj >= 0 and best <= match:
                used.add(bj)
                rows.append((mu, c, 0) if axis == 0 else (c, mu, 0))
            else:
                rows.append((mu, c, 1) if axis == 0 else (c, mu, 1))
        for j, (va, vm, vs) in enumerate(void):
            if j in used:
                continue
            if axis == 0:
                s_ = lines[np.argmin(np.abs(lines - vm))]
                xc = (vm + s_ * hgt_default / alt) / (1 + hgt_default / alt)
                rows.append((xc, c, 2))
            else:
                rows.append((c, vm, 2))
    return np.array(rows)


def trees_joint(x, y, h, geom, eps=1.6, min_strips=2, **kw):
    """Pool the paired strip results of both directions; a tree is a cluster seen in >= min_strips strips of each
    direction. Returns (x, y, share of members that were crest+void)."""
    from sklearn.cluster import DBSCAN
    from scipy.optimize import linear_sum_assignment
    cl = []
    for a in (0, 1):
        R = strip_pairs(x, y, h, geom, axis=a, **kw)
        lab = DBSCAN(eps=eps, min_samples=min_strips).fit_predict(R[:, :2])
        cl.append(np.array([np.r_[R[lab == k, :2].mean(0), (R[lab == k, 2] == 0).mean()] for k in set(lab) if k >= 0]))
    A, B = cl
    D = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
    r, c_ = linear_sum_assignment(np.where(D <= 2.5, D, 1e6))
    return [tuple(np.r_[0.5 * (A[i, :2] + B[j, :2]), 0.5 * (A[i, 2] + B[j, 2])]) for i, j in zip(r, c_) if D[i, j] <= 2.5]
