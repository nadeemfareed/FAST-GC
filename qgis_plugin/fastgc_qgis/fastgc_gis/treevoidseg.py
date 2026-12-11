"""Void-first segmentation, in the order: unique voids -> project onto the canopy -> count waveform maxima -> fit one
Gaussian per maximum -> project the fitted trees back to the void.

1. D = -ln(ground returns / pulses) (geometry-aware); every connected area above `dthr` is one unique void, grown by a
   small buffer.
2. Canopy points are carried along their pulse to the ground; those landing in a void belong to that void.
3. Inside one void the canopy-top surface is smoothed and its local maxima counted: a big void with two maxima is two trees.
4. One 3D Gaussian per maximum (EM, number fixed by the count) gives the point labels.
5. Each fitted tree's centre is carried back to the ground; its share of the void is the share of its points."""
import numpy as np
from scipy import ndimage as ndi
from . import treevoid


def voids(x, y, h, rn, geom, cell=0.5, dthr=1.2, buffer_m=0.5, min_cells=12):
    bbox = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    g = h < 0.4
    f = rn == 1
    pg = treevoid.ray_ground(x[f], y[f], h[f], geom["lines_x"], geom["altitude"])
    D, cnt, lam, grid = treevoid.optical_depth(x[g], y[g], bbox, cell, 0.7, pulses=(np.asarray(pg[0]), np.asarray(pg[1])), fill=True)
    mask = D >= dthr
    lab, n = ndi.label(mask)
    keep = np.zeros(n + 1, bool)
    sizes = ndi.sum(mask, lab, range(n + 1))
    keep[1:] = sizes[1:] >= min_cells
    lab = np.where(keep[lab], lab, 0)
    if buffer_m > 0:
        r = max(int(round(buffer_m / cell)), 1)
        d = ndi.grey_dilation(lab, size=2 * r + 1)
        lab = np.where(lab > 0, lab, d)
    return lab, D, grid


def segment(x, y, h, rn, geom, kz=0.35, hmin=1.0, sep=2.0, minfrac=0.35, **kw):
    lab, D, (x0, y0, c) = voids(x, y, h, rn, geom, **kw)
    out = np.zeros(len(x), int)
    m = np.nonzero(h >= hmin)[0]
    g = treevoid.ray_ground(x[m], y[m], h[m], geom["lines_x"], geom["altitude"])
    gi = np.clip(((np.asarray(g[0]) - x0) / c).astype(int), 0, lab.shape[0] - 1)
    gj = np.clip(((np.asarray(g[1]) - y0) / c).astype(int), 0, lab.shape[1] - 1)
    vid = lab[gi, gj]
    nxt = 1
    info = []
    for v in np.unique(vid[vid > 0]):
        sel = m[vid == v]
        if len(sel) < 60:
            continue
        # waveform of the canopy top inside this void, in the canopy frame
        xs, ys, hs = x[sel], y[sel], h[sel]
        cs = 0.5
        bx, by = np.arange(xs.min() - 1, xs.max() + 1 + cs, cs), np.arange(ys.min() - 1, ys.max() + 1 + cs, cs)
        top = np.zeros((len(bx), len(by)))
        ii = np.clip(((xs - bx[0]) / cs).astype(int), 0, len(bx) - 1)
        jj = np.clip(((ys - by[0]) / cs).astype(int), 0, len(by) - 1)
        np.maximum.at(top, (ii, jj), hs)
        sm = ndi.gaussian_filter(top, 1.0 / cs)
        mx = (sm == ndi.maximum_filter(sm, size=max(int(sep / cs), 3))) & (sm >= minfrac * sm.max()) & (sm > 2.0)
        pi, pj = np.nonzero(mx)
        if not len(pi):
            continue
        mu = np.c_[bx[pi] + cs / 2, by[pj] + cs / 2, sm[pi, pj] * kz * 0.6]
        P = np.c_[xs, ys, hs * kz]
        K = len(mu)
        s = np.full(K, 1.6)
        for _ in range(20):
            L = np.stack([-3 * np.log(s[k]) - ((P - mu[k]) ** 2).sum(1) / (2 * s[k] ** 2) for k in range(K)], 1)
            L -= L.max(1, keepdims=True)
            R = np.exp(L)
            R /= R.sum(1, keepdims=True)
            for k in range(K):
                r = R[:, k]
                n = r.sum()
                if n < 5:
                    continue
                mu[k] = (r[:, None] * P).sum(0) / n
                s[k] = np.clip(np.sqrt((r * ((P - mu[k]) ** 2).sum(1)).sum() / (3 * n)), 0.8, 4.0)
        a = R.argmax(1)
        for k in range(K):
            mk = a == k
            if mk.sum() < 25:
                continue
            out[sel[mk]] = nxt
            gx, gy = treevoid.ray_ground(np.array([mu[k][0]]), np.array([mu[k][1]]), np.array([mu[k][2] / kz]), geom["lines_x"], geom["altitude"])
            info.append(dict(id=nxt, void=int(v), n_in_void=K, x=float(mu[k][0]), y=float(mu[k][1]), z=float(mu[k][2] / kz),
                             void_x=float(gx[0]), void_y=float(gy[0]), share=float(mk.mean()), n_pts=int(mk.sum())))
            nxt += 1
    return out, info


def discs(mask, cell=0.5, rmin=0.9, neck=0.8, sep=1.5):
    """Union-of-discs decomposition of a void mask. Disc centres are the maxima of the distance transform (the radius there
    is the disc radius); two discs are one tree when the narrowest point between them (the neck) is nearly as wide as the
    smaller disc. Returns list of (i, j, radius_m) in cell indices."""
    dt = ndi.distance_transform_edt(mask) * cell
    dts = ndi.gaussian_filter(dt, 0.5)
    mx = (dts == ndi.maximum_filter(dts, size=max(int(sep / cell), 3))) & (dts >= rmin)
    ci, cj = np.nonzero(mx)
    cand = sorted(zip(dts[ci, cj], ci, cj), reverse=True)
    out = []
    for r, i, j in cand:
        merged = False
        for k, (a, b, rr) in enumerate(out):
            n = max(int(np.hypot(i - a, j - b)), 2)
            li = np.linspace(a, i, n + 1).round().astype(int)
            lj = np.linspace(b, j, n + 1).round().astype(int)
            if (not (~mask[li, lj]).any()) and dts[li, lj].min() >= neck * min(r, rr):
                merged = True
                break
        if not merged:
            out.append((i, j, float(r)))
    return out
