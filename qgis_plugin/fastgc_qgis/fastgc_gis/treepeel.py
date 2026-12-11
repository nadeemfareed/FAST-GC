"""Peel and repeat: fit the trees that are easy to confirm, take them out, put the ground back under them, and run the same
sequence on what is left, until nothing new is confirmed.

One round = joint fit of crest and void seeds, then trees from unexplained canopy, then flank shoulders. A tree is confirmed
when its points follow a 2D Gaussian well (see gaussian_fit). Confirmed trees leave the cloud; the voids they cast are filled
with pseudo ground returns (at the open-ground density) so they cannot be found again."""
import numpy as np
from . import treejoint, treevoid


def gaussian_fit(x, y, lab, min_pts=60):
    """Per tree: how well do the points follow one 2D Gaussian? Mahalanobis radii of the points are compared with the
    chi-square(2) law, r2 ~ Exp: KS distance between the two (0 = perfect). Returns {id: (ks, n)}."""
    out = {}
    for i in np.unique(lab[lab > 0]):
        m = lab == i
        if m.sum() < min_pts:
            out[int(i)] = (1.0, int(m.sum()))
            continue
        P = np.c_[x[m], y[m]]
        C = np.cov(P.T) + 1e-6 * np.eye(2)
        d = P - P.mean(0)
        r2 = np.einsum("ij,jk,ik->i", d, np.linalg.inv(C), d)
        r2 = np.sort(r2)
        F = 1 - np.exp(-r2 / 2)
        ecdf = (np.arange(len(r2)) + 1) / len(r2)
        out[int(i)] = (float(np.max(np.abs(F - ecdf))), int(m.sum()))
    return out


def one_round(x, y, z, psid, rn, geom):
    j = treejoint.fit(x, y, z, geom, psid, rn=rn)[0]
    ex = treejoint.residual_seeds(x, y, z, j, geom, rn, need="canopy")
    if len(ex):
        j = treejoint.fit(x, y, z, geom, psid, rn=rn, extra=ex)[0]
    ex3 = treejoint.shoulder_seeds(x, y, z, geom, rthr=0.08)
    if len(ex3):
        c = _centres(x, y, z, j, geom)
        ex3 = np.array([q for q in ex3 if not len(c) or np.hypot(*(c - q).T).min() > 2.2])
        ex = np.r_[ex, ex3] if len(ex) and len(ex3) else (ex if len(ex) else ex3)
        if len(ex):
            j = treejoint.fit(x, y, z, geom, psid, rn=rn, extra=ex)[0]
    return j


def _centres(x, y, z, lab, geom):
    c = []
    for i in np.unique(lab[lab > 0]):
        m = lab == i
        g = treevoid.ray_ground(np.array([x[m].mean()]), np.array([y[m].mean()]), np.array([z[m].mean()]), geom["lines_x"], geom["altitude"])
        c.append((g[0][0], g[1][0]))
    return np.array(c) if c else np.zeros((0, 2))


def peel(x, y, z, psid, rn, geom, ks_max=0.18, min_pts=100, rounds=4, rng_seed=0):
    """Returns (labels over the original points, list of per-round dicts)."""
    rng = np.random.default_rng(rng_seed)
    n0 = len(x)
    final = np.zeros(n0, int)
    nxt = 1
    alive = np.ones(n0, bool)
    X, Y, Z, PS, RN = x.copy(), y.copy(), z.copy(), psid.copy(), rn.copy()
    idx = np.arange(n0)
    log = []
    for rd in range(rounds):
        lab = one_round(X, Y, Z, PS, RN, geom)
        fit = gaussian_fit(X, Y, lab)
        conf = [i for i, (ks, n) in fit.items() if ks <= ks_max and n >= min_pts]
        log.append(dict(round=rd + 1, trees=len(fit), confirmed=len(conf)))
        last = rd == rounds - 1 or not conf or len(fit) == len(conf) and rd > 0
        keep_ids = list(fit) if last else conf
        for i in keep_ids:
            m = (lab == i) & (idx < n0)
            final[idx[m]] = nxt
            nxt += 1
        if last:
            break
        # take the confirmed trees out and put the ground back under their shadows
        rem = np.isin(lab, conf)
        gm = Z < 0.4
        gx, gy = X[gm], Y[gm]
        dens = np.percentile(np.histogram2d(gx, gy, bins=[int(np.ptp(gx) / 2) + 1, int(np.ptp(gy) / 2) + 1])[0], 90) / 4.0
        add_x, add_y = [], []
        for i in conf:
            m = lab == i
            g = treevoid.ray_ground(np.array([X[m].mean()]), np.array([Y[m].mean()]), np.array([Z[m].mean()]), geom["lines_x"], geom["altitude"])
            sx = float(np.sqrt(np.cov(np.c_[X[m], Y[m]].T).trace() / 2))
            r = max(2.2 * sx, 1.5)
            k = rng.poisson(dens * np.pi * r * r * 0.9)
            ang = rng.uniform(0, 2 * np.pi, k)
            rad = r * np.sqrt(rng.uniform(0, 1, k))
            add_x.append(g[0][0] + rad * np.cos(ang))
            add_y.append(g[1][0] + rad * np.sin(ang))
        keep = ~rem
        ax = np.concatenate(add_x) if add_x else np.zeros(0)
        ay = np.concatenate(add_y) if add_y else np.zeros(0)
        X = np.r_[X[keep], ax]
        Y = np.r_[Y[keep], ay]
        Z = np.r_[Z[keep], np.full(len(ax), 0.1)]
        PS = np.r_[PS[keep], np.full(len(ax), PS[0])]
        RN = np.r_[RN[keep], np.zeros(len(ax), RN.dtype)]
        idx = np.r_[idx[keep], np.full(len(ax), n0 + 1)]
    return final, log
