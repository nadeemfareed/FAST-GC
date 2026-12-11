"""Joint Gaussian fit: pooled crest and void seeds explain the canopy points together.

All canopy points are carried along their pulse to the ground (the frame the voids live in). Every seed (crest top or
ground void) is one Gaussian tree, fitted by EM with a flat background; trees whose Gaussian is not worth its three
parameters (BIC) are merged into a neighbour or dropped. Points go to the tree with the highest responsibility."""
import numpy as np
from . import treecount, treevoid


def _ll(P, mu, s):
    d2 = ((P - mu) ** 2).sum(1)
    return -np.log(2 * np.pi * s * s) - d2 / (2 * s * s)


def _kind(m, seeds, kinds):
    d = [np.hypot(*(m - q)) for q in seeds]
    j = int(np.argmin(d))
    return kinds[j] if d[j] < 2.5 else 'moved'


def em(P, mu, s0=1.6, iters=25, smin=0.8, smax=4.0, bg=1e-4):
    K = len(mu)
    mu = mu.copy().astype(float)
    s = np.full(K, s0)
    w = np.full(K, 1.0 / K)
    for _ in range(iters):
        L = np.stack([np.log(w[k] + 1e-12) + _ll(P, mu[k], s[k]) for k in range(K)], 1)
        L = np.c_[L, np.full(len(P), np.log(bg))]
        L -= L.max(1, keepdims=True)
        R = np.exp(L)
        R /= R.sum(1, keepdims=True)
        for k in range(K):
            r = R[:, k]
            n = r.sum()
            if n < 5:
                continue
            mu[k] = (r[:, None] * P).sum(0) / n
            s[k] = np.clip(np.sqrt((r * ((P - mu[k]) ** 2).sum(1)).sum() / (2 * n)), smin, smax)
        w = R[:, :K].sum(0) / len(P)
    return mu, s, w, R


def fit(x, y, h, geom, psid=None, min_pts=40, merge_dist=3.5, hmin=1.0, bic=True, rn=None, fill=False, extra=None, dedup=1.8):
    cs, ids = treecount.centres(x, y, h, geom=geom, psid=psid, require_two_lines=False, rn=rn, fill=fill)
    m = h >= hmin
    P = np.c_[treevoid.ray_ground(x[m], y[m], h[m], geom["lines_x"], geom["altitude"])]
    seeds = []
    for c in cs:
        if c["seg"]:
            k = np.nonzero(ids == c["seg"])[0]
            j = k[np.argmax(h[k])]
            seeds.append(treevoid.ray_ground(x[j:j+1], y[j:j+1], h[j:j+1], geom["lines_x"], geom["altitude"]))
            seeds[-1] = np.array([seeds[-1][0][0], seeds[-1][1][0]])
        else:
            seeds.append(np.array([c["x"], c["y"]]))
    if not seeds:
        return np.zeros(len(x), int), []
    kinds = [c['kind'] for c in cs]
    if extra is not None and len(extra):                     # void-first proposals: added where no seed is already near
        for q in np.asarray(extra, float):
            if not seeds or min(np.hypot(*(np.asarray(t) - q)) for t in seeds) > dedup:
                cs.append(dict(x=float(q[0]), y=float(q[1]), kind='voidfirst', seg=0))
                seeds.append(q.copy())
                kinds.append('voidfirst')
    # a void bump inside the reach of a crest that already owns a void is the same crown's shadow (centre of gravity
    # offset, wide flat crown), not a second tree: it never becomes its own component
    reach = {}
    for c, q in zip(cs, seeds):
        if c["seg"]:
            k = np.nonzero(ids == c["seg"])[0]
            pk = np.c_[treevoid.ray_ground(x[k], y[k], h[k], geom["lines_x"], geom["altitude"])]
            reach[c["seg"]] = (q, float(np.percentile(np.hypot(*(pk - q).T), 90)))
    drop = []
    for i, c in enumerate(cs):
        if c["seg"] == 0:
            for q, r in reach.values():
                if np.hypot(*(seeds[i] - q)) <= 0.8 * r:
                    drop.append(i)
                    break
    keep_i = [i for i in range(len(cs)) if i not in drop]
    seeds = [seeds[i] for i in keep_i]
    kinds = [kinds[i] for i in keep_i]
    mu = np.array(seeds)
    mu, s, w, R = em(P, mu)
    alive = np.ones(len(mu), bool)
    for _ in range(40):
        hard = R[:, :len(mu)].argmax(1)
        n = np.bincount(hard, minlength=len(mu))
        bad = alive & (n < min_pts)
        if not bad.any():
            # BIC merge test on the closest pair
            best = None
            idx = np.nonzero(alive)[0]
            if bic and len(idx) > 1:
                for a in idx:
                    for b in idx:
                        if a < b and np.hypot(*(mu[a] - mu[b])) <= merge_dist:
                            sel = (hard == a) | (hard == b)
                            Q = P[sel]
                            if len(Q) < 20:
                                continue
                            two = np.logaddexp(np.log(.5) + _ll(Q, mu[a], s[a]), np.log(.5) + _ll(Q, mu[b], s[b])).sum()
                            m1 = Q.mean(0)
                            s1 = np.clip(np.sqrt(((Q - m1) ** 2).sum() / (2 * len(Q))), .8, 6)
                            one = _ll(Q, m1, s1).sum()
                            gain = one - (two - 0.5 * 3 * np.log(len(Q)))      # 1 comp vs 2 comps (3 extra parameters)
                            if best is None or gain > best[0]:
                                best = (gain, a, b, m1)
                if best and best[0] > 0:
                    _, a, b, m1 = best
                    mu[a] = m1
                    alive[b] = False
                else:
                    break
            else:
                break
        else:
            alive[np.argmin(np.where(bad, n, 1 << 30))] = False
        keep = np.nonzero(alive)[0]
        mu2, s2, w2, R2 = em(P, mu[keep], iters=8)
        mu, s, w, R = mu2, s2, w2, R2
        alive = np.ones(len(mu), bool)
    hard = R[:, :len(mu)].argmax(1) + 1
    conf = R[np.arange(len(P)), hard - 1]
    lab = np.zeros(len(x), int)
    idm = np.nonzero(m)[0]
    lab[idm] = np.where(conf > 0.35, hard, 0)
    ground_in = (h < hmin) & (h >= 0)
    trees = [dict(id=i + 1, x=float(mu[i][0]), y=float(mu[i][1]), sigma=float(s[i]), kind=_kind(mu[i], seeds, kinds)) for i in range(len(mu))]
    return lab, trees


def assess(x, y, h, lab, geom, trees, ground_xy, area_open_density=None, ground_r=1.5):
    """Per tree: centre of gravity (plumb, in the normalised cloud), its shadow on the ground along the pulse direction,
    the fitted ground-void centre, the offset between the two, and the optical depth read from ground returns
    inside the shadow (Beer-Lambert: tau = exp(-D); D = -ln(density / open density))."""
    from scipy.spatial import cKDTree
    gt = cKDTree(ground_xy)
    rho0 = area_open_density or (len(ground_xy) / ((np.ptp(ground_xy[:, 0]) + 1e-9) * (np.ptp(ground_xy[:, 1]) + 1e-9)))
    rows = []
    for t in trees:
        m = lab == t["id"]
        if m.sum() < 30:
            continue
        cx, cy, cz = x[m].mean(), y[m].mean(), h[m].mean()
        sx, sy = treevoid.ray_ground(np.array([cx]), np.array([cy]), np.array([cz]), geom["lines_x"], geom["altitude"])
        shadow = np.array([sx[0], sy[0]])
        off = float(np.hypot(*(shadow - np.array([t["x"], t["y"]]))))
        n = len(gt.query_ball_point(shadow, ground_r))
        D = float(-np.log(max(n / (np.pi * ground_r ** 2 * rho0), 1e-3)))
        rows.append(dict(id=t["id"], cog_x=float(cx), cog_y=float(cy), cog_h=float(cz), top_h=float(h[m].max()),
                         shadow_x=float(shadow[0]), shadow_y=float(shadow[1]), align_m=off,
                         optical_depth=D, aligned=bool(off <= 0.8 * t["sigma"] + 0.5), n_pts=int(m.sum())))
    return rows


def refine3d(x, y, h, lab, geom, kz=0.35, iters=20, smin=0.8, smax=4.0, hmin=1.0):
    """Direct decomposition of the canopy points in 3D. Each tree of `lab` is a Gaussian in (shadow x, shadow y, height);
    the points are carried along their pulse to the ground frame first, height is scaled by kz so a crown is roughly round.
    Number of trees is kept; points move to the tree that explains them best, with a flat background."""
    m = h >= hmin
    g = treevoid.ray_ground(x[m], y[m], h[m], geom["lines_x"], geom["altitude"])
    P = np.c_[g[0], g[1], h[m] * kz]
    L = lab[m].copy()
    ids = [i for i in np.unique(L) if i > 0]
    if len(ids) < 2:
        return lab
    mu = np.array([P[L == i].mean(0) for i in ids])
    s = np.array([max(np.sqrt(((P[L == i] - mu[k]) ** 2).sum() / (3 * max((L == i).sum(), 1))), smin) for k, i in enumerate(ids)])
    w = np.array([(L == i).mean() for i in ids]) + 1e-6
    for _ in range(iters):
        ll = np.stack([np.log(w[k]) - 3 * np.log(s[k]) - ((P - mu[k]) ** 2).sum(1) / (2 * s[k] ** 2) for k in range(len(ids))], 1)
        bg = np.full(len(P), np.log(1e-5))
        A = np.c_[ll, bg]
        A -= A.max(1, keepdims=True)
        R = np.exp(A)
        R /= R.sum(1, keepdims=True)
        for k in range(len(ids)):
            r = R[:, k]
            n = r.sum()
            if n < 5:
                continue
            mu[k] = (r[:, None] * P).sum(0) / n
            s[k] = np.clip(np.sqrt((r * ((P - mu[k]) ** 2).sum(1)).sum() / (3 * n)), smin, smax)
        w = R[:, :len(ids)].sum(0) / len(P) + 1e-6
    hard = R[:, :len(ids)].argmax(1)
    conf = R[np.arange(len(P)), hard]
    out = np.zeros_like(lab)
    idx = np.nonzero(m)[0]
    out[idx] = np.where(conf > 0.35, np.array(ids)[hard], 0)
    return out


def merge_nested(x, y, h, lab, rad=0.8, over=0.7, base_pct=15, min_pts=1):
    """A tree cannot sit inside a tree. Segment B is nested in segment A when most of B's points have A's points directly
    above them (within `rad` horizontally) and B's top lies above A's crown base, i.e. B is inside A's live crown and not
    beneath it. Nested segments are merged into their host. A segment beneath the host's crown base stays: that can be a
    real understory tree. Returns new labels and the list of (nested, host) merges."""
    from scipy.spatial import cKDTree
    lab = lab.copy()
    merges = []
    ids = [i for i in np.unique(lab) if i > 0]
    if len(ids) < 2:
        return lab, merges
    info = {}
    for i in ids:
        m = lab == i
        info[i] = (np.c_[x[m], y[m]], h[m])
    for _ in range(len(ids)):
        changed = False
        ids = [i for i in np.unique(lab) if i > 0]
        info = {i: (np.c_[x[lab == i], y[lab == i]], h[lab == i]) for i in ids}
        trees = {i: cKDTree(info[i][0]) for i in ids}
        best = None
        for b in ids:
            Pb, hb = info[b]
            for a in ids:
                if a == b:
                    continue
                Pa, ha = info[a]
                if np.percentile(ha, 95) <= np.percentile(hb, 95):
                    continue                                          # host must be the taller one
                base = np.percentile(ha, base_pct)
                if hb.max() <= base:
                    continue                                          # B is beneath A's crown
                cnt = 0
                for q, z in zip(Pb, hb):
                    idx = trees[a].query_ball_point(q, rad)
                    if idx and (ha[idx] > z).any():
                        cnt += 1
                f = cnt / len(hb)
                if f >= over and (best is None or f > best[0]):
                    best = (f, b, a)
        if best:
            _, b, a = best
            lab[lab == b] = a
            merges.append((int(b), int(a)))
            changed = True
        if not changed:
            break
    return lab, merges


def residual_seeds(x, y, h, lab, geom, rn, dthr=1.2, eps=1.3, min_pts=25, near=2.5, away=2.2, need="both"):
    """Seeds from what the first fit left unexplained. Two independent cues, both in the ground frame:
    canopy residual  - canopy points no tree took (label 0), clustered;
    void residual    - void cells (geometry-aware D >= dthr) farther than `away` from every fitted tree's shadow.
    need='both' keeps a candidate only where the cues agree within `near`; 'either' keeps any. Returns an (n, 2) array."""
    from sklearn.cluster import DBSCAN
    from scipy import ndimage as ndi
    from . import treevoidseg
    ids = [i for i in np.unique(lab) if i > 0]
    cen = []
    for i in ids:
        m = lab == i
        g = treevoid.ray_ground(np.array([x[m].mean()]), np.array([y[m].mean()]), np.array([h[m].mean()]), geom["lines_x"], geom["altitude"])
        cen.append((g[0][0], g[1][0]))
    cen = np.array(cen) if cen else np.zeros((0, 2))
    free = (lab == 0) & (h >= 2.0)
    can = np.zeros((0, 2))
    if free.sum() >= min_pts:
        g = treevoid.ray_ground(x[free], y[free], h[free], geom["lines_x"], geom["altitude"])
        P = np.c_[g[0], g[1]]
        L = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(P)
        can = np.array([P[L == k].mean(0) for k in set(L) if k >= 0]) if (L >= 0).any() else can
    vl, D, (x0, y0, c) = treevoidseg.voids(x, y, h, rn, geom, dthr=dthr, buffer_m=0.0)
    vo = []
    for v in range(1, vl.max() + 1):
        a, b = np.nonzero(vl == v)
        if not len(a):
            continue
        p = np.array([x0 + (a.mean() + .5) * c, y0 + (b.mean() + .5) * c])
        if not len(cen) or np.hypot(*(cen - p).T).min() > away:
            vo.append(p)
    vo = np.array(vo) if vo else np.zeros((0, 2))
    def away_c(q): return (not len(cen)) or np.hypot(*(cen - q).T).min() > away
    can = np.array([q for q in can if away_c(q)]) if len(can) else can
    if need == "either":
        out = [*can, *vo]
    elif need == "canopy":
        out = list(can)
    elif need == "void":
        out = list(vo)
    else:
        out = [q for q in can if len(vo) and np.hypot(*(vo - q).T).min() <= near]
    return np.array(out) if len(out) else np.zeros((0, 2))


def shoulder_seeds(x, y, h, geom, cell=0.5, sig=(1.2, 1.8, 2.5), hmin=3.0, near=2.0, rthr=0.12):
    """Hidden trees on a flank: blobs of the canopy-height surface (Laplacian of Gaussian) that are not height maxima.
    A tree whose crown has its own peak is a maximum and is left to the other stages. A tree that only bulges out of a
    taller neighbour's slope has a shoulder: the surface is flat or concave-down there but never turns uphill. Returns
    ground-frame seeds (n, 2). On a plot where every crown has a peak nothing is returned."""
    from scipy import ndimage as ndi
    x0, y0 = x.min(), y.min()
    nx, ny = int((x.max() - x0) / cell) + 1, int((y.max() - y0) / cell) + 1
    top = np.zeros((nx, ny))
    m = h >= 1.0
    ii = np.clip(((x[m] - x0) / cell).astype(int), 0, nx - 1)
    jj = np.clip(((y[m] - y0) / cell).astype(int), 0, ny - 1)
    np.maximum.at(top, (ii, jj), h[m])
    top = ndi.grey_closing(top, size=3)                         # fill single-cell pits
    sm = ndi.gaussian_filter(top, 0.8 / cell)
    hmax = (sm == ndi.maximum_filter(sm, size=int(2.0 / cell) | 1)) & (sm >= hmin)
    mi, mj = np.nonzero(hmax)
    best = None
    for s in sig:
        r = -(s ** 2) * ndi.gaussian_laplace(top, s / cell) / cell ** 2          # scale-normalised blob response
        best = r if best is None else np.maximum(best, r)
    blob = (best == ndi.maximum_filter(best, size=int(2.5 / cell) | 1)) & (best >= rthr * best.max()) & (sm >= hmin)
    bi, bj = np.nonzero(blob)
    out = []
    for a, b in zip(bi, bj):
        if len(mi) and np.hypot(mi - a, mj - b).min() * cell <= near:
            continue                                            # a real maximum is already here
        z = sm[a, b]
        g = treevoid.ray_ground(np.array([x0 + (a + .5) * cell]), np.array([y0 + (b + .5) * cell]), np.array([z]), geom["lines_x"], geom["altitude"])
        out.append((g[0][0], g[1][0]))
    return np.array(out) if out else np.zeros((0, 2))
