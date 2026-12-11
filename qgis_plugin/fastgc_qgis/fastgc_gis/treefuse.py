"""Crest + void fusion: trees as a Gaussian and its anti-Gaussian.

Stage A  waveform crests of the canopy points (the first stage).
Stage B  ground-level returns give the void depth map (the anti-Gaussian) and its peaks.
Stage C  every crest top is carried along its pulse ray to the ground (its own shadow) and paired with a void peak.
Stage D  a void with no crest of its own, far enough from the host crown's own void and separated from it by a saddle,
         is a tree fused into the host crest: the host's points are split between the two voids.
         Two crests that share one void are one tree when the lower top lies inside the higher crown's Gaussian.
Stage E  morphology test: protruding sides of a tree are returned to the neighbour whose Gaussian explains them.
Without scan geometry the rays are taken as vertical (the shadow offset then shows up as a larger match tolerance).
Numpy and scipy only."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import treewave, treevoid, treemorph


def _project(x, y, h, geom):
    if geom and geom.get("zg") is not None:
        return treevoid.ray_ground_slope(x, y, h, geom["lines_x"], geom["altitude"], geom["zg"])
    if geom:
        return treevoid.ray_ground(x, y, h, geom["lines_x"], geom["altitude"])
    return x, y


def segment_fused(x, y, h, geom=None, ground_cut=0.4, vmin=0.5, min_height=1.0, min_new_pts=25, min_void_sep=2.0,
                  saddle=0.85, merge_tol=1.2, morph=True, axis_gate=None, min_axis_pts=40, void_method="density"):
    """Returns ids (0 = none), a list of tree dicts and a log. geom = dict(lines_x=[...], altitude=...) or None."""
    n = len(x)
    ids, _story = treewave.segment(x, y, h, min_height=min_height, cell=0.5, min_sep=1.5, min_prominence=1.0, understory=False)
    log = []
    g = h < ground_cut
    if g.sum() < 50 or (ids > 0).sum() < 20:
        return ids, [], log
    bbox = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    if void_method == "bumps":
        # optical-depth bumps: one fitted Gaussian per tree; two bumps are two trees by construction (no saddle test)
        bumps, _D = treevoid.bump_peaks(x[g], y[g], bbox)
        vp = [(b["x"], b["y"], b["A"]) for b in bumps]
        Vs, grid = np.zeros((1, 1)), (bbox[0], bbox[1], 1.0)
    else:
        vp, Vs, grid, rho0 = treevoid.density_void_peaks(x[g], y[g], bbox, vmin=vmin)
    gx0, gy0, gc = grid

    def vdepth(px, py):
        i = int(np.clip((px - gx0) / gc, 0, Vs.shape[0] - 1))
        j = int(np.clip((py - gy0) / gc, 0, Vs.shape[1] - 1))
        return float(Vs[i, j])

    def saddle_ok(a, b, da, db):
        t = np.linspace(0, 1, 25)
        v = [vdepth(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u) for u in t]
        return min(v) < saddle * min(da, db)

    can = ids > 0
    px, py = _project(x[can], y[can], h[can], geom)
    PX = np.zeros(n); PY = np.zeros(n)
    PX[can], PY[can] = px, py
    # --- crest tops, projected --------------------------------------------------------------------------------
    def crest_info():
        out = {}
        for i in np.unique(ids[ids > 0]):
            m = np.nonzero(ids == i)[0]
            k = m[np.argmax(h[m])]
            rad = 0.25 * ((x[m].max() - x[m].min()) + (y[m].max() - y[m].min()))
            out[int(i)] = dict(top=(float(x[k]), float(y[k]), float(h[k])), proj=(float(PX[k]), float(PY[k])), r=float(rad), n=len(m))
        return out

    ci = crest_info()
    cid = list(ci)
    V = [(p[0], p[1], p[2]) for p in vp]
    # --- pairing ----------------------------------------------------------------------------------------------
    pair = {}
    if cid and V:
        C = np.full((len(cid), len(V)), 1e6)
        for a, i in enumerate(cid):
            for b, v in enumerate(V):
                d = np.hypot(ci[i]["proj"][0] - v[0], ci[i]["proj"][1] - v[1])
                if d <= 0.7 * ci[i]["r"] + 1.2:
                    C[a, b] = d
        r_, c_ = linear_sum_assignment(C)
        for a, b in zip(r_, c_):
            if C[a, b] < 1e5:
                pair[cid[a]] = b
    used = set(pair.values())
    # --- stage D1: voids without a crest -> fused trees, split the host --------------------------------------
    nxt = int(ids.max()) + 1
    for b, v in enumerate(V):
        if b in used:
            continue
        ci = crest_info()                                   # ids change when a segment is split
        # host: crest whose points project closest to this void peak
        near = can & (np.hypot(PX - v[0], PY - v[1]) < 2.5)
        if near.sum() < min_new_pts:
            continue
        u, cnt = np.unique(ids[near], return_counts=True)
        host = int(u[np.argmax(cnt)])
        hv = V[pair[host]] if host in pair else None
        hp = (hv[0], hv[1]) if hv else ci[host]["proj"]
        hd = hv[2] if hv else vdepth(*hp)
        if np.hypot(hp[0] - v[0], hp[1] - v[1]) < min_void_sep:
            continue
        if void_method != "bumps" and not saddle_ok((v[0], v[1]), hp, v[2], max(hd, 0.05)):
            log.append(dict(kind="void_no_saddle", host=host, at=(v[0], v[1])))
            continue
        m = np.nonzero(ids == host)[0]
        d_new = np.hypot(PX[m] - v[0], PY[m] - v[1])
        d_old = np.hypot(PX[m] - hp[0], PY[m] - hp[1])
        sel = m[d_new < d_old]
        if len(sel) < min_new_pts or len(sel) > 0.7 * len(m) or h[sel].max() < 2.0:
            log.append(dict(kind="void_split_rejected", host=host, n=int(len(sel)), of=int(len(m))))
            continue
        ids[sel] = nxt
        log.append(dict(kind="void_split", host=host, new=nxt, n=int(len(sel)), at=(v[0], v[1])))
        nxt += 1
    # --- stage D2: two crests, one void: merge the lower into the higher when inside its Gaussian ------------
    ci = crest_info()
    fits = {}
    for i in ci:
        m = ids == i
        f = treemorph.fit_tree(x[m], y[m], h[m])
        if f:
            fits[i] = f
    # nearest void of every crest
    near_void = {}
    for i in ci:
        if not V:
            break
        d = [np.hypot(ci[i]["proj"][0] - v[0], ci[i]["proj"][1] - v[1]) for v in V]
        j = int(np.argmin(d))
        if d[j] <= 0.7 * ci[i]["r"] + 1.2:
            near_void[i] = j
    by_void = {}
    for i, j in near_void.items():
        by_void.setdefault(j, []).append(i)
    for j, members in by_void.items():
        if len(members) < 2:
            continue
        members.sort(key=lambda i: -ci[i]["top"][2])
        host = members[0]
        for lo in members[1:]:
            if host in fits and lo in ci:
                px_, py_, ph_ = ci[lo]["top"]
                pred = float(treemorph.predict(fits[host], np.array([px_]), np.array([py_]))[0])
                if pred >= ph_ - merge_tol:
                    ids[ids == lo] = host
                    log.append(dict(kind="merge_shared_void", into=host, seg=lo))
    # --- stage E: morphology ---------------------------------------------------------------------------------
    if morph:
        sto = np.where(ids > 0, 1, 0).astype(np.int8)
        k = ids > 0
        i2, _s2, lg = treemorph.refine(x[k], y[k], h[k], ids[k], sto[k], give_back=False, allow_new=False)
        ids[k] = i2
        log.extend(lg)
        if axis_gate is not None:
            # fourth pillar: top, centre of gravity and base lie on one axis. A segment whose centre of gravity sits
            # far from its top (relative to its crown radius) holds mass of another tree: only these hosts may give
            # up a protrusion as a new, smaller tree.
            bad = set()
            for i in np.unique(ids[ids > 0]):
                m = np.nonzero(ids == i)[0]
                kt = m[np.argmax(h[m])]
                rad = 0.25 * ((x[m].max() - x[m].min()) + (y[m].max() - y[m].min()))
                off = np.hypot(x[m].mean() - x[kt], y[m].mean() - y[kt])
                if rad > 0 and off > axis_gate * rad:
                    bad.add(int(i))
            if bad:
                k = ids > 0
                sto = np.ones(k.sum(), np.int8)
                i3, _s3, lg3 = treemorph.refine(x[k], y[k], h[k], ids[k], sto, give_back=False, allow_new=True,
                                                min_pts=min_axis_pts, hosts=bad)
                ids[k] = i3
                log.extend([dict(ev, gated=True) for ev in lg3 if ev["kind"] == "new_tree"])
    # compact ids and build the table: crest top, centre of gravity, ground base from the void, axis slope
    out = np.zeros(n, np.int32)
    trees = []
    ci = crest_info()
    old_ids = np.unique(ids[ids > 0])
    # void paired to each tree: nearest void peak to the projected top within the match tolerance
    for new, old in enumerate(old_ids, 1):
        m = np.nonzero(ids == old)[0]
        out[m] = new
        kt = m[np.argmax(h[m])]
        cog = (float(x[m].mean()), float(y[m].mean()), float(h[m].mean()))
        tp = (float(PX[kt]), float(PY[kt]))
        rad = 0.25 * ((x[m].max() - x[m].min()) + (y[m].max() - y[m].min()))
        vbest, dbest = None, 1e9
        for v in V:
            d = np.hypot(tp[0] - v[0], tp[1] - v[1])
            if d < dbest:
                vbest, dbest = v, d
        t = dict(id=new, x=float(x[kt]), y=float(y[kt]), height=float(h[kt]), n=int(len(m)), cog_x=cog[0], cog_y=cog[1], cog_z=cog[2],
                 void_confirmed=bool(vbest is not None and dbest <= 0.7 * rad + 1.2))
        if t["void_confirmed"]:
            # the void is the shadow of the crown mass: lift it along the pulse ray to the height of the centre of
            # gravity to get where that mass stands over the ground, then the axis runs from there to the crest top
            bx, by = vbest[0], vbest[1]
            if geom:
                lx = np.asarray(geom["lines_x"], float)
                s_ = lx[np.argmin(np.abs(bx - lx))]
                zgg = float(geom["zg"](bx, by)) if geom.get("zg") is not None else 0.0
                bx = bx + (s_ - bx) * cog[2] / (geom["altitude"] - zgg)
            t.update(base_x=float(bx), base_y=float(by), void_depth=float(vbest[2]))
            dx, dy = t["x"] - bx, t["y"] - by
            t["lean_m"] = float(np.hypot(dx, dy))
            t["slope_deg"] = float(np.degrees(np.arctan2(np.hypot(dx, dy), max(t["height"], 1e-6))))
            t["lean_azimuth_deg"] = float((np.degrees(np.arctan2(dx, dy)) + 360) % 360)
            if geom and geom.get("zg") is not None:
                # terrain context: trees stand plumb, not perpendicular to the slope, so the lean stays measured
                # from vertical; the terrain slope and the downslope azimuth are given to read it against
                e = 1.0
                gxs = (float(geom["zg"](bx + e, by)) - float(geom["zg"](bx - e, by))) / (2 * e)
                gys = (float(geom["zg"](bx, by + e)) - float(geom["zg"](bx, by - e))) / (2 * e)
                t["terrain_slope_deg"] = float(np.degrees(np.arctan(np.hypot(gxs, gys))))
                t["downslope_azimuth_deg"] = float((np.degrees(np.arctan2(-gxs, -gys)) + 360) % 360)
        trees.append(t)
    return out, trees, log
