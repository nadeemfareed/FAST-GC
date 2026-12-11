"""Synthetic forests with a fixed airborne scanner, for testing tree segmentation (numpy/scipy only).

Every tree is a Gaussian crown: the top surface is z(r) = H * exp(-(r/s)^(2p)), the crown is filled with foliage of a
given density between that surface and a base height, and the stem is a thin dense column below the base. Pulses fly
down from two parallel flight lines (each ground location is served by the nearest line, so the tilt of a pulse is
known) and meet the foliage with the Beer-Lambert law: the chance of being intercepted in a step is 1-exp(-k*a*ds).
An intercepted pulse gives a return, and continues with probability `partial` (a partial hit); a pulse that reaches
the ground gives a ground return. So tree crowns throw shadows (voids) on the ground, which is what we want to use.

Returns the points (x, y, hag) and the truth table (tree id, stem x/y, height, crown radius, story).
Three presets share the same scanner: easy, medium, hard."""
import numpy as np
from scipy import ndimage as ndi

SENSOR = dict(altitude=150.0, lines_x=(20.0, 40.0), density=20.0, partial=0.35, ground_hit=0.9, k=0.5)

PRESETS = {
    # n_over trees spaced at least `gap` apart, n_under small trees below the big ones, shrubs 0/1
    "easy":   dict(n_over=26, gap=9.0,  h=(18, 24), rad=(2.6, 3.4), n_under=0,  shrubs=0, a=(1.0, 1.4), p=(1.0, 1.4)),
    "medium": dict(n_over=62, gap=5.2,  h=(12, 26), rad=(2.4, 3.8), n_under=10, shrubs=0, a=(0.8, 1.4), p=(0.8, 1.6)),
    "hard":   dict(n_over=105, gap=3.4, h=(8, 28),  rad=(2.2, 4.2), n_under=34, shrubs=1, a=(0.6, 1.4), p=(0.7, 2.0)),
}


def _poisson_disk(rng, n, size, gap, tries=4000):
    pts = []
    t = 0
    while len(pts) < n and t < tries * n:
        t += 1
        c = rng.uniform(0, size, 2)
        if all((c[0] - q[0]) ** 2 + (c[1] - q[1]) ** 2 >= gap * gap for q in pts):
            pts.append(c)
    return np.array(pts)


LAST_TERRAIN = None


def make_forest(level="medium", size=60.0, seed=1, res=0.25, sensor=None, terrain=None, asym=0.0, extra_trees=None):
    cfg = dict(SENSOR)
    cfg.update(sensor or {})
    P = PRESETS[level]
    global LAST_TERRAIN
    if terrain:
        sl, az = np.tan(np.radians(terrain[0])), np.radians(terrain[1])

        def zg(X, Y): return sl * ((X - size / 2) * np.cos(az) + (Y - size / 2) * np.sin(az))
    else:
        def zg(X, Y): return np.zeros_like(np.asarray(X, float))
    LAST_TERRAIN = zg
    rng = np.random.default_rng(seed)
    pos = _poisson_disk(rng, P["n_over"], size, P["gap"])
    trees = []
    for xy in pos:
        trees.append(dict(x=xy[0], y=xy[1], H=rng.uniform(*P["h"]), R=rng.uniform(*P["rad"]), a=rng.uniform(*P["a"]),
                          p=rng.uniform(*P["p"]), story=1))
    # understory trees stand between/below the big ones: any spot at least 1.8 m from an overstory stem
    n_u = 0
    t = 0
    while n_u < P["n_under"] and t < 5000:
        t += 1
        c = rng.uniform(0, size, 2)
        d = np.hypot(pos[:, 0] - c[0], pos[:, 1] - c[1])
        if d.min() < 1.8:
            continue
        # must be (partly) under a bigger crown, or at least not hugging a trunk
        trees.append(dict(x=c[0], y=c[1], H=rng.uniform(3.5, 7.5), R=rng.uniform(1.1, 1.8), a=rng.uniform(0.9, 1.5),
                          p=1.0, story=2))
        n_u += 1
    # caller-supplied trees (e.g. a non-Poisson-disk layout: two real stems placed deliberately close enough that
    # their rendered crowns overlap into one shared blob, or a shape this preset doesn't generate on its own, such
    # as a long bare stem under a shallow top via zb_frac below). Rendered through the exact same physical pulse
    # pipeline as every other tree here -- nothing about how a point lands is special-cased for these, so a
    # resulting point cloud is exactly as hard to read as a real one of that shape would be, not an easier stand-in.
    for et in (extra_trees or []):
        trees.append(dict(et))
    # foliage density on a voxel grid
    nx = int(size / res)
    nz = int(34.0 / res)
    A = np.zeros((nx, nx, nz), np.float32)
    gx = (np.arange(nx) + 0.5) * res
    zz = (np.arange(nz) + 0.5) * res
    for i, tr in enumerate(trees):
        H, R, p = tr["H"], tr["R"], tr["p"]
        # zb_frac lets a caller-supplied tree (see extra_trees above) move where the crown starts -- e.g. a
        # conifer whose canopy only begins well up a long bare stem -- without changing the default fraction any
        # ordinary preset tree still uses when the key is absent.
        base_frac = tr.get("zb_frac", 0.35 if tr["story"] == 1 else 0.45)
        zb = max(base_frac * H, 1.2) if tr["story"] == 1 else base_frac * H
        # crown radius R is where the top surface drops to the base; s from that
        s = R / (np.log(H / zb) ** (1.0 / (2 * p)))
        tr["s"], tr["zb"] = s, zb
        lo = max(int((tr["x"] - R - 1) / res), 0), min(int((tr["x"] + R + 1) / res) + 1, nx)
        lo2 = max(int((tr["y"] - R - 1) / res), 0), min(int((tr["y"] + R + 1) / res) + 1, nx)
        X, Y = np.meshgrid(gx[lo[0]:lo[1]], gx[lo2[0]:lo2[1]], indexing="ij")
        r = np.hypot(X - tr["x"], Y - tr["y"])
        top = H * np.exp(-(r / s) ** (2 * p))
        if asym > 0:
            ang = tr.setdefault("ang", rng.uniform(0, 2 * np.pi))
            off = asym * R * 0.9
            ox, oy = off * np.cos(ang), off * np.sin(ang)
            r1 = np.hypot(X - tr["x"] - ox, Y - tr["y"] - oy)
            r2 = np.hypot(X - tr["x"] + 1.2 * ox, Y - tr["y"] + 1.2 * oy)
            top = np.maximum(H * np.exp(-(r1 / s) ** (2 * p)), 0.72 * H * np.exp(-(r2 / s) ** (2 * p)))
            tr["top_dx"], tr["top_dy"] = ox, oy
        inside = (zz[None, None, :] >= zb) & (zz[None, None, :] <= top[:, :, None])
        sub = A[lo[0]:lo[1], lo2[0]:lo2[1], :]
        sub[...] = np.maximum(sub, (tr["a"] * inside).astype(np.float32))
        msk = (tr["a"] * inside)
        tot = msk.sum()
        if tot > 0:
            tr["cog_x"] = float((msk.sum(axis=2) * X).sum() / tot)
            tr["cog_y"] = float((msk.sum(axis=2) * Y).sum() / tot)
            tr["cog_z"] = float((msk.sum(axis=(0, 1)) * zz).sum() / tot)
        stem = (r < 0.15)[:, :, None] & (zz[None, None, :] < zb)
        sub[...] = np.maximum(sub, (6.0 * stem).astype(np.float32))
    if P["shrubs"]:
        noise = ndi.gaussian_filter(rng.normal(size=(nx, nx)), 8.0 / res * 0.25)
        noise = (noise - noise.mean()) / noise.std()
        shrub = (noise > 0.6)
        low = zz < 1.2
        A[:, :, low] = np.maximum(A[:, :, low], (0.6 * shrub[:, :, None]).astype(np.float32))
    # pulses
    n = int(cfg["density"] * size * size)
    gxp = rng.uniform(0, size, n)
    gyp = rng.uniform(0, size, n)
    lx = np.array(cfg["lines_x"])
    sx = lx[rng.integers(0, len(lx), n)] if cfg.get('overlap') else lx[np.argmin(np.abs(gxp[:, None] - lx[None, :]), axis=1)]
    alt = cfg["altitude"]
    alive = np.ones(n, bool)
    out_x, out_y, out_z, out_p = [], [], [], []
    ds_z = res
    zg_g = zg(gxp, gyp)
    for k in range(nz - 1, -1, -1):
        zrel = zz[k]                                    # height above the ground under the pulse's target point
        frac = zrel / (alt - zg_g)
        px = gxp + (sx - gxp) * frac
        hag_at = zrel + zg_g - zg(px, gyp)               # height above the ground under the pulse right here
        kk = np.floor(hag_at / res).astype(int)
        okk = (kk >= 0) & (kk < nz)
        ix = np.clip((px / res).astype(int), 0, nx - 1)
        iy = np.clip((gyp / res).astype(int), 0, nx - 1)
        a = np.where(okk, A[ix, iy, np.clip(kk, 0, nz - 1)], 0.0)
        slant = ds_z / np.maximum(np.cos(np.arctan(np.abs(sx - gxp) / alt)), 0.5)
        pint = 1.0 - np.exp(-cfg["k"] * a * slant)
        hit = alive & (rng.random(n) < pint)
        if hit.any():
            out_x.append(px[hit] + rng.normal(0, 0.05, hit.sum()))
            out_y.append(gyp[hit] + rng.normal(0, 0.05, hit.sum()))
            out_z.append(hag_at[hit] + rng.normal(0, 0.05, hit.sum()))
            out_p.append(np.nonzero(hit)[0])
            cont = rng.random(n) < cfg["partial"]
            alive &= ~(hit & ~cont)
    g = alive & (rng.random(n) < cfg["ground_hit"])
    out_x.append(gxp[g]); out_y.append(gyp[g]); out_z.append(np.abs(rng.normal(0, 0.05, g.sum()))); out_p.append(np.nonzero(g)[0])
    x, y, z = np.concatenate(out_x), np.concatenate(out_y), np.concatenate(out_z)
    pid = np.concatenate(out_p)
    # return number per pulse (returns were generated top-down) and number of returns of the pulse
    nr_ = np.bincount(pid, minlength=n)
    order = np.argsort(pid, kind="stable")
    rn = np.empty(len(pid), np.int32)
    first = np.cumsum(np.r_[0, nr_[:-1]])
    rn[order] = np.arange(len(pid)) - first[pid[order]] + 1
    global LAST_RETURNS
    # what a LAS file would carry: scan angle (whole degrees), GPS time (along-track), flight line id
    sa = np.round(np.degrees(np.arctan2(gxp - sx, alt)))
    LAST_RETURNS = dict(scan_angle=sa[pid], gps_time=(gyp / 8.0 + (sx > 30) * 100.0)[pid], psid=(1 + (sx > 30)).astype(int)[pid], pulse=pid, rn=rn, nr=nr_[pid], n_pulses=n, sx=sx, gx=gxp, gy=gyp, A=A, res=res, k=cfg['k'], altitude=alt)
    truth = [dict(id=i + 1, cog_x=t_.get("cog_x", t_["x"]), cog_y=t_.get("cog_y", t_["y"]), cog_z=t_.get("cog_z", 0.5 * t_["H"]), top_dx=t_.get("top_dx", 0.0), top_dy=t_.get("top_dy", 0.0), x=t_["x"], y=t_["y"], H=t_["H"], R=t_["R"], s=t_["s"], p=t_["p"], zb=t_["zb"],
                  story=t_["story"]) for i, t_ in enumerate(trees)]
    return x, y, z, truth


def truth_label(x, y, z, truth):
    """Which true tree does each point belong to (the crown whose top surface is highest over the point and below
    it)? 0 for ground and shrubs. Used to score point-level accuracy."""
    lab = np.zeros(len(x), np.int32)
    best = np.full(len(x), -1.0)
    for t in truth:
        r = np.hypot(x - t["x"], y - t["y"])
        top = t["H"] * np.exp(-(r / t["s"]) ** (2 * t["p"]))
        ok = (z >= t["zb"]) & (z <= top + 0.25) & (z >= 1.0)
        score = np.where(ok, top - np.abs(z - top) * 0.0, -1.0)
        upd = ok & (score > best)
        lab[upd] = t["id"]
        best[upd] = score[upd]
    return lab
