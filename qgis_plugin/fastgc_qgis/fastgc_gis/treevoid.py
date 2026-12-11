"""Ground-return voids ("anti-Gaussians") under tree crowns.

A crown blocks laser pulses (Beer-Lambert), so under it the ground-level returns thin out to nothing at the centre and
recover through a wall to the open-ground density. The distance from every location to the nearest ground-level
return is a bump over each void; its maxima are the void peaks (candidate stem positions), its value is the empty radius.
Needs numpy and scipy only."""
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import maximum_filter


def open_density(gx, gy, size_xy, win=4.0):
    """Open-ground return density (points per m2): a high quantile of the density in win x win windows."""
    x0, y0, x1, y1 = size_xy
    nx = max(int((x1 - x0) / win), 1)
    ny = max(int((y1 - y0) / win), 1)
    H, _, _ = np.histogram2d(gx, gy, bins=[nx, ny], range=[[x0, x0 + nx * win], [y0, y0 + ny * win]])
    return float(np.quantile(H / (win * win), 0.9)) if H.size else 0.0


def void_field(gx, gy, bbox, cell=0.25, smooth=0.5):
    """Empty-radius field D (m) on a grid; returns D, x0, y0, cell."""
    x0, y0, x1, y1 = bbox
    nx = int(np.ceil((x1 - x0) / cell)) + 1
    ny = int(np.ceil((y1 - y0) / cell)) + 1
    occ = np.zeros((nx, ny), bool)
    ix = np.clip(((gx - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((gy - y0) / cell).astype(int), 0, ny - 1)
    occ[ix, iy] = True
    D = ndi.distance_transform_edt(~occ) * cell
    if smooth:
        D = ndi.gaussian_filter(D, smooth / cell)
    return D, x0, y0, cell


def void_peaks(gx, gy, bbox, min_radius=None, min_sep=1.5, cell=0.25, smooth=0.5):
    """Void peaks as (x, y, empty radius). min_radius defaults to three open-ground point spacings (at least 0.6 m)."""
    D, x0, y0, c = void_field(gx, gy, bbox, cell, smooth)
    rho0 = open_density(gx, gy, bbox)
    s0 = 1.0 / np.sqrt(rho0) if rho0 > 0 else 1.0
    if min_radius is None:
        min_radius = max(3.0 * s0, 0.6)
    size = max(int(round(min_sep / c)), 3)
    mx = (D == maximum_filter(D, size=size)) & (D >= min_radius)
    ii, jj = np.nonzero(mx)
    # a plateau gives several equal maxima: keep one per connected plateau
    lab, n = ndi.label(mx)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        a, b = np.nonzero(m)
        out.append((x0 + (a.mean() + 0.5) * c, y0 + (b.mean() + 0.5) * c, float(D[a[0], b[0]])))
    return out, D, (x0, y0, c), dict(open_density=rho0, spacing=s0, min_radius=min_radius)


def void_depth(gx, gy, bbox, sigma=0.9, cell=0.25):
    """Void depth V in 0..1 on a grid: 1 - (smoothed ground-return density / open-ground density). V is the
    anti-Gaussian of a tree: ~1 at the empty centre, falling through the wall to 0 at the open-ground density.
    Smoothing a count grid with a Gaussian makes it robust to the few pulses that leak through a crown."""
    x0, y0, x1, y1 = bbox
    nx = int(np.ceil((x1 - x0) / cell)) + 1
    ny = int(np.ceil((y1 - y0) / cell)) + 1
    cnt, _, _ = np.histogram2d(gx, gy, bins=[nx, ny], range=[[x0, x0 + nx * cell], [y0, y0 + ny * cell]])
    sm = ndi.gaussian_filter(cnt, sigma / cell, mode="constant")
    one = ndi.gaussian_filter(np.ones_like(cnt), sigma / cell, mode="constant")   # edge normalisation
    dens = sm / np.maximum(one, 1e-6) / (cell * cell)
    rho0 = open_density(gx, gy, bbox)
    V = np.clip(1.0 - dens / max(rho0, 1e-9), 0.0, 1.0)
    return V, (x0, y0, cell), rho0


def density_void_peaks(gx, gy, bbox, sigma=0.9, vmin=0.5, min_sep=1.6, cell=0.25):
    """Peaks of the void depth: (x, y, depth). The centre of a flat-bottomed void is the centroid of its deepest part."""
    V, (x0, y0, c), rho0 = void_depth(gx, gy, bbox, sigma, cell)
    Vs = ndi.gaussian_filter(V, 1.0 / c)
    size = max(int(round(min_sep / c)), 3)
    mx = (Vs >= maximum_filter(Vs, size=size) - 1e-9) & (Vs >= vmin)
    lab, n = ndi.label(mx)
    out = []
    for k in range(1, n + 1):
        a, b = np.nonzero(lab == k)
        i0, j0 = int(round(a.mean())), int(round(b.mean()))
        # centroid of the deep part of the void around this maximum (within 3 m)
        r = int(3.0 / c)
        sl = (slice(max(i0 - r, 0), i0 + r + 1), slice(max(j0 - r, 0), j0 + r + 1))
        w = np.where(Vs[sl] >= 0.9 * Vs[i0, j0], Vs[sl], 0.0)
        sub = Vs[sl]
        ii, jj = np.meshgrid(sl[0].start + np.arange(sub.shape[0]), sl[1].start + np.arange(sub.shape[1]), indexing="ij")
        cx = (w * ii).sum() / w.sum()
        cy = (w * jj).sum() / w.sum()
        out.append((x0 + (cx + 0.5) * c, y0 + (cy + 0.5) * c, float(Vs[i0, j0])))
    return out, Vs, (x0, y0, c), rho0


def void_labels(Vs, grid, peaks, floor=0.2):
    """Void catchments: a marker watershed on the void depth, markers at the void peaks. Every cell with depth above
    `floor` belongs to the void (= tree) whose catchment it is in; the void is a label. Returns an int grid."""
    x0, y0, c = grid
    markers = np.zeros(Vs.shape, np.int32)
    for k, (px, py, _d) in enumerate(peaks, 1):
        i = int(np.clip((px - x0) / c, 0, Vs.shape[0] - 1))
        j = int(np.clip((py - y0) / c, 0, Vs.shape[1] - 1))
        markers[i, j] = k
    img = np.clip((1.0 - Vs) * 255, 0, 255).astype(np.uint8)
    lab = ndi.watershed_ift(img, markers)
    lab[Vs < floor] = 0
    return lab


def label_points(x, y, lab, grid):
    x0, y0, c = grid
    i = np.clip(((x - x0) / c).astype(int), 0, lab.shape[0] - 1)
    j = np.clip(((y - y0) / c).astype(int), 0, lab.shape[1] - 1)
    return lab[i, j]


def split_by_voids(x, y, h, ids, story, lab, grid, min_pts=40, min_frac=0.25):
    """A crest segment that spans two or more void catchments (each with enough of its points) is two or more trees
    that were fused in the canopy surface: split it along the catchment boundaries."""
    ids = ids.copy()
    nxt = int(ids.max()) + 1
    log = []
    vl = label_points(x, y, lab, grid)
    for i in np.unique(ids[(ids > 0) & (story == 1)]):
        m = np.nonzero(ids == i)[0]
        v = vl[m]
        u, cnt = np.unique(v[v > 0], return_counts=True)
        keep = [(a, b) for a, b in zip(u, cnt) if b >= min_pts and b >= min_frac * len(m)]
        if len(keep) < 2:
            continue
        keep.sort(key=lambda t: -t[1])
        for a, _b in keep[1:]:
            sel = m[v == a]
            ids[sel] = nxt
            log.append(dict(kind="void_split", seg=int(i), new=nxt, n=int(len(sel))))
            nxt += 1
    return ids, log


def ray_ground(x, y, h, lines_x, altitude):
    """Where on the ground the pulse of each return was heading: the ray from the flight line to the return, carried on
    to the ground. Needs the scan geometry (in real data: scan angle and flight direction; here the line positions)."""
    lx = np.asarray(lines_x, float)
    s = lx[np.argmin(np.abs(x[:, None] - lx[None, :]), axis=1)]
    return x + (x - s) * h / np.maximum(altitude - h, 1.0), y


def ray_ground_slope(x, y, h, lines_x, altitude, zg, iters=6):
    """Ray projection over sloped terrain. h is the height above ground, zg(x, y) the terrain height (from the DEM).
    The pulse that returned from absolute height Z = zg(x, y) + h came down a ray from the flight line; find the
    ground point g it was aimed at, where the ray meets the terrain."""
    lx = np.asarray(lines_x, float)
    s = lx[np.argmin(np.abs(x[:, None] - lx[None, :]), axis=1)]
    Z = zg(x, y) + h
    g = x.copy()
    for _ in range(iters):
        zgg = zg(g, y)
        g = x - (s - g) * (Z - zgg) / (altitude - zgg)
    return g, y


# ---------------------------------------------------------------------------------------------------------------
# Optical-depth bumps. Ground returns are Poisson with mean  m = lambda0 * area * exp(-D),  D = sum of one Gaussian
# bump per tree (optical depth adds over the crowns a pulse crosses). The bumps are fitted by maximum likelihood.
# ---------------------------------------------------------------------------------------------------------------
def _grid_counts(gx, gy, bbox, cell):
    x0, y0, x1, y1 = bbox
    nx = int(np.ceil((x1 - x0) / cell))
    ny = int(np.ceil((y1 - y0) / cell))
    cnt, _, _ = np.histogram2d(gx, gy, bins=[nx, ny], range=[[x0, x0 + nx * cell], [y0, y0 + ny * cell]])
    return cnt, (x0, y0, cell)


def _fill_nan(A, ok):
    """Fill cells where ok is False from nearby observed cells (linear in the convex hull, nearest outside)."""
    from scipy.interpolate import griddata
    ii, jj = np.nonzero(ok)
    if len(ii) < 4:
        return A
    qi, qj = np.nonzero(~ok)
    if not len(qi):
        return A
    out = A.copy()
    v = griddata((ii, jj), A[ok], (qi, qj), method="linear")
    bad = np.isnan(v)
    if bad.any():
        v[bad] = griddata((ii, jj), A[ok], (qi[bad], qj[bad]), method="nearest")
    out[qi, qj] = v
    return out


def pulse_gaps(px, py, bbox, cell=0.5, sigma=0.7, frac=0.5):
    """Cells the sensor did not sample: smoothed pulse count below `frac` of the typical sampled count."""
    pc, grid = _grid_counts(px, py, bbox, cell)
    ps = ndi.gaussian_filter(pc, sigma / cell, mode="nearest")
    ok = ps > frac * np.median(ps[ps > 0.5]) if (ps > 0.5).any() else ps > 0
    return ~ok, pc, grid


def fill_canopy(x, y, h, pulses, bbox, cell=0.5, hmin=1.0, per_cell=3, seed=0):
    """CHM-style fill: where no pulse went (a missed scan-line track) the canopy top is interpolated from the nearby
    observed canopy top and a few pseudo points are laid on it. Returns (x, y, h, is_pseudo) with the pseudo points appended;
    a real canopy gap (pulses went there and found ground) is left alone."""
    gap, pc, grid = pulse_gaps(pulses[0], pulses[1], bbox, cell)
    x0, y0, c = grid
    nx, ny = gap.shape
    m = h >= hmin
    top = np.zeros((nx, ny))
    ii = np.clip(((x[m] - x0) / c).astype(int), 0, nx - 1)
    jj = np.clip(((y[m] - y0) / c).astype(int), 0, ny - 1)
    np.maximum.at(top, (ii, jj), h[m])
    seen = (~gap)
    filled = _fill_nan(top, seen)
    gi, gj = np.nonzero(gap & (filled >= hmin))
    rng = np.random.default_rng(seed)
    px = np.repeat(x0 + (gi + 0.5) * c, per_cell) + rng.uniform(-c / 2, c / 2, len(gi) * per_cell)
    py = np.repeat(y0 + (gj + 0.5) * c, per_cell) + rng.uniform(-c / 2, c / 2, len(gi) * per_cell)
    ph = np.repeat(filled[gi, gj], per_cell)
    return (np.r_[x, px], np.r_[y, py], np.r_[h, ph], np.r_[np.zeros(len(x), bool), np.ones(len(px), bool)])


def optical_depth(gx, gy, bbox, cell=0.5, sigma=0.7, pulses=None, fill=False):
    """D = -ln(local ground-return intensity / expected intensity), floored at 0. Returns D, counts, lambda0, grid.

    Without `pulses` the expected intensity is one open-ground density for the whole area, so a stretch the sensor never
    sampled (a gap between scan lines) reads as a void. With `pulses` = (x, y) of the ground aim point of every pulse,
    the expectation is the number of pulses that actually crossed each cell times the open-ground return rate per pulse:
    D = -ln(ground returns / pulses). Cells no pulse crossed carry no information (lambda0 = 0 there, D = 0)."""
    cnt, grid = _grid_counts(gx, gy, bbox, cell)
    sm = ndi.gaussian_filter(cnt, sigma / cell, mode="nearest")
    if pulses is None:
        rho0 = open_density(gx, gy, bbox)
        lam0 = rho0 * cell * cell                                   # expected returns per cell in the open
        D = -np.log(np.clip((sm + 0.25) / max(lam0, 1e-9), 1e-3, 1.0))
        return D, cnt, lam0, grid
    pc, _ = _grid_counts(pulses[0], pulses[1], bbox, cell)
    ps = ndi.gaussian_filter(pc, sigma / cell, mode="nearest")
    ok = ps > 0.5
    rate = float(np.percentile(sm[ok] / ps[ok], 90)) if ok.any() else 1.0      # open-ground returns per pulse
    lam = ndi.gaussian_filter(pc, 0.0) * rate                       # expected ground returns per cell, shadow-free
    D = np.where(ok, -np.log(np.clip((sm + 0.25) / np.maximum(ps * rate + 0.25, 1e-9), 1e-3, 1.0)), 0.0)
    if fill:                                                          # DEM-style fill of the transmission across unsampled tracks
        gap, _, _ = pulse_gaps(pulses[0], pulses[1], bbox, cell, sigma)
        D = np.where(gap, _fill_nan(D, ~gap), D)
        typ = float(np.median(pc[~gap])) if (~gap).any() else 0.0
        lam = np.where(gap, typ * rate, lam)
        cnt = np.where(gap, lam * np.exp(-D), cnt)
    return D, cnt, lam, grid


def fit_bumps(cnt, lam0, grid, seeds, sigma0=1.5, amax=6.0, iters=150, win=4.0):
    """Maximum-likelihood Gaussian bumps of optical depth. seeds: list of (x, y, A0). Returns list of dict(x, y, A, sigma)."""
    from scipy.optimize import minimize
    x0, y0, c = grid
    nx, ny = cnt.shape
    K = len(seeds)
    if K == 0:
        return []
    th0 = np.array([[a, (x - x0) / c, (y - y0) / c, sigma0 / c] for x, y, a in seeds], float).ravel()   # cell units
    ii = np.arange(nx)[:, None]
    jj = np.arange(ny)[None, :]
    lo = np.tile([0.05, -5.0, -5.0, 0.8 / c], K)
    hi = np.tile([amax, nx + 5.0, ny + 5.0, 6.0 / c], K)

    def fun(th):
        T = th.reshape(K, 4)
        Dt = np.zeros((nx, ny))
        parts = []
        for A, mx, my, s in T:
            r = int(win * s) + 2
            i0, i1 = max(int(mx) - r, 0), min(int(mx) + r + 1, nx)
            j0, j1 = max(int(my) - r, 0), min(int(my) + r + 1, ny)
            if i1 <= i0 or j1 <= j0:
                parts.append(None)
                continue
            di = ii[i0:i1] + 0.5 - mx
            dj = jj[:, j0:j1] + 0.5 - my
            g = np.exp(-0.5 * (di * di + dj * dj) / (s * s))
            Dt[i0:i1, j0:j1] += A * g
            parts.append((i0, i1, j0, j1, di, dj, g))
        m = lam0 * np.exp(-Dt)
        nll = float((m - cnt * (np.log(np.maximum(m, 1e-12)))).sum())
        dl = m - cnt                                              # d nll / dD  with  m = lam0 exp(-D) : (-m + n) * (-1) ... see below
        grad = np.zeros((K, 4))
        for k, p in enumerate(parts):
            if p is None:
                continue
            i0, i1, j0, j1, di, dj, g = p
            w = (cnt[i0:i1, j0:j1] - m[i0:i1, j0:j1])             # d nll / d D = n - m   (nll = m - n ln m, ln m = c - D)
            A, mx, my, s = th.reshape(K, 4)[k]
            grad[k, 0] = (w * g).sum()
            grad[k, 1] = (w * A * g * di / (s * s)).sum()
            grad[k, 2] = (w * A * g * dj / (s * s)).sum()
            grad[k, 3] = (w * A * g * (di * di + dj * dj) / (s ** 3)).sum()
        return nll, grad.ravel()

    res = minimize(fun, th0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=iters))
    T = res.x.reshape(K, 4)
    return [dict(x=x0 + (t[1]) * c, y=y0 + (t[2]) * c, A=float(t[0]), sigma=float(t[3] * c)) for t in T]


def bump_peaks(gx, gy, bbox, cell=0.5, sigma=0.7, dmin=0.8, min_sep=1.8, amin=0.9, fit=True, pulses=None, fill=False):
    """Seeds = maxima of the optical-depth map above dmin; then fitted. Returns bumps with A >= amin."""
    D, cnt, lam0, grid = optical_depth(gx, gy, bbox, cell, sigma, pulses, fill)
    x0, y0, c = grid
    size = max(int(round(min_sep / c)), 3)
    mx = (D >= maximum_filter(D, size=size) - 1e-9) & (D >= dmin)
    lab, n = ndi.label(mx)
    seeds = []
    for k in range(1, n + 1):
        a, b = np.nonzero(lab == k)
        seeds.append((x0 + (a.mean() + 0.5) * c, y0 + (b.mean() + 0.5) * c, float(min(D[a[0], b[0]], 5.0))))
    if not fit:
        return [dict(x=s[0], y=s[1], A=s[2], sigma=1.5) for s in seeds], D
    out = fit_bumps(cnt, lam0, grid, seeds)
    return [b for b in out if b["A"] >= amin], D


def pseudo_surface(gx, gy, bbox, cell=0.5, sigma=0.7, scale=6.0, dmin=0.25):
    """The void as a second surface: pseudo-points at the cell centres whose height is scale * optical depth. Seen from
    below the forest, the voids are crowns: the same waveform machinery that finds the crests of the canopy finds the
    peaks (tree tops of the pseudo-forest) and the catchments of the voids, down to the plateau of open ground."""
    D, cnt, lam0, grid = optical_depth(gx, gy, bbox, cell, sigma)
    x0, y0, c = grid
    ii, jj = np.nonzero(D >= dmin)
    return x0 + (ii + 0.5) * c, y0 + (jj + 0.5) * c, scale * D[ii, jj], D, grid
