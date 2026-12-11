"""Beer-Lambert attenuation-corrected layers: a 3D foliage-density ("plant area density") field and gap fraction.

Per xy cell and height layer: the pulses that reach the layer are the pulses sent (first returns) minus those whose
last return is already above it. The share of those that is intercepted in the layer gives the transmission of the
layer, T = 1 - hits / reaching, and the foliage density is -ln(T)/dz. A layer under a thick crown is thus not "empty
because it is shaded": the number of hits is divided by the number of pulses that could have made them.
Inputs are the return number and the number of returns of every point (all discrete-return formats store both).
Numpy and scipy only."""
import numpy as np
from scipy import ndimage as ndi


def layers(x, y, z, rn, nr, bbox, cell=0.5, dz=0.5, zmax=34.0, sigma=1.0, min_reach=4.0):
    """Returns PAD (nx, ny, nz) in 1/layer units (-ln T), the gap fraction by layer cumulated from the top
    (fraction of pulses that get past each layer height), and the grid (x0, y0, cell, dz)."""
    x0, y0, x1, y1 = bbox
    nx = int(np.ceil((x1 - x0) / cell))
    ny = int(np.ceil((y1 - y0) / cell))
    nz = int(np.ceil(zmax / dz))
    ix = np.clip(((x - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((y - y0) / cell).astype(int), 0, ny - 1)
    iz = np.clip((z / dz).astype(int), 0, nz - 1)
    hits = np.zeros((nx, ny, nz))
    np.add.at(hits, (ix, iy, iz), 1.0)
    last = np.zeros((nx, ny, nz))
    m = rn == nr
    np.add.at(last, (ix[m], iy[m], iz[m]), 1.0)
    sent = np.zeros((nx, ny))
    f = rn == 1
    np.add.at(sent, (ix[f], iy[f]), 1.0)
    # pulses reaching layer k = sent - last returns in layers above k
    above = np.cumsum(last[:, :, ::-1], axis=2)[:, :, ::-1] - last           # strictly above
    reach = sent[:, :, None] - above
    s = sigma / cell
    hs = ndi.gaussian_filter(hits, (s, s, 0))
    rs = ndi.gaussian_filter(reach, (s, s, 0))
    lam = np.where(rs >= min_reach, hs / np.maximum(rs, 1e-9), 0.0)
    T = 1.0 - np.clip(lam, 0.0, 0.95)
    pad = -np.log(T)
    ss = ndi.gaussian_filter(sent, s)
    gap = np.where((ss >= min_reach)[:, :, None], rs / np.maximum(ss[:, :, None], 1e-9), 1.0)
    return pad, np.clip(gap, 0, 1), (x0, y0, cell, dz)


def understory_peaks(pad, grid, thr=0.10, min_gap=1.5, min_run=1.0, z_min=1.0, sigma=0.75, umin=0.8, min_sep=1.6):
    """Understory = the lowest foliage run of a column when a gap of at least `min_gap` separates it from foliage
    above. Returns peaks (x, y, mass) of the smoothed understory mass map, and the map."""
    x0, y0, c, dz = grid
    nx, ny, nz = pad.shape
    F = pad > thr
    k0 = int(round(z_min / dz))
    gap_n = int(round(min_gap / dz))
    run_n = int(round(min_run / dz))
    U = np.zeros((nx, ny))
    for i in range(nx):
        for j in range(ny):
            col = F[i, j, k0:]
            if not col.any():
                continue
            # runs of foliage from the bottom
            idx = np.nonzero(col)[0]
            runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
            # merge runs separated by less than a gap
            merged = [runs[0]]
            for r in runs[1:]:
                if r[0] - merged[-1][-1] - 1 < gap_n:
                    merged[-1] = np.arange(merged[-1][0], r[-1] + 1)
                else:
                    merged.append(r)
            if len(merged) >= 2 and len(merged[0]) >= run_n:
                lo = merged[0]
                U[i, j] = pad[i, j, k0 + lo[0]:k0 + lo[-1] + 1].sum()
    Us = ndi.gaussian_filter(U, sigma / c)
    size = max(int(round(min_sep / c)), 3)
    mx = (Us == ndi.maximum_filter(Us, size=size)) & (Us >= umin)
    lab, n = ndi.label(mx)
    out = []
    for k in range(1, n + 1):
        a, b = np.nonzero(lab == k)
        out.append((x0 + (a.mean() + 0.5) * c, y0 + (b.mean() + 0.5) * c, float(Us[a[0], b[0]])))
    return out, Us


def contact_frequency(sx, sy, sz, ex, ey, ez, hx, hy, hz, bbox, cell=0.5, dz=0.5, zmax=34.0, step=0.25):
    """Ray-traced foliage density from the scan trajectory. Every pulse flies from its sensor position (sx, sy, sz)
    to its last return (ex, ey, ez) (heights above ground). The path length it spends in each voxel is accumulated, and
    so is every return (hx, hy, hz) it produced there. Intercepts per metre of path = k * foliage density (the contact
    frequency); a voxel that is shaded simply has little path flown through it, not a low density.
    Returns hits, path (nx, ny, nz) and the grid."""
    x0, y0, x1, y1 = bbox
    nx = int(np.ceil((x1 - x0) / cell))
    ny = int(np.ceil((y1 - y0) / cell))
    nz = int(np.ceil(zmax / dz))
    hits = np.zeros((nx, ny, nz))
    ih = np.clip(((hx - x0) / cell).astype(int), 0, nx - 1)
    jh = np.clip(((hy - y0) / cell).astype(int), 0, ny - 1)
    kh = np.clip((hz / dz).astype(int), 0, nz - 1)
    np.add.at(hits, (ih, jh, kh), 1.0)
    path = np.zeros((nx, ny, nz))
    n = len(sx)
    zs = np.arange(step / 2, zmax, step)
    for a in range(0, n, 20000):
        b = min(a + 20000, n)
        s_x, s_y, s_z = sx[a:b, None], sy[a:b, None], sz[a:b, None]
        e_x, e_y, e_z = ex[a:b, None], ey[a:b, None], ez[a:b, None]
        t = (s_z - zs[None, :]) / np.maximum(s_z - e_z, 1e-6)           # 0 at the sensor, 1 at the last return
        ok = (t <= 1.0) & (zs[None, :] >= np.maximum(e_z, 0.0))
        px = s_x + (e_x - s_x) * t
        py = s_y + (e_y - s_y) * t
        length = np.sqrt((e_x - s_x) ** 2 + (e_y - s_y) ** 2 + (s_z - e_z) ** 2) / np.maximum(s_z - e_z, 1e-6) * step
        i = ((px - x0) / cell).astype(int)
        j = ((py - y0) / cell).astype(int)
        k = np.minimum((zs[None, :] / dz).astype(int), nz - 1)
        ok &= (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        kk = np.broadcast_to(k, i.shape)
        np.add.at(path, (i[ok], j[ok], kk[ok]), np.broadcast_to(length, i.shape)[ok])
    return hits, path, (x0, y0, cell, dz)


def cylinder_test(aim_x, aim_y, z_first, z_last, has_ground, hits_aim_x, hits_aim_y, hits_z, cx, cy, top, radius=1.0,
                  open_ratio=None, cos_theta=1.0):
    """Beer-Lambert along a tree's axis. The cylinder has its axis along the pulse ray from the tree top to the ground
    point (cx, cy) and the given radius. Pulses are counted by where they were aimed (aim_x, aim_y: the ray carried to
    the ground). Returns dict(sent, ground, hits, path, D_ground, D_hits): the optical depth from the share of
    pulses that reach the ground, and from the intercepts per metre of path flown times the length of the cylinder.
    The two should agree when one tree stands there."""
    near = np.hypot(aim_x - cx, aim_y - cy) <= radius
    sent = int(near.sum())
    if sent < 8:
        return dict(sent=sent, ground=0, hits=0, path=0.0, D_ground=np.nan, D_hits=np.nan)
    ground = int((near & has_ground).sum())
    nearh = np.hypot(hits_aim_x - cx, hits_aim_y - cy) <= radius
    hits = int((nearh & (hits_z > 0.4) & (hits_z <= top + 0.5)).sum())
    end = np.clip(z_last[near], 0.0, top)
    path = float(np.maximum(top - end, 0.0).sum() / cos_theta)             # metres of ray flown inside the cylinder
    ratio = ground / sent
    tau = ratio / open_ratio if open_ratio else ratio
    D_ground = float(-np.log(np.clip(tau, 1e-3, 1.0)))
    D_hits = float(hits / max(path, 1e-6) * top / cos_theta)
    return dict(sent=sent, ground=ground, hits=hits, path=path, D_ground=D_ground, D_hits=D_hits)
