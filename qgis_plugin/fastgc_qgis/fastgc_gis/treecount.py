"""How many trees, and are they fused: pooled seeds of the crest and the ground void, optionally triangulated.

Seeds: the crest top of every waveform segment (carried along its ray to the ground) and the fitted optical-depth bumps
of the ground returns. A crest and a bump within `match` of each other are one tree. A bump with no crest is a tree the
crest surface did not resolve, a crest with no bump a tree whose shadow is shared.
Where two flight lines overlap, the shadow of a crown mass seen from each line is displaced in opposite directions,
the two rays cross at the mass: pairs of bumps give its position and height. With overlap, a bump seen from one line
only is not trusted. A crest segment that holds two or more trees is flagged as fused."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import treewave, treevoid


def _tops(x, y, h, ids):
    out = {}
    for i in np.unique(ids[ids > 0]):
        m = np.nonzero(ids == i)[0]
        k = m[np.argmax(h[m])]
        out[int(i)] = (float(x[k]), float(y[k]), float(h[k]))
    return out


def _pair(A, B, tol):
    if not len(A) or not len(B):
        return []
    C = np.array([[np.hypot(a[0] - b[0], a[1] - b[1]) for b in B] for a in A])
    r, c = linear_sum_assignment(np.where(C <= tol, C, 1e6))
    return [(a, b) for a, b in zip(r, c) if C[a, b] <= tol]


def centres(x, y, h, geom=None, psid=None, match=2.2, tri_pair=4.0, require_two_lines=True, rn=None, fill=False):
    """Returns (tree centres, crest segment ids). Centre dicts: x, y, kind, seg (crest segment id or 0), z (triangulated only)."""
    ids, _ = treewave.segment(x, y, h, cell=0.5, min_sep=1.5, min_prominence=1.0, understory=False)
    tops = _tops(x, y, h, ids)
    keys = list(tops)
    if geom and keys:
        pg = treevoid.ray_ground(np.array([tops[k][0] for k in keys]), np.array([tops[k][1] for k in keys]),
                                 np.array([tops[k][2] for k in keys]), geom["lines_x"], geom["altitude"])
        proj = {k: (pg[0][i], pg[1][i]) for i, k in enumerate(keys)}
    else:
        proj = {k: (tops[k][0], tops[k][1]) for k in keys}
    bbox = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    g = h < 0.4
    pulses = None
    if rn is not None and geom:                                    # per-pulse transmission: sampling gaps are not voids
        f = rn == 1
        pg0 = treevoid.ray_ground(x[f], y[f], h[f], geom["lines_x"], geom["altitude"])
        pulses = (np.asarray(pg0[0]), np.asarray(pg0[1]))
    bumps = [(b["x"], b["y"], b["A"]) for b in treevoid.bump_peaks(x[g], y[g], bbox, pulses=pulses, fill=fill)[0]]
    # triangulation from two overlapping lines
    tri = []
    lines = [] if psid is None else [p for p in np.unique(psid[g]) if (g & (psid == p)).sum() > 3000]
    if geom and geom.get("line_of_psid") and len(lines) >= 2:
        s = {p: geom["line_of_psid"][int(p)] for p in lines[:2]}
        p1, p2 = lines[0], lines[1]
        b1 = [(b["x"], b["y"], b["A"]) for b in treevoid.bump_peaks(x[g & (psid == p1)], y[g & (psid == p1)], bbox)[0]]
        b2 = [(b["x"], b["y"], b["A"]) for b in treevoid.bump_peaks(x[g & (psid == p2)], y[g & (psid == p2)], bbox)[0]]
        s1, s2 = s[p1], s[p2]
        alt = geom["altitude"]
        for a, b in _pair(b1, b2, tri_pair):
            zt = float(np.clip(alt * (b1[a][0] - b2[b][0]) / (s2 - s1), 1.0, 35.0))
            xf = (b1[a][0] + s1 * zt / alt) / (1 + zt / alt)
            tri.append((xf, 0.5 * (b1[a][1] + b2[b][1]), zt))
    out = []
    pr = _pair([proj[k] for k in keys], bumps, match)
    used_c = {a for a, _ in pr}
    used_b = {b for _, b in pr}
    for a, b in pr:
        out.append(dict(x=tops[keys[a]][0], y=tops[keys[a]][1], kind="crest+void", seg=keys[a]))
    for a, k in enumerate(keys):
        if a not in used_c:
            out.append(dict(x=tops[k][0], y=tops[k][1], kind="crest", seg=k))
    for b, v in enumerate(bumps):
        if b not in used_b:
            out.append(dict(x=v[0], y=v[1], kind="void", seg=0))
    if tri:
        # refine with the triangulated mass centre where one lies close; a void without any triangulated partner is dropped
        keep = []
        T = np.array([(t[0], t[1]) for t in tri])
        for c in out:
            d = np.hypot(T[:, 0] - c["x"], T[:, 1] - c["y"])
            j = int(np.argmin(d))
            if d[j] <= 2.5:
                c.update(x=float(tri[j][0]), y=float(tri[j][1]), z=float(tri[j][2]), kind=c["kind"] + "+tri")
                keep.append(c)
            elif c["kind"] != "void" or not require_two_lines:
                keep.append(c)
        out = keep
    # assign each centre to a crest segment (nearest projected point of a segment) to flag fused segments
    if len(keys):
        P = np.c_[treevoid.ray_ground(x[ids > 0], y[ids > 0], h[ids > 0], geom["lines_x"], geom["altitude"])] if geom else np.c_[x[ids > 0], y[ids > 0]]
        sid = ids[ids > 0]
        from scipy.spatial import cKDTree
        tree = cKDTree(P)
        for c in out:
            if c["seg"] == 0:
                d, j = tree.query([c["x"], c["y"]])
                c["host"] = int(sid[j]) if d <= 1.5 else 0
            else:
                c["host"] = c["seg"]
    return out, ids


def fused_segments(cs):
    cnt = {}
    for c in cs:
        if c.get("host"):
            cnt[c["host"]] = cnt.get(c["host"], 0) + 1
    return {k for k, v in cnt.items() if v >= 2}
