"""Top-view and side-view PNG maps of an Inspect selection, one unique colour per tree (Qt painter, no extra deps)."""
import colorsys
import math

import numpy as np

try:
    from .qt import QtCore, QtGui
except ImportError:                                     # loaded stand-alone by the engine's Python --
    import importlib                                     # dynamic lookup (not a literal "from PySide6
    QtCore = importlib.import_module("PySide6.QtCore")   # import ...") so the QGIS Plugin Repository's
    QtGui = importlib.import_module("PySide6.QtGui")     # Qt6-compatibility checker does not flag it

GROUND = (228, 230, 200)                 # pale greenish off-white; kept well outside tree_palette's saturated
                                          # hues so ground points are never confused with a tree/shrub cluster
OTHER = (170, 170, 170)


def tree_palette(n):
    """n clearly different colours (golden-angle hues, alternating lightness)."""
    out = []
    for i in range(n):
        r, g, b = colorsys.hls_to_rgb((i * 0.61803398875) % 1.0, 0.42 if i % 2 else 0.55, 0.85)
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return out


def _colors(tree, cls, ids):
    pal = dict(zip(ids, tree_palette(len(ids))))
    col = np.empty((len(tree), 3), np.uint8)
    col[:] = OTHER
    col[cls == 2] = GROUND
    for k, c in pal.items():
        col[tree == k] = c
    return col, pal


def _line_axes(vertices):
    """Distance along the drawn line for a profile; plain X for a polygon."""
    v = np.asarray(vertices, float)
    return v


def _canvas(w, h):
    img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_RGB32)
    img.fill(QtGui.QColor(255, 255, 255))
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    return img, p


def _nice(v):
    e = 10 ** math.floor(math.log10(max(v, 1e-9)))
    for m in (1, 2, 5, 10):
        if m * e >= v:
            return m * e
    return 10 * e


def _draw_pts(p, px, py, col, r):
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    for a, b, c in zip(px, py, col):
        p.setBrush(QtGui.QColor(int(c[0]), int(c[1]), int(c[2])))
        p.drawEllipse(QtCore.QPointF(float(a), float(b)), r, r)


def _title(p, w, text):
    f = p.font(); f.setPointSize(11); f.setBold(True); p.setFont(f)
    p.setPen(QtGui.QColor(20, 20, 20)); p.drawText(14, 22, text)
    f.setBold(False); f.setPointSize(9); p.setFont(f)


def top_view(d, trees, vertices, kind, title="Top view", size=(1400, 1000)):
    from scipy.spatial import ConvexHull
    W, H = size
    img, p = _canvas(W, H)
    x, y, tree, cls = d["x"], d["y"], d["tree"], d["cls"]
    ids = [t["id"] for t in trees]
    col, pal = _colors(tree, cls, ids)
    v = np.asarray(vertices, float)
    allx = np.concatenate([x, v[:, 0]]); ally = np.concatenate([y, v[:, 1]])
    m = 70
    sc = min((W - 2 * m) / max(np.ptp(allx), 1e-6), (H - 2 * m - 20) / max(np.ptp(ally), 1e-6))
    ox, oy = allx.min(), ally.max()
    X = lambda a: m + (a - ox) * sc                       # noqa: E731
    Y = lambda b: m + 20 + (oy - b) * sc                  # noqa: E731
    order = np.argsort(d["hag"])                          # low points first, tree tops end up on top
    _draw_pts(p, X(x[order]), Y(y[order]), col[order], max(1.2, min(3.0, 0.02 * sc * 2)))
    for t in trees:
        k = t["id"]; mk = tree == k
        if mk.sum() >= 3:
            try:
                pts = np.column_stack([x[mk], y[mk]]); hv = pts[ConvexHull(pts).vertices]
                poly = QtGui.QPolygonF([QtCore.QPointF(X(a), Y(b)) for a, b in hv])
                c = pal[k]
                p.setPen(QtGui.QPen(QtGui.QColor(*c), 2)); p.setBrush(QtCore.Qt.BrushStyle.NoBrush); p.drawPolygon(poly)
            except Exception:  # nosec B110 -- one tree's outline failing to draw must not blank the whole overview figure
                pass
        p.setPen(QtGui.QColor(10, 10, 10))
        p.drawText(QtCore.QPointF(X(t["top_x"]) + 4, Y(t["top_y"]) - 4), f"{k}  {t['height_m']:.1f} m")
        p.setBrush(QtGui.QColor(0, 0, 0)); p.drawEllipse(QtCore.QPointF(X(t["top_x"]), Y(t["top_y"])), 2.5, 2.5)
    p.setPen(QtGui.QPen(QtGui.QColor(220, 30, 30), 2)); p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    pg = QtGui.QPolygonF([QtCore.QPointF(X(a), Y(b)) for a, b in v])
    p.drawPolygon(pg) if kind == "polygon" else p.drawPolyline(pg)
    bar = _nice(60 / sc)                                   # scale bar ~60 px
    p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 3)); y0 = H - 28
    p.drawLine(int(m), y0, int(m + bar * sc), y0); p.setPen(QtGui.QColor(0, 0, 0))
    p.drawText(int(m), y0 - 6, f"{bar:g} m")
    p.drawText(W - 150, H - 20, f"{len(trees)} tree(s)   N ↑")
    _title(p, W, title)
    p.end()
    return img


def side_view(d, trees, vertices, kind, title="Side view", size=(1400, 700)):
    W, H = size
    img, p = _canvas(W, H)
    x, y, tree, cls, hag = d["x"], d["y"], d["tree"], d["cls"], d["hag"]
    z = d["z"]
    v = np.asarray(vertices, float)
    if kind == "line" and len(v) >= 2:                      # distance along the drawn line
        seg = np.hypot(np.diff(v[:, 0]), np.diff(v[:, 1])); cum = np.concatenate([[0], np.cumsum(seg)])
        a, b = v[0], v[-1]
        dx, dy = b - a; L = math.hypot(dx, dy) or 1.0
        u = ((x - a[0]) * dx + (y - a[1]) * dy) / L
        label = "distance along line (m)"
        tu = lambda t: ((t["top_x"] - a[0]) * dx + (t["top_y"] - a[1]) * dy) / L      # noqa: E731
    else:
        u = x - x.min(); label = "west-east distance (m)"
        x0 = x.min()
        tu = lambda t: t["top_x"] - x0                     # noqa: E731
    ids = [t["id"] for t in trees]
    col, pal = _colors(tree, cls, ids)
    m = 70
    sc = min((W - 2 * m) / max(np.ptp(u), 1e-6), (H - 2 * m - 20) / max(np.ptp(z), 1e-6))
    zmin, zmax = z.min(), z.max()
    X = lambda a: m + (a - u.min()) * sc                    # noqa: E731
    Y = lambda c: H - m - (c - zmin) * sc                   # noqa: E731
    order = np.argsort(tree > 0, kind="stable")             # trees drawn over ground / other
    _draw_pts(p, X(u[order]), Y(z[order]), col[order], 1.8)
    p.setPen(QtGui.QColor(10, 10, 10))
    for t in trees:
        p.drawText(QtCore.QPointF(X(tu(t)) - 14, Y(t["top_z"]) - 8), f"{t['id']}  {t['height_m']:.1f} m")
    p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 1))
    p.drawLine(int(m), int(H - m), int(W - m), int(H - m)); p.drawLine(int(m), int(H - m), int(m), int(m + 20))
    p.drawText(int(W / 2 - 60), int(H - 22), label)
    for zz in np.linspace(zmin, zmax, 5):
        p.drawText(8, int(Y(zz)) + 4, f"{zz:.0f}"); p.drawLine(int(m - 4), int(Y(zz)), int(m), int(Y(zz)))
    p.drawText(8, int(m + 14), "elevation (m)")
    _title(p, W, title)
    p.end()
    return img


def save_maps(d, trees, vertices, kind, prefix):
    """Writes ``<prefix>_topview.png`` and ``<prefix>_sideview.png``; returns both paths."""
    a, b = f"{prefix}_topview.png", f"{prefix}_sideview.png"
    top_view(d, trees, vertices, kind).save(a)
    side_view(d, trees, vertices, kind).save(b)
    return a, b


# ---------------------------------------------------------------------------------------------------------------
# One-figure overview of a segmented plot: the whole plot with every tree in its own colour, four marked 10 x 10 m
# windows, and for each window a zoomed top view with a line transect plus the side view (height above ground) of
# all trees under that transect.
# ---------------------------------------------------------------------------------------------------------------
def tree_color(k):
    """A stable, clearly different colour for tree id k (same in every panel and in the table)."""
    r, g, b = colorsys.hls_to_rgb((int(k) * 0.61803398875) % 1.0, 0.42 if int(k) % 2 else 0.55, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


def pick_windows(x, y, ids, n=4, size=10.0):
    """The n non-overlapping size x size windows with the most distinct trees (ties: more points)."""
    x0, y0 = float(x.min()), float(y.min())
    step = size / 2.0
    nx = max(1, int(np.ceil((x.max() - x0 - size) / step)) + 1)
    ny = max(1, int(np.ceil((y.max() - y0 - size) / step)) + 1)
    tree = ids > 0
    cands = []
    for i in range(nx):
        for j in range(ny):
            ax, ay = x0 + i * step, y0 + j * step
            m = tree & (x >= ax) & (x < ax + size) & (y >= ay) & (y < ay + size)
            if m.any():
                cands.append((len(np.unique(ids[m])), int(m.sum()), ax, ay))
    cands.sort(reverse=True)
    chosen = []
    for _nt, _np, ax, ay in cands:
        if all(abs(ax - cx) >= size or abs(ay - cy) >= size for cx, cy in chosen):
            chosen.append((ax, ay))
        if len(chosen) == n:
            break
    return chosen


def _pts(p, X, Y, ids, r):
    """Draw points grouped by tree id (one pen per tree: fast and uniform)."""
    p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    for k in np.unique(ids):
        c = OTHER if k == 0 else tree_color(k)
        m = ids == k
        pen = QtGui.QPen(QtGui.QColor(*c)); pen.setWidthF(r * 2); pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        poly = QtGui.QPolygonF([QtCore.QPointF(float(a), float(b)) for a, b in zip(X[m], Y[m])])
        p.drawPoints(poly)


def plot_overview(x, y, h, ids, out_png, title="Segmented trees", boxes=4, size=10.0, strip=2.0, max_main=350_000):
    """x, y, h (height above ground), ids (tree id, 0 = none) of the vegetation points. Writes a PNG."""
    from scipy.spatial import ConvexHull
    W, H = 2600, 1500
    img, p = _canvas(W, H)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    f = p.font(); f.setPixelSize(22); p.setFont(f)
    # --- main map ---------------------------------------------------------------------------------------------
    mw, mh = 1300, 1400
    m = 60
    sc = min((mw - 2 * m) / max(np.ptp(x), 1e-6), (mh - 2 * m - 30) / max(np.ptp(y), 1e-6))
    ox, oy = float(x.min()), float(y.max())
    X = lambda a: m + (a - ox) * sc                       # noqa: E731
    Y = lambda b: m + 40 + (oy - b) * sc                  # noqa: E731
    sel = np.arange(len(x))
    if len(x) > max_main:
        keep = (ids > 0) | (np.random.default_rng(1).random(len(x)) < max_main / len(x))
        sel = np.nonzero(keep)[0]
    order = sel[np.argsort(h[sel], kind="stable")]
    _pts(p, X(x[order]), Y(y[order]), ids[order], max(1.0, min(3.0, 0.25 * sc)))
    n_trees = int(len(np.unique(ids[ids > 0])))
    wins = pick_windows(x, y, ids, boxes, size)
    for i, (ax, ay) in enumerate(wins):
        letter = "ABCD"[i] if i < 4 else str(i + 1)
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 4)); p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.drawRect(QtCore.QRectF(X(ax), Y(ay + size), size * sc, size * sc))
        cy = ay + size / 2
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 3, QtCore.Qt.PenStyle.DashLine))
        p.drawLine(QtCore.QPointF(X(ax), Y(cy)), QtCore.QPointF(X(ax + size), Y(cy)))
        p.setPen(QtGui.QColor(0, 0, 0)); ff = p.font(); ff.setPixelSize(34); ff.setBold(True); p.setFont(ff)
        p.drawText(QtCore.QPointF(X(ax) + 4, Y(ay + size) - 8), letter)
        ff.setPixelSize(22); ff.setBold(False); p.setFont(ff)
    p.setPen(QtGui.QColor(20, 20, 20)); ff = p.font(); ff.setPixelSize(28); ff.setBold(True); p.setFont(ff)
    p.drawText(20, 38, f"{title}   {n_trees} trees")
    ff.setBold(False); ff.setPixelSize(22); p.setFont(ff)
    bar = _nice(120 / sc); p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 4)); yb = mh - 18
    p.drawLine(int(m), yb, int(m + bar * sc), yb); p.drawText(int(m), yb - 8, f"{bar:g} m")
    # --- panels -----------------------------------------------------------------------------------------------
    pw, ph = 620, 700
    for i, (ax, ay) in enumerate(wins):
        col, row = i % 2, i // 2
        px0, py0 = mw + 20 + col * (pw + 20), 10 + row * (ph + 20)
        p.setPen(QtGui.QPen(QtGui.QColor(160, 160, 160), 2)); p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.drawRect(QtCore.QRectF(px0, py0, pw, ph))
        inwin = (x >= ax) & (x < ax + size) & (y >= ay) & (y < ay + size)
        letter = "ABCD"[i] if i < 4 else str(i + 1)
        ff = p.font(); ff.setPixelSize(26); ff.setBold(True); p.setFont(ff); p.setPen(QtGui.QColor(20, 20, 20))
        p.drawText(px0 + 10, py0 + 30, f"{letter}  {size:g} x {size:g} m, transect {strip:g} m wide")
        ff.setBold(False); ff.setPixelSize(20); p.setFont(ff)
        # zoomed top view (square, size x size)
        side = 380
        tx0, ty0 = px0 + (pw - side) / 2, py0 + 44
        s2 = side / size
        T = lambda a: tx0 + (a - ax) * s2                  # noqa: E731
        U = lambda b: ty0 + (ay + size - b) * s2           # noqa: E731
        p.setPen(QtGui.QPen(QtGui.QColor(120, 120, 120), 1)); p.setBrush(QtGui.QColor(246, 246, 246))
        p.drawRect(QtCore.QRectF(tx0, ty0, side, side))
        oi = np.nonzero(inwin)[0]; oi = oi[np.argsort(-h[oi], kind="stable")]       # low trees last: understory stays visible
        _pts(p, T(x[oi]), U(y[oi]), ids[oi], 2.2)
        cy = ay + size / 2
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 3)); p.drawLine(QtCore.QPointF(T(ax), U(cy)), QtCore.QPointF(T(ax + size), U(cy)))
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 1, QtCore.Qt.PenStyle.DashLine))
        for dy in (-strip / 2, strip / 2):
            p.drawLine(QtCore.QPointF(T(ax), U(cy + dy)), QtCore.QPointF(T(ax + size), U(cy + dy)))
        # side view of the transect, height above ground
        strip_m = inwin & (np.abs(y - cy) <= strip / 2)
        sx0, sy0, sw_, sh_ = px0 + 90, ty0 + side + 40, pw - 120, ph - side - 44 - 90
        hmax = max(float(h[strip_m].max()) if strip_m.any() else 5.0, 5.0)
        hmax = float(np.ceil(hmax / 5.0) * 5.0)
        S = lambda a: sx0 + (a - ax) / size * sw_          # noqa: E731
        Z = lambda v: sy0 + sh_ - v / hmax * sh_           # noqa: E731
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 2))
        p.drawLine(QtCore.QPointF(sx0, Z(0)), QtCore.QPointF(sx0 + sw_, Z(0))); p.drawLine(QtCore.QPointF(sx0, Z(0)), QtCore.QPointF(sx0, Z(hmax)))
        for v in np.arange(0, hmax + 0.1, 5.0):
            p.drawLine(QtCore.QPointF(sx0 - 5, Z(v)), QtCore.QPointF(sx0, Z(v))); p.drawText(QtCore.QPointF(sx0 - 40, Z(v) + 6), f"{v:.0f}")
        for v in (0, 5, 10):
            p.drawText(QtCore.QPointF(S(ax + v) - 8, Z(0) + 26), f"{v}")
        p.drawText(QtCore.QPointF(sx0 + sw_ / 2 - 120, Z(0) + 52), "distance along transect (m)")
        p.save(); p.translate(px0 + 24, sy0 + sh_ / 2 + 90); p.rotate(-90); p.drawText(0, 0, "height above ground (m)"); p.restore()
        si = np.nonzero(strip_m)[0]; si = si[np.argsort(ids[si], kind="stable")]
        _pts(p, S(x[si]), Z(h[si]), ids[si], 2.4)
        for k in np.unique(ids[si][ids[si] > 0]):
            mk = strip_m & (ids == k); t = np.argmax(np.where(mk, h, -1))
            p.setPen(QtGui.QColor(10, 10, 10)); p.drawText(QtCore.QPointF(S(x[t]) - 24, Z(h[t]) - 8), f"{k}  {h[t]:.1f} m")
    p.end()
    img.save(str(out_png))
    return str(out_png)
