"""Inspect tool: transect / polygon extraction, profile view, interactive 3D view and tree table.

Used by the QGIS plugin (the map tool draws the line / polygon) and usable stand-alone. The heavy work (reading the
LAS/LAZ, ground heights, region growing) runs in the engine's Python through ``inspect_core``.
"""
import csv
import json
import math
import queue
import subprocess  # nosec B404 -- used only with fixed argv/argv[0] from controlled discovery, never shell=True; see call sites
import tempfile
import threading
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from . import settings
from .environment import EngineNotFound, clean_env, _flags, engine_python, find_engine
from .qt import QtCore, QtGui, QtWidgets, enum
from .runs import last_run

W = QtWidgets
GROUND = (228, 230, 200)                 # pale greenish off-white, deliberately outside the tree palette's hue
                                          # range so a ground-classified cluster is never mistaken for a small
                                          # shrub/tree in the 3D view
OTHER = (150, 150, 150)                 # non-ground that does not belong to a tree
TREE_GREENS = [(34, 139, 34), (0, 110, 40), (96, 170, 40), (20, 150, 90), (70, 120, 20), (60, 190, 90)]


def tree_colors(tree: np.ndarray, hag: np.ndarray) -> np.ndarray:
    """Per-point forest green; each tree gets its own green, shaded dark (low) to light (high)."""
    out = np.empty((len(tree), 3), dtype=np.float32)
    out[:] = OTHER
    for k in np.unique(tree[tree > 0]):
        m = tree == k
        base = np.array(TREE_GREENS[(int(k) - 1) % len(TREE_GREENS)], dtype=np.float32)
        h = hag[m]
        t = np.clip((h - h.min()) / max(float(h.max() - h.min()), 1e-6), 0, 1)[:, None]
        out[m] = base * (0.55 + 0.6 * t)
    return np.clip(out, 0, 255)


def unique_tree_colors(tree: np.ndarray, hag: np.ndarray, ground: np.ndarray, selected: int = 0) -> np.ndarray:
    """Rich template: every tree its own clearly different colour (same as in the plot figure and the table), ground
    brown, other points grey. A selected tree keeps its colour; the rest fades."""
    from .treemaps import tree_color
    out = np.empty((len(tree), 3), dtype=np.float32)
    out[:] = OTHER
    for k in np.unique(tree[tree > 0]):
        out[tree == k] = tree_color(k)
    if selected:
        fade = (tree != selected) & (tree > 0)
        out[fade] = out[fade] * 0.25 + 255 * 0.75
    out[ground] = GROUND
    return out


def colorize(d: dict, mode: str) -> np.ndarray:
    """(n, 3) float colours. Modes: 'Ground / non-ground', 'Trees', 'Height'."""
    n = len(d["x"])
    cls, hag, tree = d["cls"], d["hag"], d["tree"]
    col = np.empty((n, 3), dtype=np.float32)
    ground = cls == 2
    if mode == "Unique trees":
        return unique_tree_colors(tree, hag, ground, int(d.get("_sel", 0)))
    if mode == "Height":
        t = np.clip(hag / max(float(np.percentile(hag, 99)), 1e-6), 0, 1)[:, None]
        lo, hi = np.array([30, 60, 140], np.float32), np.array([250, 230, 60], np.float32)
        col[:] = lo + (hi - lo) * t
    else:
        col[:] = OTHER
        nonground = ~ground
        t = np.clip(hag / max(float(np.percentile(hag[nonground], 99)) if nonground.any() else 1.0, 1e-6), 0, 1)[:, None]
        col[nonground] = (np.array([20, 110, 30], np.float32) + np.array([110, 120, 40], np.float32) * t)[nonground]
        if mode == "Trees":
            tc = tree_colors(tree, hag)
            col[tree > 0] = tc[tree > 0]
            col[nonground & (tree == 0)] = OTHER
    col[ground] = GROUND
    return col


def _pos(e):
    return e.position() if hasattr(e, "position") else e.pos()


class _Canvas(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 280)
        self.setMouseTracking(True)
        self.d: Optional[dict] = None
        self.colors: Optional[np.ndarray] = None
        self._img: Optional[QtGui.QImage] = None

    def set_data(self, d, colors):
        self.d, self.colors = d, colors
        self._img = None
        self.update()

    def set_colors(self, colors):
        self.colors = colors
        self._img = None
        self.update()

    def _to_image(self, buf: np.ndarray) -> QtGui.QImage:
        h, w = buf.shape[:2]
        buf = np.ascontiguousarray(buf)
        img = QtGui.QImage(buf.data, w, h, 4 * w, QtGui.QImage.Format.Format_RGBA8888 if hasattr(QtGui.QImage, "Format")
                           else QtGui.QImage.Format_RGBA8888)
        self._keep = buf
        return img.copy()


def _nice(v):
    if v <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(v))
    for m in (1, 2, 5, 10):
        if v <= m * e:
            return m * e
    return 10 * e


class ProfileView(_Canvas):
    """Side view along the transect (distance along the line horizontally, elevation vertically)."""

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self._hover = None
        self._scr = None
        self.equal = True
        self.trees: List[dict] = []
        self.vertices: list = []
        self.kind = "line"

    def set_meta(self, trees, vertices, kind):
        self.trees, self.vertices, self.kind = trees, vertices, kind

    def _axes(self):
        d = self.d
        x, y = d["x"], d["y"]
        if self.kind == "line" and len(self.vertices) >= 2:
            v = np.asarray(self.vertices, float)
            seg = np.diff(v, axis=0)
            L = np.hypot(seg[:, 0], seg[:, 1])
            cum = np.r_[0, np.cumsum(L)]
            s = np.zeros(len(x))
            best = np.full(len(x), np.inf)
            for i in range(len(seg)):                     # nearest segment, distance measured along the polyline
                if L[i] == 0:
                    continue
                u = seg[i] / L[i]
                t = np.clip((x - v[i, 0]) * u[0] + (y - v[i, 1]) * u[1], 0, L[i])
                dist = np.hypot(x - (v[i, 0] + u[0] * t), y - (v[i, 1] + u[1] * t))
                m = dist < best
                s[m] = cum[i] + t[m]
                best[m] = dist[m]
            return s
        xy = np.c_[x - x.mean(), y - y.mean()]
        _u, _s, vt = np.linalg.svd(xy[:: max(1, len(xy) // 20000)], full_matrices=False)
        return xy @ vt[0]

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(250, 250, 250))
        if self.d is None or not len(self.d["x"]):
            p.drawText(self.rect(), enum(QtCore.Qt, "AlignmentFlag", "AlignCenter"), "Draw a line or a polygon on the map")
            return
        w, h = self.width(), self.height()
        ml, mr, mt, mb = 58, 14, 14, 34
        s = self._axes()
        z = self.d["z"]
        s0, s1, z0, z1 = float(s.min()), float(s.max()), float(z.min()), float(z.max())
        pw, ph = w - ml - mr, h - mt - mb
        sx = pw / max(s1 - s0, 1e-6)
        sz = ph / max(z1 - z0, 1e-6)
        if self.equal:
            sx = sz = min(sx, sz)
        px = (ml + (s - s0) * sx).astype(np.int64)
        py = (mt + ph - (z - z0) * sz).astype(np.int64)
        self._scr = (px, py, s)
        buf = np.full((h, w, 4), 250, dtype=np.uint8)
        order = np.argsort(self.d["hag"])                   # high points on top
        c = self.colors[order].astype(np.uint8)
        for dx in (0, 1):
            for dy in (0, 1):
                xi = np.clip(px[order] + dx, 0, w - 1)
                yi = np.clip(py[order] + dy, 0, h - 1)
                buf[yi, xi, :3] = c
        buf[..., 3] = 255
        p.drawImage(0, 0, self._to_image(buf))
        pen = QtGui.QPen(QtGui.QColor(60, 60, 60)); p.setPen(pen)
        p.drawRect(ml, mt, pw, ph)
        for axis in (0, 1):
            span = (s1 - s0) if axis == 0 else (z1 - z0)
            step = _nice(span / 6)
            v = math.ceil((s0 if axis == 0 else z0) / step) * step
            while v <= (s1 if axis == 0 else z1) + 1e-9:
                if axis == 0:
                    X = int(ml + (v - s0) * sx); p.drawLine(X, mt + ph, X, mt + ph + 4)
                    p.drawText(X - 20, mt + ph + 18, f"{v:g}")
                else:
                    Y = int(mt + ph - (v - z0) * sz); p.drawLine(ml - 4, Y, ml, Y)
                    p.drawText(2, Y + 4, f"{v:g}")
                v += step
        p.drawText(ml + pw // 2 - 50, h - 4, "distance along line (m)")
        f = p.font(); f.setBold(True); p.setFont(f)
        for t in self.trees:                                 # label each tree with its height
            m = (self.d["tree"] == t["id"])
            if not m.any():
                continue
            top = int(np.argmax(np.where(m, self.d["hag"], -1e9)))
            p.setPen(QtGui.QColor(0, 90, 30))
            p.drawText(int(ml + (s[top] - s0) * sx) - 18, int(mt + ph - (z[top] - z0) * sz) - 6,
                       f"#{t['id']}  {t['height_m']:.1f} m")
        i = self._hover                                      # cursor read-out, as in a GIS profile window
        if i is not None and i < len(px):
            f.setBold(False); p.setFont(f)
            p.setPen(QtGui.QPen(QtGui.QColor(30, 30, 30), 1, enum(QtCore.Qt, "PenStyle", "DashLine")))
            p.drawLine(int(px[i]), mt, int(px[i]), mt + ph); p.drawLine(ml, int(py[i]), ml + pw, int(py[i]))
            tid = int(self.d["tree"][i])
            lines = [f"distance {s[i]:.1f} m", f"elevation {z[i]:.2f} m", f"height above ground {self.d['hag'][i]:.2f} m",
                     f"tree {tid}" if tid else ("ground" if int(self.d["cls"][i]) == 2 else "no tree")]
            bw, bh = 190, 18 * len(lines) + 8
            bx = int(px[i]) + 12 if px[i] + 12 + bw < w else int(px[i]) - bw - 12
            by = int(py[i]) + 12 if py[i] + 12 + bh < h else int(py[i]) - bh - 12
            p.fillRect(bx, by, bw, bh, QtGui.QColor(255, 255, 255, 235)); p.setPen(QtGui.QColor(60, 60, 60)); p.drawRect(bx, by, bw, bh)
            for j, t in enumerate(lines):
                p.drawText(bx + 6, by + 18 * (j + 1), t)

    def mouseMoveEvent(self, e):
        if self.d is None or getattr(self, "_scr", None) is None:
            return
        pos = e.position() if hasattr(e, "position") else e.pos()
        px, py, _s = self._scr
        d2 = (px - pos.x()) ** 2 + (py - pos.y()) ** 2
        i = int(np.argmin(d2))
        self._hover = i if d2[i] <= 12 ** 2 else None
        self.update()

    def leaveEvent(self, _e):
        self._hover = None
        self.update()


class OrbitView(_Canvas):
    """Interactive 3D point view: drag = rotate, right/middle drag = pan, wheel = zoom, double-click = recenter the
    pivot on the clicked point (CloudCompare-style, for finer zoom/rotate control), and an optional box-select mode
    that dims everything outside a drawn rectangle so the user can focus on one region."""

    def __init__(self):
        super().__init__()
        self.yaw, self.pitch, self.zoom, self.vexag = 0.6, 0.45, 1.0, 1.0
        self.pan = np.zeros(2)
        self._last = None
        self.vertices: list = []
        self.kind = None                        # "line" | "polygon" | "polygons" -- see paintEvent's outline guard
        self.pivot = None                      # (x, y, z) world point the view orbits around; None = data centroid
        self.box_mode = False                   # True while the "Draw box to focus" tool is armed / in use
        self._box_drag_start = None              # screen-space anchor while dragging a new box
        self._box_screen = None                  # current rubber-band rect in screen space, while dragging
        self.focus_rect = None                   # finished (x0, y0, x1, y1) in *world* XY, or None to clear dimming

    def reset(self):
        self.yaw, self.pitch, self.zoom, self.pan = 0.6, 0.45, 1.0, np.zeros(2)
        self.pivot = None
        self.update()

    def clear_focus(self):
        self.focus_rect = None
        self.box_mode = False
        self.update()

    def set_box_mode(self, on):
        self.box_mode = bool(on)
        if not on:
            self._box_drag_start = self._box_screen = None
        self.update()

    def _center(self):
        if self.pivot is not None:
            return self.pivot
        d = self.d
        return (float(d["x"].mean()), float(d["y"].mean()), float(d["z"].mean()))

    def mousePressEvent(self, e):
        self._last = _pos(e)
        self._btn = e.button()
        if self.box_mode and self._btn == enum(QtCore.Qt, "MouseButton", "LeftButton"):
            self._box_drag_start = _pos(e)
            self._box_screen = None

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        p = _pos(e)
        if self.box_mode and self._box_drag_start is not None:
            self._box_screen = (self._box_drag_start.x(), self._box_drag_start.y(), p.x(), p.y())
            self._last = p
            self.update()
            return
        dx, dy = p.x() - self._last.x(), p.y() - self._last.y()
        self._last = p
        if self._btn == enum(QtCore.Qt, "MouseButton", "LeftButton"):
            self.yaw += dx * 0.01
            self.pitch = float(np.clip(self.pitch + dy * 0.01, -1.55, 1.55))
        else:
            self.pan += (dx, dy)
        self.update()

    def mouseReleaseEvent(self, _e):
        if self.box_mode and self._box_screen is not None and self.d is not None and len(self.d["x"]):
            self._finish_box()
        self._last = None
        self._box_drag_start = self._box_screen = None

    def mouseDoubleClickEvent(self, e):
        """Double-click: re-centre the orbit pivot on whatever point lands nearest the click, like CloudCompare."""
        if self.d is None or not len(self.d["x"]):
            return
        p = _pos(e)
        sx, sy, depth = self._project(self.d["x"], self.d["y"], self.d["z"])
        d2 = (sx - p.x()) ** 2 + (sy - p.y()) ** 2
        order = np.argsort(depth)              # prefer the nearest-to-camera point among close candidates
        near = order[d2[order] <= 15 ** 2]
        i = int(near[0]) if len(near) else int(np.argmin(d2))
        self.pivot = (float(self.d["x"][i]), float(self.d["y"][i]), float(self.d["z"][i]))
        self.pan = np.zeros(2)
        self.update()

    def _finish_box(self):
        """Turn the dragged screen rectangle into a world-space XY rectangle (projected back through the current
        view), stored in ``focus_rect`` so paintEvent can dim every point outside it."""
        x0s, y0s, x1s, y1s = self._box_screen
        if abs(x1s - x0s) < 4 or abs(y1s - y0s) < 4:
            self._box_screen = None
            return
        sx, sy, _ = self._project(self.d["x"], self.d["y"], self.d["z"])
        lo_x, hi_x = sorted((x0s, x1s))
        lo_y, hi_y = sorted((y0s, y1s))
        inside = (sx >= lo_x) & (sx <= hi_x) & (sy >= lo_y) & (sy <= hi_y)
        if not inside.any():
            self._box_screen = None
            return
        self.focus_rect = (float(self.d["x"][inside].min()), float(self.d["y"][inside].min()),
                           float(self.d["x"][inside].max()), float(self.d["y"][inside].max()))
        self._box_screen = None

    def wheelEvent(self, e):
        self.zoom *= 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.update()

    def _project(self, x, y, z):
        d = self.d
        cx, cy, cz = self._center()
        X, Y, Z = x - cx, y - cy, (z - cz) * self.vexag
        cyw, syw, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        x1 = X * cyw - Y * syw
        y1 = X * syw + Y * cyw
        sx = x1
        sy = Z * cp - y1 * sp          # screen up
        depth = y1 * cp + Z * sp
        ext = max(float(np.ptp(d["x"])), float(np.ptp(d["y"])), float(np.ptp(d["z"])) * self.vexag, 1e-6)
        k = 0.9 * min(self.width(), self.height()) / ext * self.zoom
        return self.width() / 2 + sx * k + self.pan[0], self.height() / 2 - sy * k + self.pan[1], depth

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(24, 26, 30))
        if self.d is None or not len(self.d["x"]):
            p.setPen(QtGui.QColor(200, 200, 200))
            p.drawText(self.rect(), enum(QtCore.Qt, "AlignmentFlag", "AlignCenter"), "Draw a line or a polygon on the map")
            return
        w, h = self.width(), self.height()
        sx, sy, depth = self._project(self.d["x"], self.d["y"], self.d["z"])
        order = np.argsort(-depth)                            # far first, near points overwrite
        xi, yi = sx[order].astype(np.int64), sy[order].astype(np.int64)
        c = self.colors[order].astype(np.uint8)
        if self.focus_rect is not None:                       # grey out / dim everything outside the drawn box
            x0, y0, x1, y1 = self.focus_rect
            xx, yy = self.d["x"][order], self.d["y"][order]
            outside = (xx < x0) | (xx > x1) | (yy < y0) | (yy > y1)
            c = c.copy()
            c[outside] = (c[outside] * 0.18 + np.array([24, 26, 30], np.float32) * 0.82).astype(np.uint8)
        buf = np.zeros((h, w, 4), dtype=np.uint8); buf[..., :3] = (24, 26, 30); buf[..., 3] = 255
        for dx in (0, 1):
            for dy in (0, 1):
                a, b = xi + dx, yi + dy
                ok = (a >= 0) & (a < w) & (b >= 0) & (b < h)
                buf[b[ok], a[ok], :3] = c[ok]
        p.drawImage(0, 0, self._to_image(buf))
        # several selected crowns at once ("polygons") carry one ring per crown, not one flat list of points --
        # drawing that as a single outline would be wrong (it would connect unrelated crowns' corners together),
        # so this overlay is skipped for that kind rather than risk a misleading line; the point cloud and tree
        # table above are unaffected either way, this is purely the yellow outline overlay.
        if self.kind != "polygons" and len(self.vertices) >= 2:                   # the transect / outline at the lowest elevation
            v = np.asarray(self.vertices, float)
            zz = np.full(len(v), float(self.d["z"].min()))
            if self.vertices and len(v) > 2 and getattr(self, "closed", False):
                v, zz = np.vstack([v, v[:1]]), np.r_[zz, zz[:1]]
            a, b, _ = self._project(v[:, 0], v[:, 1], zz)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 220, 0), 2))
            for i in range(len(a) - 1):
                p.drawLine(int(a[i]), int(b[i]), int(a[i + 1]), int(b[i + 1]))
        if self._box_screen is not None:                      # live rubber-band while dragging a focus box
            x0s, y0s, x1s, y1s = self._box_screen
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1, enum(QtCore.Qt, "PenStyle", "DashLine")))
            p.drawRect(int(min(x0s, x1s)), int(min(y0s, y1s)), int(abs(x1s - x0s)), int(abs(y1s - y0s)))
        p.setPen(QtGui.QColor(190, 190, 190))
        hint = "drag: rotate   right-drag: pan   wheel: zoom   double-click: recentre"
        if self.box_mode:
            hint = "drag a box to focus on that region (grey out the rest)"
        p.drawText(8, 16, hint)


class InspectDialog(W.QDialog):
    """Non-modal Inspect window: pick a dataset, draw a line/polygon on the map, view profile + 3D + trees."""

    def __init__(self, parent=None, draw_callback: Optional[Callable[[str, float], None]] = None,
                 stop_callback: Optional[Callable[[], None]] = None, add_to_map: Optional[Callable[[str], None]] = None,
                 list_layers: Optional[Callable[[], List[tuple]]] = None):
        super().__init__(parent)
        self.setWindowTitle("FAST-GC Inspect")
        self.resize(900, 720)
        self._draw, self._stop, self._add, self._list_layers = draw_callback, stop_callback, add_to_map, list_layers
        self._q: "queue.Queue" = queue.Queue()
        self._busy = False
        self._data: Optional[dict] = None
        self._summary: dict = {}
        self._last_geom = None
        root = W.QVBoxLayout(self)
        if list_layers:                        # pick a point cloud already loaded in the QGIS Layers panel
            lr = W.QHBoxLayout(); root.addLayout(lr)
            lr.addWidget(W.QLabel("Loaded layer"))
            self.layer_combo = W.QComboBox(); self.layer_combo.setMinimumWidth(320); lr.addWidget(self.layer_combo, 1)
            self.layer_combo.currentIndexChanged.connect(self._layer_chosen)
            b = W.QPushButton("Refresh"); b.clicked.connect(self._refresh_layers); lr.addWidget(b)
        row = W.QHBoxLayout(); root.addLayout(row)
        row.addWidget(W.QLabel("Point cloud (LAS/LAZ)"))
        self.file_edit = W.QLineEdit(settings.get("inspect_file", "")); row.addWidget(self.file_edit, 1)
        b = W.QPushButton("Browse…"); b.clicked.connect(self._browse); row.addWidget(b)
        b = W.QPushButton("Last run"); b.setToolTip("Use the merged ground-classified cloud of the last FAST-GC run")
        b.clicked.connect(self._use_last); row.addWidget(b)
        if add_to_map:
            b = W.QPushButton("Show on map"); b.clicked.connect(lambda: self._add(self.file_edit.text())); row.addWidget(b)
        if list_layers:
            self._refresh_layers()          # now that file_edit exists -- _refresh_layers' own auto-pick writes to it
        r2 = W.QHBoxLayout(); root.addLayout(r2)
        self.mode = W.QComboBox(); self.mode.addItems(["Line transect", "Polygon"]); r2.addWidget(self.mode)
        r2.addWidget(W.QLabel("Width (m)"))
        self.width = W.QDoubleSpinBox(); self.width.setRange(0.5, 500.0); self.width.setSingleStep(0.5)
        self.width.setValue(1.0); r2.addWidget(self.width)
        self.grow = W.QCheckBox("Grow whole trees"); self.grow.setChecked(True); r2.addWidget(self.grow)
        self.grow_from = W.QComboBox(); self.grow_from.addItems(["Auto (tree clouds, then CHM)", "Point cloud", "CHM", "Waveform (re-segment)", "Tree clouds (from the run)"])
        r2.addWidget(self.grow_from)
        r2.addWidget(W.QLabel("Min tree height (m)"))
        self.minh = W.QDoubleSpinBox(); self.minh.setRange(0.2, 10); self.minh.setValue(1.0); r2.addWidget(self.minh)
        r3 = W.QHBoxLayout(); root.addLayout(r3)
        self.draw_btn = W.QPushButton("Draw on map"); self.draw_btn.clicked.connect(self._start_draw); r3.addWidget(self.draw_btn)
        r3.addWidget(W.QLabel("Colour"))
        self.cmode = W.QComboBox(); self.cmode.addItems(["Unique trees", "Trees", "Ground / non-ground", "Height"])
        self.cmode.currentTextChanged.connect(self._recolor); r3.addWidget(self.cmode)
        r3.addWidget(W.QLabel("Vertical ×"))
        self.vex = W.QDoubleSpinBox(); self.vex.setRange(0.5, 5); self.vex.setSingleStep(0.5); self.vex.setValue(1.0)
        self.vex.valueChanged.connect(self._vex); r3.addWidget(self.vex)
        b = W.QPushButton("Reset 3D view"); b.clicked.connect(lambda: self.orbit.reset()); r3.addWidget(b)
        self.box_btn = W.QPushButton("Draw box to focus"); self.box_btn.setCheckable(True)
        self.box_btn.setToolTip("Drag a box on the 3D view: everything outside it is greyed out so you can focus on one region")
        self.box_btn.toggled.connect(self._toggle_box_mode); r3.addWidget(self.box_btn)
        b = W.QPushButton("Clear focus"); b.clicked.connect(self._clear_focus); r3.addWidget(b)
        r3.addStretch(1)
        b = W.QPushButton("Save points…"); b.clicked.connect(self._save_points); r3.addWidget(b)
        b = W.QPushButton("Save trees (CSV)…"); b.clicked.connect(self._save_trees); r3.addWidget(b)
        b = W.QPushButton("Save maps (PNG)…"); b.clicked.connect(self._save_maps); r3.addWidget(b)
        self.tabs = W.QTabWidget(); root.addWidget(self.tabs, 1)
        self.profile = ProfileView(); self.tabs.addTab(self.profile, "Profile")
        self.orbit = OrbitView(); self.tabs.addTab(self.orbit, "3D")
        self.table = W.QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Tree", "Height (m)", "Crown Ø (m)", "Points", "Top X", "Top Y",
                                              "Singularity", "Stem"])
        self.table.setToolTip("Singularity: 1.0 = crown stays a single round blob all the way down (confident individual);\n"
                              "lower values mean the crown splits into two lobes descending from the top (possibly two "
                              "touching trees under one id) -- an additive diagnostic, not a re-segmentation.\n"
                              "Stem: 1.0 = a thin, sparse column of points reaches from near the ground up through the "
                              "lower canopy, consistent with a real stem return through the crown (rare, sensor-dependent); "
                              "blank/0 is normal -- most sensors never register this.")
        self.tabs.addTab(self.table, "Trees")
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._pick_tree)
        self.status = W.QLabel("Choose a point cloud, then draw a line or polygon on the map.")
        self.status.setStyleSheet("color:#14306e; font-size:13px;"); self.status.setWordWrap(True)
        root.addWidget(self.status)
        self._timer = QtCore.QTimer(self); self._timer.timeout.connect(self._tick); self._timer.start(120)

    # ---- loaded-layer picker -------------------------------------------
    def _refresh_layers(self):
        if not self._list_layers:
            return
        cur = self.layer_combo.currentData()
        self.layer_combo.blockSignals(True)
        self.layer_combo.clear()
        self.layer_combo.addItem("(choose a loaded layer…)", "")
        try:
            items = self._list_layers() or []
        except Exception:                                      # noqa: BLE001
            items = []
        restore = 0
        for i, (label, path) in enumerate(items, 1):
            self.layer_combo.addItem(label, path)
            if path == cur:
                restore = i
        self.layer_combo.setCurrentIndex(restore)
        self.layer_combo.blockSignals(False)
        # auto-pick the current run's own output rather than leaving whatever was open last session: restoring
        # `cur` above only keeps showing it because it's still a loaded layer, not because it's still relevant --
        # after a fresh run the newest "[Tree clouds]" (or "[Normalized elevation]") layer is what the user almost
        # always wants next, so prefer that over an old selection the user hasn't explicitly re-picked this call.
        if items:
            def _tag_rank(label):
                for i, t in enumerate(("Tree clouds", "Normalized elevation", "Ground classified")):
                    if t in label:
                        return i
                return 99
            def _mtime(path):
                try:
                    return Path(path).stat().st_mtime
                except OSError:
                    return 0.0
            best_label, best_path = min(items, key=lambda lp: (_tag_rank(lp[0]), -_mtime(lp[1])))
            if best_path != cur:
                idx = next(i for i, (label, path) in enumerate(items, 1) if path == best_path)
                self.layer_combo.setCurrentIndex(idx)
                self.file_edit.setText(best_path); settings.set("inspect_file", best_path)

    def _layer_chosen(self, idx):
        path = self.layer_combo.itemData(idx)
        if path:
            self.file_edit.setText(path); settings.set("inspect_file", path)

    # ---- 3D view: focus box ---------------------------------------------
    def _toggle_box_mode(self, on):
        self.orbit.set_box_mode(on)
        self.box_btn.setText("Drawing box…" if on else "Draw box to focus")

    def _clear_focus(self):
        self.orbit.clear_focus()
        self.box_btn.setChecked(False)

    # ---- dataset ------------------------------------------------------
    def _browse(self):
        f, _ = W.QFileDialog.getOpenFileName(self, "Point cloud", self.file_edit.text(), "LAS/LAZ (*.las *.laz)")
        if f:
            self.file_edit.setText(f); settings.set("inspect_file", f)

    def _use_last(self):
        info = last_run()
        if not info:
            self.status.setText("No earlier FAST-GC run found. Browse to a LAS/LAZ file."); return
        # the waveform tool writes tree_id/story/stem_ladder_n straight onto the run's own FAST_NORMALIZED.las /
        # FAST_GC.las (no separate tree-cloud file any more -- see treewave_product.py), so FAST_TREEWAVE itself
        # now only holds the CSV/CDM/plot diagnostics; the point cloud someone inspecting trees wants is whichever
        # of the merged outputs below is freshest (it may or may not carry tree_id, depending on whether treewave
        # has run yet -- _refresh_layers()/find_treeclouds() are what actually tell the two apart).
        tree_dir = info.out_dir / "FAST_TREEWAVE"
        cands = (sorted(tree_dir.glob("*.la[sz]"), key=lambda p: -p.stat().st_mtime) +
                sorted(info.merged.glob("*.la[sz]"), key=lambda p: -p.stat().st_mtime) +
                sorted((info.processed / "FAST_GC").glob("*.la[sz]"), key=lambda p: -p.stat().st_mtime))
        if cands:
            self.file_edit.setText(str(cands[0])); settings.set("inspect_file", str(cands[0]))
            self.status.setText(f"Using {cands[0].name} from the last run.")
        else:
            self.status.setText("The last run has no ground-classified point cloud yet.")

    # ---- drawing ------------------------------------------------------
    def mode_key(self):
        return "polygon" if self.mode.currentIndex() == 1 else "line"

    def _start_draw(self):
        if not Path(self.file_edit.text()).is_file():
            self.status.setText("Choose a LAS/LAZ file first."); return
        settings.set("inspect_file", self.file_edit.text())
        if self._draw:
            self._draw(self.mode_key(), float(self.width.value()))
            self.status.setText("Click the points on the map. Right-click (or double-click) to finish.")
        else:
            self.status.setText("Drawing needs the QGIS map; call set_geometry() from code instead.")

    def set_geometry(self, vertices, kind=None):
        """Called with the drawn vertices (in the point cloud's coordinates); extracts and shows them."""
        self._last_geom = (kind or self.mode_key(), [list(map(float, p)) for p in vertices])
        self.extract()

    def set_geometries(self, rings):
        """Several separate polygon rings at once -- e.g. several crowns picked by click/ctrl-click, or caught
        by a drawn line/polygon "Select by Location" against the crowns layer -- rather than one shape drawn
        here. Same "grow whole trees" behaviour as one polygon, just union-ed over every ring: whichever tree(s)
        touch *any* of them come back, each kept as its own id, not merged into one combined region. Kept as a
        separate method (not an overload of set_geometry's own single-ring contract) because the two callers'
        inputs are genuinely different shapes, and collapsing them silently into whichever one the caller meant
        is exactly the kind of ambiguity worth avoiding here."""
        self._last_geom = ("polygons", [[list(map(float, p)) for p in ring] for ring in rings])
        self.extract()

    # ---- extraction -----------------------------------------------------
    def extract(self):
        if self._busy or not self._last_geom:
            return
        f = self.file_edit.text()
        try:
            engine = find_engine(settings.get("engine_path", ""))
        except EngineNotFound as e:
            self.status.setText(str(e)); return
        py = engine_python(engine)
        if not py:
            self.status.setText("The FAST-GC engine's Python was not found."); return
        kind, verts = self._last_geom
        tmp = Path(tempfile.mkdtemp(prefix="fastgc_inspect_"))
        spec = dict(file=f, kind=kind, vertices=verts, width=float(self.width.value()),
                    grow=self.grow.isChecked(), min_height=float(self.minh.value()),
                    grow_from=["auto", "points", "chm", "waveform", "treeclouds"][self.grow_from.currentIndex()],
                    out_npz=str(tmp / "p.npz"), out_json=str(tmp / "p.json"))
        (tmp / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        script = Path(__file__).with_name("inspect_core.py")
        self._busy = True
        self.status.setText("Reading the point cloud under the drawing…")

        def work():
            try:
                # `py` comes from engine_python() (our own venv discovery), `script` is this package's own
                # inspect_core.py (Path(__file__).with_name), and the json path is our own tempfile; no external input.
                r = subprocess.run([py, "-I", str(script), str(tmp / "spec.json")], capture_output=True, text=True,  # nosec B603
                                   env=clean_env(), stdin=subprocess.DEVNULL, **_flags())
                if r.returncode != 0:
                    raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout) else "failed")
                z = np.load(tmp / "p.npz")
                self._q.put(("ok", {k: z[k] for k in z.files}, json.loads((tmp / "p.json").read_text("utf-8"))))
            except Exception as e:                                 # noqa: BLE001
                self._q.put(("err", str(e), None))
        threading.Thread(target=work, daemon=True).start()

    def _tick(self):
        try:
            kind, a, b = self._q.get_nowait()
        except queue.Empty:
            return
        self._busy = False
        if kind == "err":
            self.status.setText("Could not extract: " + a); return
        self.show_result(a, b)

    def show_result(self, data: dict, summary: dict):
        self._data, self._summary = data, summary
        col = colorize(data, self.cmode.currentText())
        for v in (self.profile, self.orbit):
            v.set_data(data, col)
        self.profile.set_meta(summary["trees"], summary["vertices"], summary["kind"])
        self.orbit.vertices = summary["vertices"]; self.orbit.closed = summary["kind"] == "polygon"
        self.orbit.kind = summary["kind"]
        self.orbit.pivot = None; self.orbit.focus_rect = None
        self.orbit.update()
        tr = summary["trees"]
        self.table.setRowCount(len(tr))
        for i, t in enumerate(tr):
            sing = t.get("descending_circle_score", "")
            stem = t.get("stem_evidence", "")
            for j, v in enumerate((t["id"], f"{t['height_m']:.2f}", f"{t['crown_diameter_m']:.2f}", t["points"],
                                   f"{t['top_x']:.2f}", f"{t['top_y']:.2f}",
                                   f"{sing:.2f}" if sing != "" else "",
                                   f"{stem:.2f}" if stem != "" else "")):
                self.table.setItem(i, j, W.QTableWidgetItem(str(v)))
        src = {"chm": "from the CHM", "points": "from the point cloud", "waveform": "with the waveform method", "treeclouds": "from the run's tree clouds", "none": ""}.get(summary.get("grown_from"), "")
        ground = "" if summary["have_ground"] else "  No ground class found: heights are relative to the lowest point."
        self.status.setText(f"{summary['points_in_transect']:,} points in the {summary['kind']}; "
                            f"{len(tr)} tree(s) {src}.{ground}")

    # ---- view options -----------------------------------------------------
    def _recolor(self, *_):
        if self._data is not None:
            col = colorize(self._data, self.cmode.currentText())
            self.profile.set_colors(col); self.orbit.set_colors(col)

    def _pick_tree(self):
        """Click a row in the Trees table: that tree keeps its colour in the profile and 3D view, the rest fades."""
        if self._data is None:
            return
        rows = self.table.selectionModel().selectedRows()
        it = self.table.item(rows[0].row(), 0) if rows else None
        self._data["_sel"] = int(it.text()) if it else 0
        self._recolor()

    def _vex(self, v):
        self.orbit.vexag = float(v); self.orbit.update()

    # ---- export -----------------------------------------------------------
    def _save_trees(self):
        if not self._summary.get("trees"):
            self.status.setText("No trees to save yet."); return
        f, _ = W.QFileDialog.getSaveFileName(self, "Save trees", "trees.csv", "CSV (*.csv)")
        if f:
            with open(f, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(self._summary["trees"][0].keys())); wr.writeheader()
                wr.writerows(self._summary["trees"])
            self.status.setText(f"Saved {f}")

    def _save_maps(self):
        if self._data is None or not self._summary.get("trees"):
            self.status.setText("Extract a region with trees first."); return
        f, _ = W.QFileDialog.getSaveFileName(self, "Save top-view and side-view maps", "trees.png", "PNG (*.png)")
        if not f:
            return
        try:
            from .treemaps import save_maps
            a, b = save_maps(self._data, self._summary["trees"], self._summary["vertices"], self._summary["kind"],
                             f[:-4] if f.lower().endswith(".png") else f)
            self.status.setText(f"Saved {a} and {b}")
        except Exception as e:                                     # noqa: BLE001
            self.status.setText(f"Could not save the maps: {e}")

    def _save_points(self):
        if self._data is None or not self._last_geom:
            self.status.setText("Draw something first."); return
        f, _ = W.QFileDialog.getSaveFileName(self, "Save points", "selection.laz", "LAS/LAZ (*.las *.laz)")
        if not f:
            return
        try:
            engine = find_engine(settings.get("engine_path", "")); py = engine_python(engine)
            kind, verts = self._last_geom
            tmp = Path(tempfile.mkdtemp(prefix="fastgc_inspect_"))
            spec = dict(file=self.file_edit.text(), kind=kind, vertices=verts, width=float(self.width.value()),
                        grow=self.grow.isChecked(), min_height=float(self.minh.value()),
                        grow_from=["auto", "points", "chm", "waveform", "treeclouds"][self.grow_from.currentIndex()], save_las=f,
                        out_npz=str(tmp / "p.npz"), out_json=str(tmp / "p.json"))
            (tmp / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
            # same rationale as the other inspect_core.py invocation above: controlled interpreter, our own script
            # path, our own tempfile.
            r = subprocess.run([py, "-I", str(Path(__file__).with_name("inspect_core.py")), str(tmp / "spec.json")],  # nosec B603
                               capture_output=True, text=True, env=clean_env(), stdin=subprocess.DEVNULL, **_flags())
            self.status.setText(f"Saved {f}" if r.returncode == 0 else "Could not save: " + (r.stderr or "")[-200:])
        except Exception as e:                                       # noqa: BLE001
            self.status.setText(f"Could not save: {e}")
