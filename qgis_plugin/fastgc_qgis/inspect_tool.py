"""Map tool for the Inspect window: draw a line transect or a polygon, like the Measure tool."""
from qgis.core import Qgis, QgsCoordinateTransform, QgsGeometry, QgsPointXY, QgsProject, QgsWkbTypes
from qgis.gui import QgsMapToolEmitPoint, QgsRubberBand
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor


class TransectTool(QgsMapToolEmitPoint):
    """Left click adds a vertex; right click or double click finishes; Esc cancels."""

    def __init__(self, canvas, kind, on_done, on_cancel=None):
        super().__init__(canvas)
        self.canvas, self.kind, self.on_done, self.on_cancel = canvas, kind, on_done, on_cancel
        self.points = []
        geo = Qgis.GeometryType if hasattr(Qgis, "GeometryType") else QgsWkbTypes
        self._gtype = (geo.Polygon if hasattr(geo, "Polygon") else geo.PolygonGeometry) if kind == "polygon" \
            else (geo.Line if hasattr(geo, "Line") else geo.LineGeometry)
        self.band = QgsRubberBand(canvas, self._gtype)
        self.band.setColor(QColor(255, 200, 0, 200))
        self.band.setFillColor(QColor(255, 200, 0, 50))
        self.band.setWidth(3)

    def canvasPressEvent(self, e):
        if e.button() == Qt.MouseButton.RightButton if hasattr(Qt, "MouseButton") else e.button() == Qt.RightButton:
            self._finish()
            return
        self.points.append(self.toMapCoordinates(e.pos()))
        self.band.addPoint(self.points[-1], True)

    def canvasMoveEvent(self, e):
        if self.points:
            self.band.movePoint(self.toMapCoordinates(e.pos()))

    def canvasDoubleClickEvent(self, e):
        if len(self.points) > 1:
            self.points.pop()                      # the second click of the double click added it twice
        self._finish()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape if hasattr(Qt, "Key") else e.key() == Qt.Key_Escape:
            self.reset()
            if self.on_cancel:
                self.on_cancel()

    def _finish(self):
        need = 3 if self.kind == "polygon" else 2
        pts = list(self.points)
        if len(pts) < need:
            return
        self.points = []            # stop accepting vertices, but leave the finished band on the map so the
        self.on_done(pts)           # user can still see where they drew the transect once this tool is swapped out

    def reset(self):
        self.points = []
        self.band.reset(self._gtype)

    def deactivate(self):
        if self.points:              # drawing was abandoned mid-way (never finished): clear the stray partial band
            self.reset()
        super().deactivate()         # a successfully finished band is left in place for the caller to keep/clear


def _point_cloud_layer_for(source_path):
    return next((lyr for lyr in QgsProject.instance().mapLayers().values()
                 if getattr(lyr, "source", None) and str(source_path) in lyr.source()), None)


def to_dataset_crs(points, canvas, source_path):
    """Map-canvas coordinates -> coordinates of the point cloud (when QGIS knows the cloud's CRS)."""
    return from_crs_to_dataset(points, canvas.mapSettings().destinationCrs(), source_path)


def from_crs_to_dataset(points, src_crs, source_path):
    """Coordinates already in ``src_crs`` -> coordinates of the point cloud dataset. ``to_dataset_crs`` is this
    for the one case the map canvas's own CRS is the source (a drawn transect); a vector layer's own feature
    geometry (e.g. a crown polygon) is in *that layer's* CRS instead, which need not match the canvas at all,
    so clicking a crown needs this version with the crowns layer's CRS passed in directly, not the canvas's."""
    layer = _point_cloud_layer_for(source_path)
    if layer is not None and layer.crs().isValid() and src_crs.isValid() and layer.crs() != src_crs:
        tr = QgsCoordinateTransform(src_crs, layer.crs(), QgsProject.instance())
        return [tr.transform(QgsPointXY(p)) for p in points]
    return list(points)
