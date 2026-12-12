import os
import re
from pathlib import Path

from qgis.core import (Qgis, QgsApplication, QgsContrastEnhancement, QgsMessageLog,
                       QgsSimpleFillSymbolLayer, QgsSingleBandGrayRenderer,
                       QgsSingleSymbolRenderer, QgsSymbol, QgsTask, QgsPointCloudLayer, QgsProject,
                       QgsRasterLayer, QgsVectorLayer, QgsWkbTypes)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor, QIcon
from qgis.PyQt.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QMessageBox, QPushButton,
                                 QTextBrowser, QVBoxLayout)
try:                                    # Qt6 (QGIS 4) moved QAction to QtGui
    from qgis.PyQt.QtGui import QAction
except ImportError:                     # Qt5 (QGIS 3)
    from qgis.PyQt.QtWidgets import QAction

from .fastgc_gis import settings
from .fastgc_gis.environment import EngineNotFound, engine_version, ensure_engine, find_engine
from .fastgc_gis.qt import enum as _qt_enum
from .provider import FastGCProvider

MENU = "&FAST-GC"


def _crowns_layer_fields(layer):
    try:
        return [f.name() for f in layer.fields()]
    except Exception:                                      # noqa: BLE001  not a vector layer / no fields yet
        return []


def _is_crowns_layer(layer):
    geo = Qgis.GeometryType if hasattr(Qgis, "GeometryType") else QgsWkbTypes
    polygon = geo.Polygon if hasattr(geo, "Polygon") else geo.PolygonGeometry
    return (isinstance(layer, QgsVectorLayer) and "tree_id" in _crowns_layer_fields(layer)
            and layer.geometryType() == polygon)


def _feature_outer_ring(geom):
    """The feature's own exterior ring as a plain list of QgsPointXY -- crowns.shp holds one simple, single-part
    polygon per tree (no holes, no multi-part), but this is read defensively rather than assuming that always
    holds (a user's own edited copy of the layer, or a future crowns output with holes, should degrade to
    "first part's exterior ring" rather than crash)."""
    if geom is None:
        return []
    if geom.isMultipart():
        polys = geom.asMultiPolygon()
        return polys[0][0] if polys and polys[0] else []
    poly = geom.asPolygon()
    return poly[0] if poly else []


def _style_crowns_layer(layer):
    """Default on-load look for the per-tree crown polygons: a red outline with no fill, so whatever is
    underneath (the grey CHM) shows straight through -- matches the original request ("default outline of
    red boundary and grey chm") rather than QGIS's own default (a solid random fill)."""
    try:
        symbol = QgsSymbol.defaultSymbol(layer.geometryType())
        fill = QgsSimpleFillSymbolLayer()
        fill.setColor(QColor(0, 0, 0, 0))          # transparent fill -- the CHM underneath shows through
        fill.setBrushStyle(_qt_enum(Qt, "BrushStyle", "NoBrush"))
        fill.setStrokeColor(QColor(255, 0, 0))     # red boundary
        fill.setStrokeWidth(0.6)
        symbol.changeSymbolLayer(0, fill)
        layer.setRenderer(QgsSingleSymbolRenderer(symbol))
        layer.triggerRepaint()
    except Exception:                              # noqa: BLE001  styling is cosmetic, never fail the load over it
        QgsMessageLog.logMessage("Could not style the crowns layer", "FAST-GC", _qt_enum(Qgis, "MessageLevel", "Warning"))


def _style_chm_layer(layer):
    """Default on-load look for the canopy depth model: plain greyscale, stretched to the raster's own min/max,
    rather than QGIS's default colour ramp -- matches the original request ("grey chm"). Band 1 of cdm.py's
    output is ``canopy_top`` (what a plain CHM gives), so stretching band 1 is exactly a CHM-style render even
    though the file underneath also carries the canopy_depth/clear_base bands alongside it."""
    try:
        provider = layer.dataProvider()
        band = 1
        renderer = QgsSingleBandGrayRenderer(provider, band)
        ce = QgsContrastEnhancement(provider.dataType(band))
        stats = provider.bandStatistics(band)      # default stats flags already include min/max
        if stats.minimumValue is not None and stats.maximumValue is not None:
            ce.setMinimumValue(stats.minimumValue)
            ce.setMaximumValue(stats.maximumValue)
            ce.setContrastEnhancementAlgorithm(_qt_enum(QgsContrastEnhancement, "ContrastEnhancementAlgorithm", "StretchToMinimumMaximum"))
            renderer.setContrastEnhancement(ce)
        layer.setRenderer(renderer)
        layer.triggerRepaint()
    except Exception:                               # noqa: BLE001  styling is cosmetic, never fail the load over it
        QgsMessageLog.logMessage("Could not style the CHM layer", "FAST-GC", _qt_enum(Qgis, "MessageLevel", "Warning"))


class FastGCPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.actions = []
        self._dialog = None
        self._engine_task = None
        self.toolbar = None
        self._inspect = None
        self._tool = None
        self._prev_tool = None
        self._band = None          # the last finished transect/polygon rubber band, kept visible on the 2D map

    # Processing registration (also used by qgis_process / headless)
    def initProcessing(self):
        self.provider = FastGCProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

    # One distinct icon and one short (toolbar-width) label per task -- before this, every task button on the
    # toolbar shared the same "Ground" icon and the tooltip text was the only way to tell them apart.
    _TASK_ICON = {"ground": "icon", "gis": "gis", "terrain": "terrain", "structure": "structure",
                  "treewave": "treewave", "trees": "trees"}
    _TASK_SHORT = {"ground": "Ground", "gis": "FAST-GIS", "terrain": "Terrain", "structure": "Structure",
                   "treewave": "Tree seg.", "trees": "ITD"}

    def initGui(self):
        self.initProcessing()
        inspect_icon = QIcon(str(Path(__file__).with_name("inspect.png")))
        help_icon = QIcon(str(Path(__file__).with_name("help.png")))
        from .fastgc_gis.helptext import task_prereq
        from .fastgc_gis.schema import TASKS
        task_label = {t.id: t.label for t in TASKS}
        task_label["ground"] = "FAST-GC"   # the main/first tool keeps its original, more prominent menu text
        # One menu entry (and toolbar icon, below) per FAST-GC task -- not just "Ground classification" -- so
        # every algorithm the Processing Toolbox already offers (terrain/hydrology, forest structure, tree
        # segmentation, individual tree detection, FAST-GIS) is also one click away here, the same as "Ground"
        # always was. Each opens the same schema-driven dialog, pre-set to that task via FastGCDialog(task_id=...).
        task_ids = ["ground", "gis", "terrain", "structure", "treewave", "trees"]
        self._task_actions = {}
        for tid in task_ids:
            icon = QIcon(str(Path(__file__).with_name(self._TASK_ICON[tid] + ".png")))
            a = QAction(icon, task_label[tid] + "…", self.iface.mainWindow())
            a.setIconText(self._TASK_SHORT[tid])                       # short label under the toolbar icon
            a.setToolTip(f"<b>{task_label[tid]}</b><br>{task_prereq(tid)}")  # quick prerequisite, on hover
            a.triggered.connect(lambda checked=False, t=tid: self.open_dialog(t))
            self.iface.addPluginToMenu(MENU, a)
            self.actions.append(a)
            self._task_actions[tid] = a
        self._inspect_action = None
        for text, slot in (("Inspect point cloud…", self.open_inspect),
                           ("Inspect selected crown(s)…", self.inspect_selected_crowns),
                           ("Set engine executable…", self.set_engine),
                           ("Help (quick guide)", self.open_quick_guide),
                           ("Install / update engine", self.install_engine),
                           ("Engine status", self.engine_status)):
            icon = (inspect_icon if slot == self.open_inspect else
                    help_icon if slot == self.open_quick_guide else QIcon())
            a = QAction(icon, text, self.iface.mainWindow())
            a.triggered.connect(slot)
            self.iface.addPluginToMenu(MENU, a)
            self.actions.append(a)
            if slot == self.open_inspect:
                self._inspect_action = a
            elif slot == self.open_quick_guide:
                a.setIconText("Help")
                a.setToolTip("Quick guide: what each tool does and needs, in one screen.")
                self._help_action = a
        # FAST-GC toolbar: a quick-access icon for every task dialog, Inspect (profile / 3D), and a Help icon
        # with an on-screen quick guide to every tool -- previously only "Ground" and "Inspect" were here, with
        # no way to tell tools apart beyond text, and the rest were reachable only through Processing > Toolbox.
        self.toolbar = self.iface.addToolBar("FAST-GC")
        self.toolbar.setObjectName("FASTGCToolbar")
        # "ToolButtonTextUnderIcon" moved under a scoped "ToolButtonStyle" enum in Qt6 (QGIS 4); _qt_enum()
        # tries the Qt6-scoped lookup first and falls back to the flat Qt5 attribute, same as the rest of the
        # codebase's Qt5/Qt6 compatibility shim (see fastgc_gis/qt.py).
        self.toolbar.setToolButtonStyle(_qt_enum(Qt, "ToolButtonStyle", "ToolButtonTextUnderIcon"))
        for tid in task_ids:
            self.toolbar.addAction(self._task_actions[tid])
        self.toolbar.addAction(self._inspect_action)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self._help_action)
        # Set the engine up in the background as soon as the plugin is installed/enabled (once per failure).
        from qgis.PyQt.QtCore import QTimer
        QTimer.singleShot(3000, lambda: self.install_engine(auto=True))

    def unload(self):
        for a in self.actions:
            self.iface.removePluginMenu(MENU, a)
        if getattr(self, "toolbar", None) is not None:
            self.iface.mainWindow().removeToolBar(self.toolbar)
            self.toolbar.deleteLater()
            self.toolbar = None
        self.actions = []
        if self.provider:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None

    # --- engine set-up: runs as a QGIS background task (visible in the task manager, never blocks the UI) ---
    def install_engine(self, checked=False, auto=False):
        if self._engine_task is not None:
            return
        if auto and settings.get("autoinstall_failed", ""):
            return                                     # tried before and failed: only on explicit request
        try:
            find_engine(settings.get("engine_path", ""))
            if not auto:
                self.engine_status()
            return
        except EngineNotFound:
            pass
        bar = self.iface.messageBar()
        bar.pushMessage("FAST-GC", "Setting up the FAST-GC engine in the background (first time only, a few minutes). "
                        "Progress is shown in the task manager at the bottom right.", level=_qt_enum(Qgis, "MessageLevel", "Info"), duration=8)

        def job(task):
            ensure_engine(on_line=lambda s: QgsMessageLog.logMessage(s, "FAST-GC", _qt_enum(Qgis, "MessageLevel", "Info")),
                          on_progress=task.setProgress)
            return True

        def done(exception, result=None):
            self._engine_task = None
            if exception is None and result:
                settings.set("autoinstall_failed", "")
                bar.pushMessage("FAST-GC", "The FAST-GC engine is ready.", level=_qt_enum(Qgis, "MessageLevel", "Success"), duration=8)
            else:
                settings.set("autoinstall_failed", "1")
                msg = str(exception) if exception else "unknown error"
                QgsMessageLog.logMessage(msg, "FAST-GC", _qt_enum(Qgis, "MessageLevel", "Critical"))
                bar.pushMessage("FAST-GC", "Engine set-up failed: " + msg.splitlines()[0][:200] +
                                "  (details: Log Messages > FAST-GC; retry from the FAST-GC menu)",
                                level=_qt_enum(Qgis, "MessageLevel", "Warning"), duration=0)

        self._engine_task = QgsTask.fromFunction("FAST-GC: installing the engine", job, on_finished=done)
        QgsApplication.taskManager().addTask(self._engine_task)

    # --- actions ---
    def open_quick_guide(self):
        """One on-screen page covering every tool in a line or two: what it does and what it needs before you
        can run it -- for someone who already knows the FAST-GC paper's concepts but wants the concrete
        prerequisites of each tool (and which previous tool's output it attaches to) before opening it. Each
        row has a button that opens that tool's own dialog directly."""
        from .fastgc_gis.helptext import book_url, quick_guide_html
        from .fastgc_gis.schema import TASKS
        dlg = QDialog(self.iface.mainWindow())
        dlg.setWindowTitle("FAST-GC quick guide")
        dlg.resize(780, 640)
        lay = QVBoxLayout(dlg)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(quick_guide_html())
        lay.addWidget(browser, 1)
        row = QHBoxLayout()
        lay.addLayout(row)
        row.addWidget(QPushButton("Open:"))
        for t in TASKS:
            b = QPushButton(self._TASK_SHORT.get(t.id, t.label))
            b.setToolTip(t.label)
            b.clicked.connect(lambda checked=False, tid=t.id: (dlg.close(), self.open_dialog(tid)))
            row.addWidget(b)
        row.addStretch(1)
        doc_btn = QPushButton("FAST-GC documentation")
        doc_btn.clicked.connect(lambda: __import__("webbrowser").open(book_url()))
        row.addWidget(doc_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.close)
        row.addWidget(close_btn)
        self._quick_guide = dlg          # keep a reference so it isn't garbage-collected while shown
        dlg.show()
        dlg.raise_()

    def open_dialog(self, task_id="ground"):
        from .fastgc_gis.dialog import FastGCDialog
        from .fastgc_gis.schema import task_by_id
        task = task_by_id(task_id)
        run_path = self._detect_current_run() if getattr(task, "linked", False) else ""
        self._dialog = FastGCDialog(task_id=task_id, run_path=run_path or "",
                                    on_outputs=self._load, parent=self.iface.mainWindow())
        self._dialog.show()

    # --- auto-link: find which FAST-GC run the project is actually looking at right now ------------------
    def _layer_run(self, layer):
        """The FAST-GC run a single layer's file belongs to, or None -- walks up from the layer's own file
        (a raster, point cloud or vector living anywhere inside a ``<SENSOR>_tiles`` workspace, at any depth:
        directly under ``Merged_<SENSOR>``, under a per-tile subfolder of ``Processed_<SENSOR>``, etc.) until
        ``resolve_run`` recognises a ``<SENSOR>_tiles`` workspace or one of its Processed_/Merged_ folders."""
        from .fastgc_gis.runs import resolve_run
        try:
            src = layer.source().split("|")[0]
        except Exception:                                    # noqa: BLE001  not a file-backed layer
            return None
        src = re.sub(r"^pdal://", "", src)
        if not src or not os.path.exists(src):
            return None
        p = Path(src)
        for cand in (p, *p.parents):
            info = resolve_run(cand)
            if info is not None:
                return info
        return None

    def _detect_current_run(self):
        """Best guess at "the run to link this task to": the run behind the active layer if it belongs to one,
        otherwise the most recently modified run behind any FAST-GC layer already in the project. This is what
        lets a downstream, 'linked' task (terrain/hydrology, forest structure, tree segmentation, individual
        tree detection) wired from the toolbar or menu pick up the DEM/normalised cloud of the run the user is
        actually looking at -- rather than whichever run happened to finish most recently in this QGIS session,
        which is all the plain "Previous run" default (``last_run()``) can offer. Returns a workspace path
        string, or "" to fall back to that plain default."""
        active = self.iface.activeLayer()
        if active is not None:
            info = self._layer_run(active)
            if info is not None:
                return str(info.workspace)
        best = None
        for layer in QgsProject.instance().mapLayers().values():
            info = self._layer_run(layer)
            if info is None:
                continue
            try:
                mtime = (info.workspace / "tile_manifest.json").stat().st_mtime
            except OSError:
                mtime = 0
            if best is None or mtime > best[0]:
                best = (mtime, info)
        return str(best[1].workspace) if best else ""

    # --- Inspect: draw a transect or polygon on the map, view profile + 3D, grow whole trees ---
    def open_inspect(self):
        try:
            from .fastgc_gis.inspect_view import InspectDialog
        except ImportError as e:
            # inspect_view.py renders the live 3D/profile preview itself (point colouring, image buffers) in
            # this HOST process -- unlike every other FAST-GC feature, it does not hand that off to the engine's
            # own venv -- so it needs numpy inside QGIS's own Python. That is true on effectively every real QGIS
            # install (QGIS itself depends on numpy), but a stripped-down/headless one may lack it: fail with a
            # clear, actionable message instead of a raw traceback dialog.
            QMessageBox.critical(self.iface.mainWindow(), "FAST-GC",
                                 "The Inspect tool needs numpy in QGIS's own Python environment and it isn't "
                                 f"available here ({e}).\n\nInstall it with the OSGeo4W shell / QGIS's own Python, "
                                 "e.g.:\n  python -m pip install numpy\n\nEvery other FAST-GC tool runs the "
                                 "engine in its own separate environment and is unaffected.")
            return
        if self._inspect is None:
            self._inspect = InspectDialog(parent=self.iface.mainWindow(), draw_callback=self._draw,
                                          stop_callback=self._stop_draw, add_to_map=self._show_cloud,
                                          list_layers=self._list_point_cloud_layers)
        else:
            self._inspect._refresh_layers()
        self._inspect.show()
        self._inspect.raise_()

    # --- Inspect: jump straight from a selected crown (or several) to that tree's own point cloud, instead of
    # drawing a polygon by hand over it. Reuses the exact same "grow whole trees from the run's tree clouds"
    # extraction as the hand-drawn path -- a crown's own polygon is itself inside the real tree's footprint, so
    # feeding it back in with growing turned on pulls up the whole tree, not just the points under the crown
    # outline. Selecting the crown(s) first is ordinary QGIS: click, ctrl/shift-click for several, or a rubber-
    # band / "Select by Location" against a drawn line or polygon -- nothing plugin-specific about picking them,
    # only about what happens once they're picked.
    def inspect_selected_crowns(self):
        layer = self.iface.activeLayer()
        if not _is_crowns_layer(layer):
            layer = next((lyr for lyr in QgsProject.instance().mapLayers().values() if _is_crowns_layer(lyr)), None)
        if layer is None:
            QMessageBox.information(self.iface.mainWindow(), "FAST-GC",
                                    "Load a run's *_crowns.shp and select it in the Layers panel first.")
            return
        feats = list(layer.selectedFeatures())
        if not feats:
            QMessageBox.information(self.iface.mainWindow(), "FAST-GC",
                                    "Select one or more crowns first -- click, ctrl/shift-click for several, "
                                    "or Select by Location with a drawn line or polygon -- then try again.")
            return
        if self._inspect is None:
            self.open_inspect()
        dlg = self._inspect
        if not Path(dlg.file_edit.text()).is_file():
            QMessageBox.information(self.iface.mainWindow(), "FAST-GC",
                                    "Choose this run's point cloud in the Inspect window first (the one these "
                                    "crowns came from), then select crown(s) and try again.")
            dlg.show(); dlg.raise_()
            return
        from .inspect_tool import from_crs_to_dataset
        rings = [r for r in (_feature_outer_ring(f.geometry()) for f in feats) if len(r) >= 3]
        if not rings:
            QMessageBox.information(self.iface.mainWindow(), "FAST-GC",
                                    "The selected feature(s) have no usable polygon.")
            return
        rings = [[(p.x(), p.y()) for p in from_crs_to_dataset(ring, layer.crs(), dlg.file_edit.text())]
                for ring in rings]
        dlg.show(); dlg.raise_()
        if len(rings) == 1:
            dlg.set_geometry(rings[0], kind="polygon")
        else:
            dlg.set_geometries(rings)

    def _list_point_cloud_layers(self):
        """Point-cloud layers already loaded in the QGIS Layers panel, labelled by what they likely are (ground /
        normalized / tree clouds, in either the normalized-elevation or actual-elevation product) so the Inspect
        dialog can offer a dropdown instead of making the user browse for the file again."""
        import re
        out = []
        for layer in QgsProject.instance().mapLayers().values():
            if not isinstance(layer, QgsPointCloudLayer):
                continue
            src = layer.source()
            path = re.sub(r"\?.*$", "", src)                 # pdal/copc URIs can carry query-string options
            # the waveform tool writes tree_id straight onto FAST_NORMALIZED.las / FAST_GC.las (no separate
            # tree-cloud file any more), so a layer carrying that attribute is a tree cloud whichever of those
            # two products it actually is -- check the layer's own attributes first, fall back to the filename
            # for anything from before this attribute existed or that genuinely has neither.
            has_trees = False
            try:
                has_trees = any(a.name() == "tree_id" for a in layer.attributes().attributes())
            except Exception:  # nosec B110 -- never let a provider quirk break the dropdown
                pass
            if has_trees or "FAST_TREEWAVE" in path.upper() or "FAST_TREECLOUDS" in path.upper():
                tag = "Tree clouds"
            elif "FAST_NORMALIZED" in path.upper():
                tag = "Normalized elevation"
            elif "FAST_GC" in path.upper():
                tag = "Ground classified (actual elevation)"
            else:
                tag = "Point cloud"
            out.append((f"[{tag}] {layer.name()}", path))
        out.sort(key=lambda t: t[0])
        return out

    def _show_cloud(self, path):
        if path and Path(path).is_file():
            layer = QgsPointCloudLayer(path, Path(path).stem, "pdal")
            if layer.isValid():
                QgsProject.instance().addMapLayer(layer)
                self.iface.mapCanvas().setExtent(layer.extent())
                self.iface.mapCanvas().refresh()

    def _draw(self, kind, width):
        from .inspect_tool import TransectTool
        canvas = self.iface.mapCanvas()
        if self._band is not None:
            self._band.reset()               # clear the previously drawn transect before starting a new one
            self._band = None
        self._prev_tool = canvas.mapTool()
        self._tool = TransectTool(canvas, kind, self._drawn, on_cancel=self._stop_draw)
        canvas.setMapTool(self._tool)

    def _drawn(self, pts):
        from .inspect_tool import to_dataset_crs
        canvas = self.iface.mapCanvas()
        dlg = self._inspect
        verts = [(p.x(), p.y()) for p in to_dataset_crs(pts, canvas, dlg.file_edit.text())]
        self._band = self._tool.band if self._tool is not None else None  # keep it visible on the 2D map
        self._stop_draw()
        dlg.show(); dlg.raise_()
        dlg.set_geometry(verts)

    def _stop_draw(self):
        canvas = self.iface.mapCanvas()
        if self._tool is not None and canvas.mapTool() is self._tool and self._prev_tool is not None:
            canvas.setMapTool(self._prev_tool)
        self._tool = None

    def _load(self, outs, out_dir):
        project = QgsProject.instance()
        group = project.layerTreeRoot().insertGroup(0, "FAST-GC " + Path(out_dir).name)
        for o in outs[:60]:
            if o.kind == "raster":
                layer = QgsRasterLayer(o.path, o.name)
            elif o.kind == "vector":
                layer = QgsVectorLayer(o.path, o.name, "ogr")
            else:
                layer = QgsPointCloudLayer(o.path, o.name, "pdal")
            if layer.isValid():
                if o.product == "FAST_CROWNS" or _is_crowns_layer(layer):
                    _style_crowns_layer(layer)
                elif o.product == "FAST_CDM":
                    _style_chm_layer(layer)
                project.addMapLayer(layer, False)     # False: don't add to the root; put it in the group
                group.addLayer(layer)

    def set_engine(self):
        f, _ = QFileDialog.getOpenFileName(self.iface.mainWindow(), "Select the fastgc executable")
        if f:
            if engine_version(f):
                settings.set("engine_path", f)
                QMessageBox.information(self.iface.mainWindow(), "FAST-GC", f"FAST-GC {engine_version(f)} selected.")
            else:
                QMessageBox.warning(self.iface.mainWindow(), "FAST-GC", "That file does not run as 'fastgc --version'.")

    def engine_status(self):
        try:
            exe = find_engine(settings.get("engine_path", ""))
            QMessageBox.information(self.iface.mainWindow(), "FAST-GC", f"FAST-GC {engine_version(exe)}\n{exe}")
        except EngineNotFound as e:
            QMessageBox.warning(self.iface.mainWindow(), "FAST-GC", str(e))
