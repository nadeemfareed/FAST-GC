"""Shared Qt dialog used by both the QGIS and CloudCompare front ends.

The form is generated from ``schema``; running, progress, cancel, engine install
and output discovery use the same core code as the QGIS Processing algorithms.
"""
import os
import queue
import re
import time
import threading
from typing import Callable, Dict, List, Optional

from . import CITATION, settings
from .command import display_command
from .helptext import book_url, help_html, open_help
from .runner import parse_done
from .environment import EngineNotFound, find_engine, engine_version, install_engine
from .outputs import ProductOutput
from .state import PRODUCT_DEPS, Assessment
from .pipeline import StageResult, assess_task, expand_sites, plan, resolve_task_run, run_batch
from .runs import last_run, resolve_run
from .qt import QtCore, QtWidgets, enum, exec_modal
from .runner import Runner
from .schema import (PRODUCT_PARAMS, RASTER_PRODUCTS, SENSORS, TASKS, SECTION_NOTES, SENSOR_DEFAULTS, TILE_NOTE_GENERAL, TILE_NOTE_LOWRES, TILE_NOTES, Param, Task,
                     params_for_task, task_by_id)

W = QtWidgets
_DEFAULT = "(default)"


class _ParamWidget:
    """One schema parameter <-> one Qt widget."""

    def __init__(self, p: Param):
        self.p = p
        k = p.kind
        if k == "bool":
            self.w = W.QCheckBox(); self.w.setChecked(bool(p.default))
        elif k == "choice":
            self.w = W.QComboBox()
            if p.default is None:
                self.w.addItem(_DEFAULT)
            self.w.addItems(list(p.choices))
            if p.default is not None:
                self.w.setCurrentText(str(p.default))
        elif k == "tristate":
            self.w = W.QComboBox(); self.w.addItems([_DEFAULT, "on", "off"])
        elif k == "multichoice":
            self.w = W.QScrollArea(); self.w.setWidgetResizable(True)
            inner = W.QWidget(); grid = W.QGridLayout(inner)
            self.boxes = {}
            for i, c in enumerate(p.choices):
                cb = W.QCheckBox(c); cb.setChecked(c in (p.default or ()))
                self.boxes[c] = cb; grid.addWidget(cb, i // 2, i % 2)
            self.w.setWidget(inner); self.w.setFixedHeight(min(190, 36 + 30 * ((len(p.choices) + 1) // 2)))
        elif k == "file":
            self.w = W.QWidget(); lay = W.QHBoxLayout(self.w); lay.setContentsMargins(0, 0, 0, 0)
            self.edit = W.QLineEdit(); lay.addWidget(self.edit)
            b = W.QPushButton("Browse…"); lay.addWidget(b)
            b.clicked.connect(self._browse)
        else:
            self.w = W.QLineEdit()
            self.w.setPlaceholderText("default" if p.default is None else str(p.default))
            if p.default is not None:
                self.w.setText(str(p.default))
        if p.help:
            self.w.setToolTip(p.help)

    def _browse(self):
        f, _ = W.QFileDialog.getOpenFileName(
            self.w, self.p.label, self.edit.text(),
            "Plot files (*.shp *.gpkg *.geojson *.json *.kml *.kmz *.csv);;All files (*)")
        if f:
            self.edit.setText(f)

    def get(self):
        k = self.p.kind
        if k == "file":
            return self.edit.text().strip() or None
        if k == "bool":
            return self.w.isChecked()
        if k == "choice":
            t = self.w.currentText(); return None if t == _DEFAULT else t
        if k == "tristate":
            t = self.w.currentText(); return None if t == _DEFAULT else t
        if k == "multichoice":
            return [c for c, cb in self.boxes.items() if cb.isChecked()]
        t = self.w.text().strip()
        return t or None

    def set(self, v):
        k = self.p.kind
        if k == "file":
            self.edit.setText("" if v is None else str(v))
        elif k == "bool":
            self.w.setChecked(bool(v))
        elif k in ("choice", "tristate"):
            self.w.setCurrentText(_DEFAULT if v is None else str(v))
        elif k == "multichoice":
            for c, cb in self.boxes.items():
                cb.setChecked(c in (v or []))
        else:
            self.w.setText("" if v is None else str(v))


class FastGCDialog(W.QDialog):
    """``on_outputs(list[ProductOutput], out_dir)`` is called after a successful run."""

    def __init__(self, task_id="ground", in_path="", out_dir="", sensor="ALS",
                 fixed_input_label: Optional[str] = None,
                 run_path: str = "",
                 on_outputs: Optional[Callable[[List[ProductOutput], str], None]] = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("FAST-GC")
        self._fit_to_screen()
        self._on_outputs = on_outputs
        self._fixed = fixed_input_label
        self._runner = Runner()
        self._q: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._widgets: Dict[str, _ParamWidget] = {}
        self._advanced: List = []
        self._task = task_by_id(task_id)
        self._init_sensor = sensor

        root = W.QVBoxLayout(self)
        # everything above the progress bar scrolls; progress, engine row and the Run button stay visible
        body = W.QWidget(); bl = W.QVBoxLayout(body); bl.setContentsMargins(0, 0, 4, 0)
        top = W.QFormLayout(); bl.addLayout(top)
        self.task_box = W.QComboBox()
        tasks = TASKS if task_id in [t.id for t in TASKS] else [self._task]      # CloudCompare: one fixed tool
        for t in tasks:
            self.task_box.addItem(t.label, t.id)
        self.task_box.setCurrentIndex([t.id for t in tasks].index(task_id))
        self.task_box.currentIndexChanged.connect(self._task_changed)
        top.addRow("Task", self.task_box)
        if len(tasks) == 1:
            self.task_box.setVisible(False); top.labelForField(self.task_box).setVisible(False)
        self.desc = W.QLabel(); self.desc.setWordWrap(True); self.desc.setStyleSheet("color:#14306e; font-size:13px;"); top.addRow("", self.desc)

        self.in_edit = W.QLineEdit(in_path)
        self._in_row = W.QWidget(); row = W.QHBoxLayout(self._in_row); row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.in_edit)
        if fixed_input_label:
            self.in_edit.setReadOnly(True); self.in_edit.setText(fixed_input_label)
        else:
            for txt, fn in (("File…", self._pick_file), ("Folder…", self._pick_dir)):
                b = W.QPushButton(txt); b.clicked.connect(fn); row.addWidget(b)
        self._in_label = W.QLabel("Input (LAS/LAZ file or folder)")
        top.addRow(self._in_label, self._in_row)
        self._real_input = in_path

        self.out_edit = W.QLineEdit(out_dir)
        self._out_row = W.QWidget(); orow = W.QHBoxLayout(self._out_row); orow.setContentsMargins(0, 0, 0, 0)
        orow.addWidget(self.out_edit)
        ob = W.QPushButton("Browse…"); ob.clicked.connect(self._pick_out); orow.addWidget(ob)
        self._out_label = W.QLabel("Output folder")
        top.addRow(self._out_label, self._out_row)

        # ``run_path``, when the caller supplies one (the toolbar/menu actions pass the run that the FAST-GC
        # layer(s) actually visible in the project right now belong to), wins over the simple "last run in this
        # QGIS session" memory -- so opening e.g. "Terrain and hydrology" while looking at an older or someone
        # else's DEM links to THAT run, not whichever one happened to finish most recently.
        lr = last_run()
        self.run_edit = W.QLineEdit(run_path or (str(lr.workspace) if lr else ""))
        self.run_edit.setPlaceholderText("empty = latest ground-classification run")
        self._run_row = W.QWidget(); rrow = W.QHBoxLayout(self._run_row); rrow.setContentsMargins(0, 0, 0, 0)
        rrow.addWidget(self.run_edit)
        rb = W.QPushButton("Browse…"); rb.clicked.connect(self._pick_run); rrow.addWidget(rb)
        lb = W.QPushButton("Latest"); lb.clicked.connect(self._use_latest); rrow.addWidget(lb)
        self._run_label = W.QLabel("Previous run")
        top.addRow(self._run_label, self._run_row)

        self.tabs = W.QTabWidget(); bl.addWidget(self.tabs, 1)
        bar = W.QHBoxLayout(); bl.addLayout(bar)
        self.adv_cb = W.QCheckBox("Show advanced options"); self.adv_cb.toggled.connect(self._toggle_adv)
        bar.addWidget(self.adv_cb); bar.addStretch(1)
        self.extra = W.QLineEdit(); self.extra.setPlaceholderText("extra fastgc arguments, e.g. --tpi_radius 4")
        bl.addWidget(self.extra)

        self.preview = W.QPlainTextEdit(); self.preview.setReadOnly(True); self.preview.setMaximumHeight(58)
        self.preview.setPlaceholderText("The fastgc command(s) that will run appear here")
        bl.addWidget(self.preview)
        # console: shows the steps and which product has finished
        self.log = W.QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(5000)
        self.log.setPlaceholderText("Console: steps and finished products appear here")
        bl.addWidget(self.log, 1)
        self.tabs.setMinimumHeight(220); self.log.setMinimumHeight(110)
        scroll = W.QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(body)
        scroll.setFrameShape(W.QFrame.NoFrame) if hasattr(W.QFrame, "NoFrame") else None
        root.addWidget(scroll, 1)
        # progress bar at the bottom: current product + percentage
        self.progress = W.QProgressBar(); self.progress.setRange(0, 100); self.progress.setValue(0)
        self.progress.setTextVisible(True); self.progress.setFormat("Ready"); self.progress.setMinimumHeight(24)
        self.progress.setStyleSheet(
            "QProgressBar{border:1px solid #888;border-radius:4px;text-align:center;background:#eee;color:#111;}"
            "QProgressBar::chunk{background-color:#3cb043;border-radius:3px;}")
        root.addWidget(self.progress)

        eng = W.QHBoxLayout(); root.addLayout(eng)
        self.eng_label = W.QLabel(); eng.addWidget(self.eng_label, 1)
        self.eng_btn = W.QPushButton("Install engine"); self.eng_btn.clicked.connect(self._install)
        eng.addWidget(self.eng_btn)
        btns = W.QHBoxLayout(); root.addLayout(btns); btns.addStretch(1)
        self.run_btn = W.QPushButton("Run"); self.run_btn.clicked.connect(self._run)
        self.cancel_btn = W.QPushButton("Cancel"); self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._runner.cancel)
        self.close_btn = W.QPushButton("Close"); self.close_btn.clicked.connect(self.close)
        self.help_btn = W.QPushButton("Help"); self.help_btn.clicked.connect(self.show_help)
        for b in (self.help_btn, self.run_btn, self.cancel_btn, self.close_btn):
            btns.addWidget(b)
        cite = W.QLabel("Please cite: " + CITATION); cite.setWordWrap(True)
        cite.setStyleSheet("color: gray; font-size: 10px;"); root.addWidget(cite)

        if not os.environ.get("FASTGC_NO_WELCOME") and not settings.get("hide_welcome", ""):
            QtCore.QTimer.singleShot(250, self._welcome)
        self._timer = QtCore.QTimer(self); self._timer.setInterval(100)
        self._timer.timeout.connect(self._drain); self._timer.start()
        self._build_form(keep={})
        self._refresh_engine()

    # ---- form ----------------------------------------------------------
    def _task_changed(self, _i):
        keep = {n: w.get() for n, w in self._widgets.items()}
        self._task = task_by_id(self.task_box.currentData())
        self._build_form(keep)

    def _build_form(self, keep):
        self._task = task_by_id(self.task_box.currentData())
        self.desc.setText(self._task.description)
        self.tabs.clear(); self._widgets.clear(); self._advanced.clear()
        linked = self._task.linked
        for w in (self._in_label, self._in_row, self._out_label, self._out_row):
            w.setVisible(not linked)
        for w in (self._run_label, self._run_row):
            w.setVisible(linked)
        by_section: Dict[str, W.QFormLayout] = {}
        plist = params_for_task(self._task)
        single = len({p.section for p in plist}) < 2 or len(plist) <= 14
        for p in plist:
            key = "Options" if single else p.section
            lay = by_section.get(key)
            if lay is None:
                page = W.QWidget(); lay = W.QFormLayout(page)
                by_section[key] = lay
                self.tabs.addTab(page, key)
                note = SECTION_NOTES.get(p.section)
                if note:
                    nl = W.QLabel(note); nl.setWordWrap(True)
                    nl.setStyleSheet("color:#14306e; font-size:13px;")
                    lay.addRow(nl)
            pw = _ParamWidget(p)
            if p.name in keep:
                pw.set(keep[p.name])
            elif p.name == "sensor_mode":
                pw.set(self._init_sensor)
            self._widgets[p.name] = pw
            label = W.QLabel(p.label)
            lay.addRow(label, pw.w)
            if p.name == "buffer_m":
                self._tile_note = W.QLabel(); self._tile_note.setWordWrap(True)
                self._tile_note.setStyleSheet("color:#14306e; font-size:13px;")
                lay.addRow("", self._tile_note)
            if p.advanced:
                self._advanced += [label, pw.w]
                label.setVisible(self.adv_cb.isChecked()); pw.w.setVisible(self.adv_cb.isChecked())
        self._init_sensor = (self._widgets["sensor_mode"].get() if "sensor_mode" in self._widgets
                             else self._init_sensor)
        if "sensor_mode" in self._widgets:
            self._widgets["sensor_mode"].w.currentIndexChanged.connect(self._refresh_dependent)
        if "products" in self._widgets:
            for cb in self._widgets["products"].boxes.values():
                cb.toggled.connect(self._refresh_dependent)
        self._refresh_dependent()
        self._sync_tabs()

    def _sync_tabs(self):
        """Hide tabs that would be empty (only advanced options) until 'Show advanced options' is ticked."""
        if not hasattr(self.tabs, "setTabVisible"):
            return
        adv = self.adv_cb.isChecked()
        for i in range(self.tabs.count()):
            title = self.tabs.tabText(i)
            plist = [p for p in params_for_task(self._task) if (p.section == title or title == "Options")]
            self.tabs.setTabVisible(i, adv or any(not p.advanced for p in plist))

    def _refresh_dependent(self, *_):
        """Notes per sensor under the tile settings; options of unticked products are greyed out."""
        if getattr(self, "_tile_note", None) is not None and "sensor_mode" in self._widgets:
            sensor = self._widgets["sensor_mode"].get() or ""
            self._tile_note.setText(f"{TILE_NOTES.get(sensor, '')}\n{TILE_NOTE_LOWRES.get(sensor, '')}\n{TILE_NOTE_GENERAL}")
        if "sensor_mode" in self._widgets:
            ts, bf = SENSOR_DEFAULTS.get(self._widgets["sensor_mode"].get() or "", (None, None))
            for n, val in (("tile_size_m", ts), ("buffer_m", bf)):
                if n in self._widgets and val is not None and hasattr(self._widgets[n].w, "setPlaceholderText"):
                    self._widgets[n].w.setPlaceholderText(f"auto: {val:g}")
        if "products" in self._widgets:
            chosen = set(self._widgets["products"].get() or [])
            for prod, names in PRODUCT_PARAMS.items():
                for n in names:
                    if n in self._widgets:
                        self._widgets[n].w.setEnabled(prod in chosen)
            if "grid_res" in self._widgets:
                self._widgets["grid_res"].w.setEnabled(bool(chosen & set(RASTER_PRODUCTS)))

    def _toggle_adv(self, on):
        for w in self._advanced:
            w.setVisible(on)
        self._sync_tabs()

    # ---- values --------------------------------------------------------
    def values(self) -> dict:
        v = {n: w.get() for n, w in self._widgets.items()}
        if self._task.products and not self._task.product_choices:
            v["products"] = list(self._task.products)
        v["run_path"] = self.run_edit.text().strip() or None
        v["in_path"] = self._real_input if self._fixed else self.in_edit.text().strip()
        v["out_dir"] = self.out_edit.text().strip() or None
        v["extra_args"] = self.extra.text().strip() or None
        return v

    def _pick_file(self):
        f, _ = W.QFileDialog.getOpenFileName(self, "Input point cloud", self.in_edit.text(),
                                             "Point clouds (*.las *.laz);;All files (*)")
        if f:
            self.in_edit.setText(f)

    def _pick_dir(self):
        d = W.QFileDialog.getExistingDirectory(self, "Input folder", self.in_edit.text())
        if d:
            self.in_edit.setText(d)

    def _pick_run(self):
        d = W.QFileDialog.getExistingDirectory(self, "Previous run (output folder or <SENSOR>_tiles)", self.run_edit.text())
        if d:
            self.run_edit.setText(d)

    def _use_latest(self):
        lr = last_run()
        self.run_edit.setText(str(lr.workspace) if lr else "")

    def _pick_out(self):
        d = W.QFileDialog.getExistingDirectory(self, "Output folder", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    # ---- engine --------------------------------------------------------
    def _refresh_engine(self):
        try:
            exe = find_engine(settings.get("engine_path", ""))
            self.eng_label.setText(f"Engine: FAST-GC {engine_version(exe)}  ({exe})")
            self.eng_label.setVisible(False); self.eng_btn.setVisible(False)     # installed with the plugin: nothing to show
        except EngineNotFound:
            self.eng_label.setText("The FAST-GC engine is not installed yet (it installs automatically after the plugin "
                                   "is added; if that failed, press the button).")
            self.eng_label.setWordWrap(True)
            self.eng_label.setVisible(True); self.eng_btn.setVisible(True)

    def _install(self):
        if self._thread and self._thread.is_alive():
            return
        self._set_busy(True); self.log.appendPlainText("--- installing FAST-GC engine ---")

        def work():
            try:
                exe = install_engine(lambda s: self._q.put(("line", s)))
                settings.set("engine_path", exe)
                self._q.put(("engine_done", None))
            except Exception as e:  # noqa: BLE001
                self._q.put(("error", str(e)))
        self._thread = threading.Thread(target=work, daemon=True); self._thread.start()

    # ---- run -----------------------------------------------------------
    def _welcome(self):
        """First-launch pop-up: skip it, open the help, or switch it off for good (the Help button always stays)."""
        box = W.QMessageBox(self); box.setWindowTitle("Welcome to FAST-GC")
        box.setIcon(enum(W.QMessageBox, "Icon", "Information"))
        box.setText("<b>Are you a first-time FAST-GC user?</b><br>Please read the quick help: it explains the "
                    "tool, its defaults and its parameters.<br><br>You can open it any time with the "
                    "<b>Help</b> button.")
        cb = W.QCheckBox("Don't show this again"); box.setCheckBox(cb)
        role = enum(W.QMessageBox, "ButtonRole", "AcceptRole")
        open_btn = box.addButton("Open help", role)
        box.addButton("Skip", enum(W.QMessageBox, "ButtonRole", "RejectRole"))
        box.setDefaultButton(open_btn)
        exec_modal(box)
        if cb.isChecked():
            settings.set("hide_welcome", "1")
        if box.clickedButton() is open_btn:
            self.show_help()

    def show_help(self):
        """Short help for the current tool in a reader window (with 'Open in browser' and the book link)."""
        tid = self._task.id
        dlg = W.QDialog(self); dlg.setWindowTitle("FAST-GC help"); dlg.resize(760, 640)
        lay = W.QVBoxLayout(dlg)
        br = W.QTextBrowser(); br.setOpenExternalLinks(True); br.setHtml(help_html(tid)); lay.addWidget(br)
        row = W.QHBoxLayout(); lay.addLayout(row); row.addStretch(1)
        b1 = W.QPushButton("Open in browser"); b1.clicked.connect(lambda: open_help(tid)); row.addWidget(b1)
        b2 = W.QPushButton("FAST-GC documentation"); row.addWidget(b2)
        b2.clicked.connect(lambda: __import__("webbrowser").open(book_url()))
        b3 = W.QPushButton("Close"); b3.clicked.connect(dlg.close); row.addWidget(b3)
        self._help_dlg = dlg
        exec_modal(dlg)

    def _ask_existing(self, v) -> Optional[str]:
        """Earlier results in the output folder: let the author choose to resume/skip or overwrite on purpose.

        Returns "skip" (use what exists, finish what is missing), "overwrite", or None (cancel)."""
        forced = getattr(self, "_policy_override", None)
        sites = expand_sites(self._task, v)
        asms = [assess_task(self._task, s) for s in sites]
        a = next((x for x in asms if x.verdict != "fresh"), asms[0])
        if len(sites) > 1 and a.verdict != "fresh":
            a = Assessment(verdict=a.verdict, reason=a.reason, n_tiles=a.n_tiles, n_raw=a.n_raw, n_done=a.n_done,
                           merged=a.merged, products=a.products, chm=a.chm, workspace=a.workspace)
            k = sum(1 for x in asms if x.verdict != "fresh")
            a.reason = (a.reason + f" ({k} of {len(sites)} sites)") if a.reason else ""
        wanted = [p for p in (v.get("products") or []) if p in PRODUCT_DEPS]
        if a.verdict == "fresh":
            return "skip"
        if a.verdict == "complete" and (wanted and a.missing_extras(wanted, v.get("chm_methods"))):
            return "skip"                                    # only derive the missing products, no question needed
        if a.verdict == "changed":
            text = (f"This output folder holds earlier results, but {a.reason}.\n\n"
                    "Rebuild everything? The old results are kept in a '_previous_…' folder.")
            labels = (("Rebuild", "overwrite"),)
        elif a.verdict == "complete":
            text = ("Ground classification (and the products you selected) already exist for this run.\n"
                    f"{a.summary()}\n\nSkip what is already processed, or overwrite and recompute?")
            labels = (("Skip (use existing)", "skip"), ("Overwrite", "overwrite"))
        else:
            text = (f"An earlier run in this folder did not finish.\n{a.summary()}\n\n"
                    "Finish the missing tiles only, or overwrite and start over?")
            labels = (("Finish missing tiles", "skip"), ("Overwrite", "overwrite"))
        if forced:
            return forced
        box = W.QMessageBox(self); box.setWindowTitle("FAST-GC — existing results")
        box.setIcon(enum(W.QMessageBox, "Icon", "Question")); box.setText(text)
        role = enum(W.QMessageBox, "ButtonRole", "AcceptRole")
        btns = {}
        for label, pol in labels:
            btns[box.addButton(label, role)] = pol
        cancel = box.addButton("Cancel", enum(W.QMessageBox, "ButtonRole", "RejectRole"))
        box.setDefaultButton(next(iter(btns)))
        exec_modal(box)
        return btns.get(box.clickedButton())

    def _fit_to_screen(self):
        """Open at a size suited to the screen (works on small laptops and large high-DPI monitors)."""
        try:
            scr = (self.parent().screen() if self.parent() is not None and hasattr(self.parent(), "screen")
                   else None) or self.screen()
            g = scr.availableGeometry()
            w = max(560, min(int(g.width() * 0.55), 1100))
            h = max(520, min(int(g.height() * 0.88), 1000))
            self.resize(min(w, g.width() - 20), min(h, g.height() - 40))
            self.setMinimumSize(min(520, g.width() - 20), min(440, g.height() - 40))
            self.move(g.center().x() - self.width() // 2, g.center().y() - self.height() // 2)
        except Exception:                                     # noqa: BLE001
            self.resize(780, 820)

    def _run(self):
        v = self.values()
        try:
            sites = expand_sites(self._task, v)
            cmds = plan(self._task, sites[0], "fastgc")   # validate input before doing any work
        except ValueError as e:
            W.QMessageBox.warning(self, "FAST-GC", str(e)); return
        more = f"\n(… and {len(sites) - 1} more sites, one per input file)" if len(sites) > 1 else ""
        self.preview.setPlainText("\n".join(display_command(c) for c in cmds) + more)
        self._wait = None
        self.log.clear(); self.progress.setValue(0); self.progress.setFormat("Starting…"); self._set_busy(True)
        task = self._task

        def work():
            try:
                try:
                    exe = find_engine(settings.get("engine_path", ""))
                except EngineNotFound:
                    self._q.put(("line", "FAST-GC engine not found: installing it from PyPI into a private environment…"))
                    self._q.put(("prog", ("Installing engine", 0)))
                    exe = install_engine(lambda s: self._q.put(("line", s)))
                    settings.set("engine_path", exe)
                    self._q.put(("engine_done", None))
                res = run_batch(task, v, exe, runner=self._runner,
                               on_line=lambda s: self._q.put(("line", s)),
                               on_progress=lambda st, p, det="": self._q.put(("prog", (st, p, det))))
                self._q.put(("done", res))
            except Exception as e:  # noqa: BLE001
                self._q.put(("error", str(e)))
        self._thread = threading.Thread(target=work, daemon=True); self._thread.start()

    def _set_busy(self, busy):
        self.run_btn.setEnabled(not busy); self.eng_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _tick_wait(self):
        w = getattr(self, "_wait", None)
        if not w:
            return
        s = int(time.time() - w["t0"])
        dots = "." * (1 + s % 3)
        tiles = f"0/{w['total']} tiles · " if w["total"] else ""
        self.progress.setValue(0)
        self.progress.setFormat(f"{w['label']} — working{dots}   ({tiles}{s // 60:02d}:{s % 60:02d} elapsed, "
                                "first tile result pending)")

    def _drain(self):
        self._tick_wait()
        n = 0
        while n < 400:
            try:
                kind, data = self._q.get_nowait()
            except queue.Empty:
                break
            n += 1
            if kind == "line":
                if "|" in data and "%" in data:              # progress-bar redraws: shown in the bar instead
                    continue
                done = parse_done(data)
                self.log.appendPlainText(done if done else data)
            elif kind == "prog":
                st, pct, det = (tuple(data) + ("",))[:3]
                if st != "Tiling":
                    self._wait = None                          # real progress of the next stage has arrived
                elif pct >= 99.9:                              # tiling finished: the engine is now classifying ground,
                    m = re.match(r"(\d+)/(\d+)", det or "")  # but prints nothing until the first tile is done
                    total = int(m.group(2)) if m else 0
                    self._wait = {"label": "Ground classification", "total": total, "t0": time.time()}
                    self.log.appendPlainText(
                        f"✔ Tiling done ({total} tiles). Ground classification started; "
                        "progress appears when the first tile finishes." if total else "✔ Tiling done. Ground classification started.")
                self.progress.setValue(int(pct))
                self.progress.setFormat(f"{st} — %p%" + (f"   ({det})" if det else ""))
                bucket = (st, int(pct // 10))                 # one console line per stage and 10 %
                if bucket != getattr(self, "_bucket", None):
                    self._bucket = bucket
                    self.log.appendPlainText(f"… {st}: {int(pct)}%" + (f" ({det})" if det else ""))
            elif kind == "engine_done":
                self._set_busy(False); self._refresh_engine()
            elif kind == "error":
                self._wait = None; self._set_busy(False); self.log.appendPlainText("ERROR: " + data); self.progress.setFormat("Failed")
            elif kind == "done":
                res: StageResult = data
                self._wait = None
                self._set_busy(False)
                if res.result.cancelled:
                    self.log.appendPlainText("Cancelled."); self.progress.setFormat("Cancelled")
                elif not res.ok:
                    self.log.appendPlainText(f"✘ FAST-GC failed (exit code {res.result.returncode}); see the log above.")
                    self.progress.setFormat("Failed")
                else:
                    self.progress.setValue(100); self.progress.setFormat("Finished — 100%")
                    if res.run:
                        self.run_edit.setText(str(res.run.workspace))
                    self.log.appendPlainText(f"Finished: {len(res.outputs)} new output file(s)"
                                             + (f" in {res.run.workspace}." if res.run else "."))
                    if self._on_outputs and res.outputs:
                        try:
                            self._on_outputs(res.outputs, str(res.run.workspace) if res.run else self.out_edit.text())
                        except Exception as e:  # noqa: BLE001
                            self.log.appendPlainText(f"Could not load results: {e}")

    def closeEvent(self, ev):
        self._runner.cancel()
        super().closeEvent(ev)


def open_dialog(**kw):
    """Convenience for hosts that already own a QApplication."""
    d = FastGCDialog(**kw)
    exec_modal(d)
    return d
