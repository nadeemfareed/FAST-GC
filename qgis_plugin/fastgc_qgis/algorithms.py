"""Processing algorithms generated from the shared FAST-GC schema (one per task)."""
import os
import re
import tempfile
import threading
from pathlib import Path

from qgis.core import (
    QgsProcessingAlgorithm, QgsProcessingContext, QgsProcessingException,
    QgsProcessingParameterBoolean, QgsProcessingParameterDefinition, QgsProcessingParameterEnum,
    QgsProcessingOutputFolder, QgsProcessingParameterFile, QgsProcessingParameterFolderDestination, QgsProcessingParameterNumber,
    QgsProcessingParameterString,
)

from ._qgis_compat import file_behavior, flag_advanced, number_type
from .fastgc_gis import CITATION, settings
from .fastgc_gis.environment import EngineNotFound, find_engine, install_engine
from .fastgc_gis.pipeline import NO_RUN, plan, resolve_task_run, run_batch
from .fastgc_gis.runner import Runner, parse_done
from .fastgc_gis.runs import resolve_run
from .fastgc_gis.schema import G_SETUP, TASKS, TILE_NOTE_GENERAL, TILE_NOTES, Param, Task, params_for_task

try:  # QGIS >= 3.26
    from qgis.core import QgsProcessingParameterPointCloudLayer
except ImportError:  # pragma: no cover
    QgsProcessingParameterPointCloudLayer = None

_DEFAULT = "(default)"
INPUT, INPUT_LAYER, INPUT_FOLDER, OUTPUT = "INPUT", "INPUT_LAYER", "INPUT_FOLDER", "OUTPUT"
PREVIOUS_RUN, RUN, AUTO_INSTALL = "PREVIOUS_RUN", "RUN", "AUTO_INSTALL_ENGINE"
LOAD, LOAD_CLOUDS, LOAD_LIMIT = "LOAD_RESULTS", "LOAD_POINT_CLOUDS", "LAYER_LIMIT"


def _advanced(param):
    param.setFlags(param.flags() | flag_advanced())
    return param


def _make_param(p: Param):
    key = p.name.upper()
    k = p.kind
    if k == "bool":
        return QgsProcessingParameterBoolean(key, p.label, defaultValue=bool(p.default))
    if k == "choice":
        opts = ([] if p.default is not None else [_DEFAULT]) + list(p.choices)
        dflt = opts.index(p.default) if p.default is not None else 0
        return QgsProcessingParameterEnum(key, p.label, options=opts, defaultValue=dflt)
    if k == "tristate":
        return QgsProcessingParameterEnum(key, p.label, options=[_DEFAULT, "on", "off"], defaultValue=0)
    if k == "multichoice":
        dflt = [p.choices.index(c) for c in (p.default or ())]
        return QgsProcessingParameterEnum(key, p.label, options=list(p.choices), allowMultiple=True,
                                          defaultValue=dflt or None, optional=True)
    if k in ("float", "int"):
        kw = {}
        if p.minimum is not None:
            kw["minValue"] = p.minimum
        if p.maximum is not None:
            kw["maxValue"] = p.maximum
        t = number_type("Integer" if k == "int" else "Double")
        return QgsProcessingParameterNumber(key, p.label, type=t, defaultValue=None, optional=True, **kw)
    if k == "file":
        return QgsProcessingParameterFile(key, p.label, behavior=file_behavior("File"), optional=True)
    return QgsProcessingParameterString(key, p.label + (f"  ({p.help})" if p.help else ""),
                                        optional=True)


def _read(alg, p: Param, parameters, context):
    key = p.name.upper()
    k = p.kind
    if k == "bool":
        return alg.parameterAsBool(parameters, key, context)
    if k == "choice":
        opts = ([] if p.default is not None else [_DEFAULT]) + list(p.choices)
        v = opts[alg.parameterAsEnum(parameters, key, context)]
        return None if v == _DEFAULT else v
    if k == "tristate":
        v = ("default", "on", "off")[alg.parameterAsEnum(parameters, key, context)]
        return None if v == "default" else v
    if k == "multichoice":
        return [p.choices[i] for i in alg.parameterAsEnums(parameters, key, context)]
    if k in ("float", "int"):
        if parameters.get(key) in (None, ""):
            return None
        return alg.parameterAsDouble(parameters, key, context)
    v = alg.parameterAsFile(parameters, key, context) if k == "file" else alg.parameterAsString(parameters, key, context)
    return (v or "").strip() or None


def _slug(label):
    return "".join(c.lower() if c.isalnum() else "_" for c in label).strip("_")


class FastGCAlgorithm(QgsProcessingAlgorithm):
    task: Task = None

    # --- identity ---
    def name(self): return "fastgc_" + self.task.id
    def displayName(self): return self.task.label
    def group(self): return self.task.group
    def groupId(self): return _slug(self.task.group)
    def tr(self, s): return s
    def createInstance(self): return self.__class__()

    def helpUrl(self):
        from .fastgc_gis.helptext import help_path
        return help_path(self.task.id).as_uri()

    def shortHelpString(self):
        t = self.task
        link = ("\n\nLinked stage: it attaches to the output of a previous 'Ground classification' run. "
                "Leave 'Previous run' empty to use the latest run." if t.linked else
                "\n\nThe output of this tool is what the other FAST-GC tools build on.")
        tiles = ("\n\nTile size / buffer: " + TILE_NOTE_GENERAL + "".join(f"\n  {k}: {v}" for k, v in TILE_NOTES.items())
                 + "\nOptions of additional products you do not tick are ignored."
                 if t.id == "ground" else "")
        return (f"{t.description}{link}{tiles}\n\nRuns the published 'fastgc' package (PyPI) in its own Python "
                "environment (installed automatically on first use). Options left at '(default)' use "
                f"FAST-GC's own defaults.\n\nPlease cite: {CITATION}")

    # --- parameters ---
    def initAlgorithm(self, config=None):
        t = self.task
        if t.linked:
            self.addParameter(_advanced(QgsProcessingParameterFile(
                PREVIOUS_RUN, "Previous run (leave empty: the latest 'Ground classification' run is used)",
                behavior=file_behavior("Folder"), optional=True)))
        else:
            if QgsProcessingParameterPointCloudLayer is not None:
                self.addParameter(QgsProcessingParameterPointCloudLayer(INPUT_LAYER, "Input point cloud layer",
                                                                        optional=True))
            self.addParameter(QgsProcessingParameterFile(
                INPUT, "…or input LAS/LAZ file", behavior=file_behavior("File"),
                fileFilter="Point clouds (*.las *.laz *.LAS *.LAZ)", optional=True))
            self.addParameter(QgsProcessingParameterFile(
                INPUT_FOLDER, "…or input folder of LAS/LAZ files",
                behavior=file_behavior("Folder"), optional=True))
        for p in params_for_task(t):
            qp = _make_param(p)
            self.addParameter(_advanced(qp) if p.advanced else qp)
        if not t.linked:
            self.addParameter(QgsProcessingParameterEnum(
                "EXISTING", "If results already exist in the output folder",
                options=["Skip what is already processed (finish missing tiles / products)", "Overwrite and recompute"],
                defaultValue=0))
        self.addParameter(_advanced(QgsProcessingParameterString(
            "EXTRA_ARGS", "Extra fastgc arguments", optional=True)))
        self.addParameter(_advanced(QgsProcessingParameterBoolean(
            AUTO_INSTALL, "Install the FAST-GC engine automatically if it is missing", defaultValue=True)))
        self.addParameter(QgsProcessingParameterBoolean(LOAD, "Load new results into the project", defaultValue=True))
        # off by default: a raw/normalized point cloud can be large enough that auto-loading it every run is
        # unwelcome. The segmented tree cloud from the treewave task is different -- it's the actual deliverable
        # of that task (carries tree_id/story), already much smaller than the raw input, and the whole reason
        # someone ran this tool, so it defaults to on there rather than making the user remember to tick it.
        self.addParameter(QgsProcessingParameterBoolean(LOAD_CLOUDS, "Also load point clouds",
                                                        defaultValue=(t.id == "treewave")))
        self.addParameter(_advanced(QgsProcessingParameterNumber(
            LOAD_LIMIT, "Maximum layers to load", type=number_type("Integer"),
            defaultValue=40, minValue=1)))
        if not t.linked:
            self.addParameter(QgsProcessingParameterFolderDestination(OUTPUT, "Output root folder (FAST-GC creates and fills the sub-folders)"))
        self.addOutput(QgsProcessingOutputFolder(RUN, "FAST-GC run (connect to the next stage in a model)"))

    # --- execution ---
    def _input_path(self, parameters, context):
        layer = None
        if QgsProcessingParameterPointCloudLayer is not None:
            layer = self.parameterAsPointCloudLayer(parameters, INPUT_LAYER, context)
        if layer is not None:
            src = layer.source().split("|")[0]
            if src.lower().startswith("pdal://"):
                src = src[len("pdal://"):]
            if os.path.exists(src):
                return src
            raise QgsProcessingException(f"Cannot use layer source '{layer.source()}' as a file path; "
                                         "select the .las/.laz file directly.")
        return self.parameterAsFile(parameters, INPUT, context) or self.parameterAsFile(parameters, INPUT_FOLDER, context)

    def _engine(self, parameters, context, feedback):
        try:
            return find_engine(settings.get("engine_path", ""))
        except EngineNotFound as e:
            if not self.parameterAsBool(parameters, AUTO_INSTALL, context):
                raise QgsProcessingException(str(e))
        feedback.pushInfo("FAST-GC engine not found: installing it from PyPI into a private environment…")
        try:
            exe = install_engine(feedback.pushConsoleInfo)
        except Exception as e:  # noqa: BLE001
            raise QgsProcessingException(f"Could not install the FAST-GC engine: {e}")
        settings.set("engine_path", exe)
        return exe

    def processAlgorithm(self, parameters, context, feedback):
        t = self.task
        vals = {p.name: _read(self, p, parameters, context) for p in params_for_task(t)}
        vals["extra_args"] = self.parameterAsString(parameters, "EXTRA_ARGS", context) or None
        if not t.linked and self.parameterAsEnum(parameters, "EXISTING", context) == 1:
            vals["existing_policy"] = "overwrite"
        if t.linked:
            vals["run_path"] = self.parameterAsFile(parameters, PREVIOUS_RUN, context) or None
        else:
            vals["in_path"] = self._input_path(parameters, context)
            out = self.parameterAsString(parameters, OUTPUT, context)
            if not out or out == "TEMPORARY_OUTPUT":
                out = tempfile.mkdtemp(prefix="fastgc_")
                feedback.pushWarning(f"No output folder chosen: using the temporary folder {out}. "
                                     "Choose a folder to keep the results.")
            vals["out_dir"] = out
        try:
            plan(t, vals, "fastgc")          # validate before spending time on an install
        except ValueError as e:
            raise QgsProcessingException(str(e))
        exe = self._engine(parameters, context, feedback)

        runner = Runner()
        done = threading.Event()

        def watch():
            while not done.wait(0.3):
                if feedback.isCanceled():
                    runner.cancel()
                    return
        threading.Thread(target=watch, daemon=True).start()

        def on_line(s):
            if "|" in s and "%" in s:          # progress-bar redraws
                return
            done = parse_done(s)
            if done:
                feedback.pushInfo(done)
                return
            (feedback.pushCommandInfo if re.match(r"^\[\d+/\d+\]", s) else feedback.pushConsoleInfo)(s)

        try:
            res = run_batch(t, vals, exe, runner=runner, on_line=on_line, on_progress=lambda st, pct, det="": (
                feedback.setProgress(pct), feedback.setProgressText(st + (f"  ({det})" if det else ""))))
        finally:
            done.set()
        if res.result.cancelled:
            return {RUN: ""}
        if not res.ok:
            raise QgsProcessingException(f"FAST-GC failed (exit code {res.result.returncode}); see the log above.")
        feedback.pushInfo(f"{len(res.outputs)} new output file(s) in {res.run.workspace}")
        if self.parameterAsBool(parameters, LOAD, context):
            clouds = self.parameterAsBool(parameters, LOAD_CLOUDS, context)
            limit = int(self.parameterAsInt(parameters, LOAD_LIMIT, context))
            todo = [o for o in res.outputs if o.kind != "pointcloud" or clouds]
            if len(todo) > limit:
                feedback.pushWarning(f"Loading the first {limit} of {len(todo)} layers; "
                                     "raise 'Maximum layers to load' to see more.")
            for o in todo[:limit]:
                context.addLayerToLoadOnCompletion(o.path, QgsProcessingContext.LayerDetails(
                    o.name, context.project(), o.name))
        out = {RUN: str(res.run.workspace)}
        if not t.linked:
            out[OUTPUT] = vals["out_dir"]
        return out


class InstallEngineAlgorithm(QgsProcessingAlgorithm):
    """Installs / updates the FAST-GC engine (pip install fastgc into a private environment)."""
    def name(self): return "fastgc_install_engine"
    def displayName(self): return "Install / update FAST-GC engine"
    def group(self): return G_SETUP
    def groupId(self): return _slug(G_SETUP)
    def tr(self, s): return s
    def createInstance(self): return self.__class__()
    def shortHelpString(self):
        return ("Creates a private Python environment and installs the published 'fastgc' package from PyPI "
                "(needs Python 3.12-3.14 installed on this computer). Other FAST-GC tools do this automatically "
                "on first use; run this tool to update or to prepare in advance.")

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterBoolean("UPGRADE", "Upgrade if already installed", defaultValue=True))

    def processAlgorithm(self, parameters, context, feedback):
        try:
            exe = install_engine(feedback.pushConsoleInfo, upgrade=self.parameterAsBool(parameters, "UPGRADE", context))
        except Exception as e:  # noqa: BLE001
            raise QgsProcessingException(str(e))
        settings.set("engine_path", exe)
        feedback.pushInfo(f"Engine ready: {exe}")
        return {}


def make_algorithms():
    algs = [type("FastGC_" + t.id, (FastGCAlgorithm,), {"task": t})() for t in TASKS]
    return algs + [InstallEngineAlgorithm()]
