"""Stand-alone FAST-GC window, started by the CloudCompare plugin in the engine's own Python.

CloudCompare's embedded Python has no Qt, so the window runs here as a separate process. The plugin waits for it to
exit and then loads the files listed in --result.

Usage: python -m fastgc_gis.cc_app --in_path F --out_dir D --label TEXT --sensor ALS --result R.json [--auto-run]
"""
import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--sensor", default="ALS")
    ap.add_argument("--result", required=True)
    ap.add_argument("--auto-run", action="store_true", help="run immediately and exit when done (tests)")
    ap.add_argument("--products", default="")
    a = ap.parse_args(argv)
    from .dialog import FastGCDialog
    from .qt import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    try:                                              # own taskbar identity + the FAST-GC icon, as in QGIS
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FASTGC.CloudCompare.Window")
        from pathlib import Path
        from .qt import QtGui
        ico = Path(__file__).with_name("icon.png")
        if ico.exists():
            app.setWindowIcon(QtGui.QIcon(str(ico)))
    except Exception:  # nosec B110 -- cosmetic only (taskbar grouping / window icon); app must still open if this fails
        pass
    state = {"outs": []}

    def on_outputs(outs, od):
        state["outs"] = [{"product": o.product, "kind": o.kind, "path": o.path} for o in outs]
        write()
        if a.auto_run:
            QtCore.QTimer.singleShot(200, dlg.close)

    def write():
        with open(a.result, "w", encoding="utf-8") as f:
            json.dump({"outputs": state["outs"], "out_dir": dlg.out_edit.text()}, f)

    dlg = FastGCDialog(task_id="cc", in_path=a.in_path, out_dir=a.out_dir, sensor=a.sensor,
                       fixed_input_label=a.label or None, on_outputs=on_outputs)
    if a.label:
        dlg._real_input = a.in_path
    write()                                           # always leave a valid (possibly empty) result file
    dlg.show()
    if a.auto_run:
        if a.products:
            dlg._widgets["products"].set(a.products.split(","))
        dlg._run()
    run = getattr(app, "exec", None) or getattr(app, "exec_")
    return run()


if __name__ == "__main__":
    sys.exit(main())
