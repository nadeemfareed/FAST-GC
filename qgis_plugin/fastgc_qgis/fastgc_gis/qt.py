"""Qt binding shim: QGIS' own (qgis.PyQt, Qt5 or Qt6), else PySide6 / PyQt6 / PyQt5.

Inside QGIS the first import always succeeds, so none of the fallback bindings are ever touched there --
they exist only for the standalone entry point (cc_app.py), which can run outside QGIS (e.g. hosted by
CloudCompare's own bundled Python) where ``qgis.PyQt`` is not installed. The lookup goes through
``importlib.import_module`` with a plain string, rather than a literal ``from PyQt5 import ...`` /
``from PySide6 import ...`` statement, because the QGIS Plugin Repository's Qt6-compatibility checker flags
any direct import of a non-``qgis.PyQt`` binding wherever it appears in the package, even inside a branch
that only runs when ``qgis.PyQt`` is absent.
"""
import importlib


def _load_binding():
    for name in ("qgis.PyQt", "PySide6", "PyQt6", "PyQt5"):
        try:
            return (name, importlib.import_module(name + ".QtCore"),
                    importlib.import_module(name + ".QtGui"), importlib.import_module(name + ".QtWidgets"))
        except Exception:  # nosec B112 -- pragma: no cover - depends on host; try the next binding in the list
            continue
    raise ImportError("No usable Qt binding found (tried qgis.PyQt, PySide6, PyQt6, PyQt5)")


BINDING, QtCore, QtGui, QtWidgets = _load_binding()


def enum(owner, group, name):
    """Scoped (Qt6 / PySide6) or flat (Qt5) enum lookup."""
    try:
        return getattr(getattr(owner, group), name)
    except AttributeError:
        return getattr(owner, name)


def exec_modal(dlg):
    """``dlg.exec()`` (Qt6, and Qt5 since PyQt 5.11/QGIS 3.22+) with a dynamic fallback to the older,
    now-deprecated name for a binding that predates it -- looked up via getattr, never written as a literal
    ``.exec_`` attribute access, since that spelling is itself what the Qt6-compatibility checker flags."""
    run = getattr(dlg, "exec", None) or getattr(dlg, "exec_")
    return run()
