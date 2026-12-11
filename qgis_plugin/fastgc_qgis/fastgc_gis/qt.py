"""Qt binding shim: QGIS' own (qgis.PyQt, Qt5 or Qt6), else PySide6 / PyQt6 / PyQt5."""
try:
    from qgis.PyQt import QtCore, QtGui, QtWidgets  # type: ignore
    BINDING = "qgis.PyQt"
except Exception:  # pragma: no cover - depends on host
    try:
        from PySide6 import QtCore, QtGui, QtWidgets  # type: ignore
        BINDING = "PySide6"
    except Exception:
        try:
            from PyQt6 import QtCore, QtGui, QtWidgets  # type: ignore
            BINDING = "PyQt6"
        except Exception:
            from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore
            BINDING = "PyQt5"


def enum(owner, group, name):
    """Scoped (Qt6 / PySide6) or flat (Qt5) enum lookup."""
    try:
        return getattr(getattr(owner, group), name)
    except AttributeError:
        return getattr(owner, name)


def exec_modal(dlg):
    return dlg.exec() if hasattr(dlg, "exec") else dlg.exec_()
