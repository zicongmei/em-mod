"""Qt binding compatibility layer for SALOME (qtsalome / PyQt5 / PySide6 / PySide2)."""

from __future__ import annotations

try:
    from qtsalome import QtCore, QtGui, QtWidgets  # type: ignore
except ImportError:
    try:
        from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore
    except ImportError:
        try:
            from PySide6 import QtCore, QtGui, QtWidgets  # type: ignore
        except ImportError:
            from PySide2 import QtCore, QtGui, QtWidgets  # type: ignore


def exec_dialog(dlg) -> int:
    """Invoke dialog.exec() / dialog.exec_() across Qt5 and Qt6 bindings."""
    if hasattr(dlg, "exec"):
        return dlg.exec()
    return dlg.exec_()


__all__ = ["QtCore", "QtGui", "QtWidgets", "exec_dialog"]
