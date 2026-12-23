"""The Qt application of the GUI."""

from __future__ import annotations

import sys
import traceback
from typing import TYPE_CHECKING

import matplotlib as mpl
from PySide6.QtWidgets import QApplication, QMessageBox

from PySeismoSoil.gui.navigation import open_window
from PySeismoSoil.gui.widgets import BackgroundTask, Console, show_error

# Importing the windows registers them in ``navigation``
from PySeismoSoil.gui.windows import (  # noqa: F401
    analysis,
    main_window,
    post_processing,
    preparation,
    tools,
)

if TYPE_CHECKING:
    from types import TracebackType


class ExceptionHook:
    """
    Show the unexpected exceptions of the GUI in a message box.

    Use it as ``sys.excepthook``. Qt passes the exceptions raised in the slots
    (e.g., when the user clicks a button) to it. Without it, they would only be
    printed, so clicking the button would seem to do nothing.
    """

    def __init__(self) -> None:
        self._box: QMessageBox | None = None

    def __call__(
            self,
            exc_type: type[BaseException],
            exc: BaseException,
            tb: TracebackType | None,
    ) -> None:
        """
        Print an exception, and show it in a message box.

        Parameters
        ----------
        exc_type : type[BaseException]
            The type of the exception.
        exc : BaseException
            The exception.
        tb : TracebackType | None
            The traceback.
        """
        sys.__excepthook__(exc_type, exc, tb)
        if not issubclass(exc_type, Exception):  # e.g., KeyboardInterrupt
            return

        if self._box is None or not self._box.isVisible():
            self._box = show_error(
                None,
                f'{exc_type.__name__}: {exc}',
                ''.join(traceback.format_exception(exc_type, exc, tb)),
            )


def get_app(argv: list[str] | None = None) -> QApplication:
    """
    Get the Qt application (and create it if it does not exist yet).

    Parameters
    ----------
    argv : list[str] | None, default=None
        Command line arguments for Qt. If ``None``, use ``sys.argv``.

    Returns
    -------
    QApplication
        The application.
    """
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv if argv is None else argv)
        app.setApplicationName('SeismoSoil')

    # The library functions that make figures with pyplot (e.g., the HH
    # calibration) can run in background threads. Their figures are shown
    # in the GUI's own figure windows instead.
    mpl.use('Agg')
    return app


def run(argv: list[str] | None = None) -> int:
    """
    Start the GUI, and return when the user closes all its windows.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Command line arguments for Qt. If ``None``, use ``sys.argv``.

    Returns
    -------
    int
        The exit code of the Qt application.
    """
    app = get_app(argv)
    Console.instance().redirect_std_streams()
    original_hook = sys.excepthook
    sys.excepthook = ExceptionHook()
    try:
        open_window('main')
        return app.exec()
    finally:
        BackgroundTask.stop_all()
        sys.excepthook = original_hook
