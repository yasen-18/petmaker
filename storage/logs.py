"""Logging to a small rotating file, crash handlers that never show a
traceback, and the "Copy support info" text."""
from __future__ import annotations

import logging
import logging.handlers
import os
import platform
import sys
import threading
from pathlib import Path

from appinfo import APP_NAME, VERSION
from storage import paths

log = logging.getLogger(__name__)

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_configured = False


def setup_logging(debug: bool = False) -> None:
    global _configured
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    if _configured:
        return
    try:
        handler: logging.Handler = logging.handlers.RotatingFileHandler(
            paths.log_file(), maxBytes=1_000_000, backupCount=3, encoding="utf-8", delay=True
        )
    except OSError:
        handler = logging.NullHandler()
    handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(handler)
    if debug and sys.stderr is not None and getattr(sys.stderr, "write", None):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(console)
    logging.captureWarnings(True)
    _configured = True
    log.info("%s %s starting (Python %s, %s)", APP_NAME, VERSION, platform.python_version(), platform.platform())


def install_crash_handlers() -> None:
    """Unexpected errors go to the log, never to the screen."""

    def excepthook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            return
        logging.getLogger("crash").critical("unhandled error", exc_info=(exc_type, exc, tb))

    def thread_hook(args: threading.ExceptHookArgs) -> None:
        logging.getLogger("crash").error(
            "unhandled error in thread %s", getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = excepthook
    threading.excepthook = thread_hook
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler

        levels = {
            QtMsgType.QtDebugMsg: logging.DEBUG,
            QtMsgType.QtInfoMsg: logging.INFO,
            QtMsgType.QtWarningMsg: logging.WARNING,
            QtMsgType.QtCriticalMsg: logging.ERROR,
            QtMsgType.QtFatalMsg: logging.CRITICAL,
        }
        qt_log = logging.getLogger("qt")

        def qt_handler(mode, context, message) -> None:
            qt_log.log(levels.get(mode, logging.INFO), "%s", message)

        qInstallMessageHandler(qt_handler)
    except Exception:  # noqa: BLE001
        log.debug("no Qt message handler", exc_info=True)


def _home_hidden(text: str) -> str:
    home = str(Path.home())
    if home and len(home) > 3:
        text = text.replace(home, "%USERPROFILE%").replace(home.replace("\\", "/"), "%USERPROFILE%")
    return text


def _tail(path: Path, lines: int) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.readlines()[-lines:]
    except OSError:
        return []


def support_info(extra: dict | None = None) -> str:
    """Plain text a user can paste into an email when asking for help. Never raises."""
    rows: list[str] = [f"{APP_NAME} {VERSION}"]
    try:
        rows.append(f"Windows: {platform.platform()} ({platform.machine()})")
        rows.append(f"Python {platform.python_version()}, frozen={paths.is_frozen()}")
        try:
            from PySide6 import __version__ as pyside_version
            from PySide6.QtGui import QGuiApplication

            rows.append(f"Qt for Python {pyside_version}")
            if QGuiApplication.instance() is not None:
                for s in QGuiApplication.screens():
                    g = s.geometry()
                    rows.append(f"Screen {s.name().strip()}: {g.width()}x{g.height()} at {g.x()},{g.y()}, scale {s.devicePixelRatio():g}")
        except Exception:  # noqa: BLE001
            rows.append("Qt: unavailable")
        try:
            import onnxruntime

            rows.append(f"onnxruntime {onnxruntime.__version__}")
        except Exception:  # noqa: BLE001
            rows.append("onnxruntime: unavailable")
        rows.append(f"Picture helper present: {paths.model_file().is_file()}")
        for key, value in (extra or {}).items():
            rows.append(f"{key}: {value}")
        rows.append("")
        rows.append("Recent log:")
        rows.extend(line.rstrip("\n") for line in _tail(paths.log_file(), 80))
    except Exception as exc:  # noqa: BLE001
        rows.append(f"(could not collect everything: {exc!r})")
    return _home_hidden("\n".join(rows))


def open_logs_folder() -> None:
    try:
        os.startfile(paths.logs_dir())  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        log.debug("could not open the logs folder", exc_info=True)
