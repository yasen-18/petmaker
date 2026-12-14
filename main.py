"""PetMaker: turn one picture into a little animated pet that lives on your desktop.

  PetMaker.exe                  open PetMaker (the wizard on first run)
  PetMaker.exe picture.png      start making a pet from that picture
  PetMaker.exe --background     start quietly (used by "Start with Windows")
  PetMaker.exe --selftest r.json  headless check of a built app (used by build.bat)
"""
from __future__ import annotations

import os
import sys


def _quiet_std_streams() -> None:
    # The windowed .exe has no console, so sys.stdout/stderr are None and any
    # library that prints would crash the app. Send that output nowhere.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


_quiet_std_streams()

import argparse  # noqa: E402
import ctypes  # noqa: E402
import getpass  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
from pathlib import Path  # noqa: E402

from appinfo import APP_NAME, APP_USER_MODEL_ID, VERSION  # noqa: E402

log = logging.getLogger("petmaker")

MUTEX_NAME = "PetMaker.Running.Mutex"  # installer.iss checks this before uninstalling
_mutex_handle = None


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=APP_NAME, add_help=False)
    parser.add_argument("picture", nargs="?", default=None)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--new", action="store_true")
    parser.add_argument("--selftest", metavar="REPORT", default=None)
    parser.add_argument("--debug", action="store_true")
    args, _unknown = parser.parse_known_args(argv)
    return args


def _hold_running_mutex() -> None:
    """A named mutex so the uninstaller can tell PetMaker is running."""
    global _mutex_handle
    try:
        _mutex_handle = ctypes.windll.kernel32.CreateMutexW(None, False, MUTEX_NAME)
    except (AttributeError, OSError):
        _mutex_handle = None


def _set_app_id() -> None:
    # Groups PetMaker's windows under its own taskbar icon instead of python.exe's.
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except (AttributeError, OSError):
        pass


def instance_key() -> str:
    """Per-user name for the single-instance channel (a named pipe on Windows)."""
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - any failure just means a less specific name
        user = "user"
    digest = hashlib.sha1(user.encode("utf-8", "replace")).hexdigest()[:12]
    return f"{APP_NAME}-{digest}"


def send_to_running_instance(message: dict) -> bool:
    """True if another PetMaker is running and got the message."""
    from PySide6.QtNetwork import QLocalSocket

    sock = QLocalSocket()
    sock.connectToServer(instance_key())
    if not sock.waitForConnected(400):
        return False
    try:
        # This launch was started by the user, so it may bring a window to the
        # front; pass that right on, or the running copy's window would only flash.
        ctypes.windll.user32.AllowSetForegroundWindow(-1)  # ASFW_ANY
    except (AttributeError, OSError):
        pass
    sock.write(json.dumps(message).encode("utf-8") + b"\n")
    sock.flush()
    sock.waitForBytesWritten(400)
    sock.disconnectFromServer()
    return True


def _show_startup_problem() -> None:
    """Last resort: a kind message instead of a crash or a traceback."""
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        _app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.information(
            None, APP_NAME,
            "PetMaker couldn't start this time.\n\n"
            "Please try again. If it keeps happening, restarting your computer often helps.",
        )
    except Exception:  # noqa: BLE001 - nothing more we can do
        pass


def run(args: argparse.Namespace) -> int:
    from storage import logs

    logs.setup_logging(debug=args.debug)
    logs.install_crash_handlers()
    log.info("launch: background=%s, picture=%s, new=%s", args.background, bool(args.picture), args.new)

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    # Crisp at 125 % / 150 %: let Qt use the exact Windows scale factor.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    qapp = QApplication(sys.argv)
    qapp.setApplicationName(APP_NAME)
    qapp.setApplicationVersion(VERSION)
    qapp.setQuitOnLastWindowClosed(False)  # PetMaker lives in the tray

    picture = Path(args.picture).resolve() if args.picture else None
    message = {"action": "open", "path": str(picture)} if picture else {"action": "show"}
    if args.background:
        message = {"action": "noop"}
    if send_to_running_instance(message):
        log.info("another PetMaker is running; handed over %s", message["action"])
        return 0

    _hold_running_mutex()
    _set_app_id()

    from PySide6.QtNetwork import QLocalServer

    from imaging import model
    from ui import theme
    from ui.app import PetMakerApp

    theme.apply_theme(qapp)
    model.warm_up_async()

    controller = PetMakerApp(qapp)

    server = QLocalServer(qapp)
    QLocalServer.removeServer(instance_key())  # a crashed run can leave a stale pipe name behind
    if not server.listen(instance_key()):
        log.warning("single-instance channel unavailable: %s", server.errorString())

    def _on_connection() -> None:
        sock = server.nextPendingConnection()
        if sock is None:
            return

        def _read() -> None:
            for raw in bytes(sock.readAll()).splitlines():
                try:
                    msg = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(msg, dict):
                    controller.handle_message(msg)

        sock.readyRead.connect(_read)
        sock.disconnected.connect(sock.deleteLater)

    server.newConnection.connect(_on_connection)

    controller.start(background=args.background, picture=picture, new=args.new)
    code = qapp.exec()
    log.info("%s closed (code %s)", APP_NAME, code)
    return int(code)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.selftest:
        import selftest

        return selftest.run(Path(args.selftest))
    try:
        return run(args)
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 - log it, never show a traceback
        logging.getLogger("petmaker").exception("PetMaker failed to start")
        _show_startup_problem()
        return 1


if __name__ == "__main__":
    sys.exit(main())
