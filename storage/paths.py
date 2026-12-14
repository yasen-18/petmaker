"""Where PetMaker keeps things. Everything is per-user; nothing needs admin rights."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from appinfo import APP_NAME

log = logging.getLogger(__name__)


def is_frozen() -> bool:
    """True inside the packaged .exe (PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def bundle_dir() -> Path:
    """Read-only files that ship with the app (unpacked by PyInstaller when frozen)."""
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) if base else Path(__file__).resolve().parent.parent


def _ensure(folder: Path) -> Path:
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.warning("could not create %s: %s", folder, exc)
    return folder


def data_dir() -> Path:
    """%APPDATA%\\PetMaker, or $PETMAKER_HOME (tests). Falls back to the temp folder."""
    override = os.environ.get("PETMAKER_HOME")
    if override:
        base = Path(override)
    else:
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) / APP_NAME if appdata else Path.home() / f".{APP_NAME.lower()}"
    _ensure(base)
    if not base.is_dir():
        base = _ensure(Path(tempfile.gettempdir()) / APP_NAME)
    return base


def pets_dir() -> Path:
    return _ensure(data_dir() / "pets")


def logs_dir() -> Path:
    return _ensure(data_dir() / "logs")


def log_file() -> Path:
    return logs_dir() / "petmaker.log"


def settings_file() -> Path:
    return data_dir() / "settings.json"


def resource(*parts: str) -> Path:
    """A file under assets/ that ships with the app."""
    return bundle_dir().joinpath("assets", *parts)


def model_file() -> Path:
    return resource("models", "u2netp.onnx")


def launch_command(args: list[str] | None = None) -> str:
    """The command line that starts PetMaker again (used for "Start with Windows")."""
    extra = [str(a) for a in (args or [])]
    if is_frozen():
        parts = [sys.executable, *extra]
    else:
        exe = Path(sys.executable)
        pythonw = exe.with_name("pythonw.exe")
        parts = [str(pythonw if pythonw.exists() else exe), str(bundle_dir() / "main.py"), *extra]
    return subprocess.list2cmdline(parts)
