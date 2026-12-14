"""Import this first in every test module (``import _env``).

Gives headless Qt and a throwaway data folder, so tests never open windows on
the real desktop and never touch %APPDATA%.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["QT_QPA_PLATFORM"] = "offscreen"
if "PETMAKER_HOME" not in os.environ:
    _home = tempfile.mkdtemp(prefix="petmaker-test-")
    os.environ["PETMAKER_HOME"] = _home
    atexit.register(shutil.rmtree, _home, True)


def qapp():
    """The (offscreen) QApplication, created once."""
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
