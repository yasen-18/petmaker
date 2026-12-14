# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build for PetMaker, run by build.bat.

One analysis, two outputs:
  dist/PetMaker/PetMaker.exe   a one-folder app (fast start; the installer ships this)
  dist/PetMaker-Portable.exe   the same app as a single portable file
"""
import sys
from pathlib import Path

from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

ROOT = Path(SPECPATH).resolve().parent  # noqa: F821 (SPECPATH is set by PyInstaller)
sys.path.insert(0, str(ROOT))
from appinfo import APP_NAME, PUBLISHER, VERSION  # noqa: E402

ICON = str(ROOT / "assets" / "icons" / "petmaker.ico")


def _version_tuple(text: str) -> tuple:
    parts = [int(p) for p in text.split(".")[:4] if p.isdigit()]
    return tuple(parts + [0] * (4 - len(parts)))


_V = _version_tuple(VERSION)
VERSION_INFO = VSVersionInfo(
    ffi=FixedFileInfo(filevers=_V, prodvers=_V, mask=0x3F, flags=0x0, OS=0x40004,
                      fileType=0x1, subtype=0x0, date=(0, 0)),
    kids=[
        StringFileInfo([StringTable("040904B0", [
            StringStruct("CompanyName", PUBLISHER),
            StringStruct("FileDescription", f"{APP_NAME} - turn one picture into a desktop pet"),
            StringStruct("FileVersion", VERSION),
            StringStruct("InternalName", APP_NAME),
            StringStruct("OriginalFilename", f"{APP_NAME}.exe"),
            StringStruct("ProductName", APP_NAME),
            StringStruct("ProductVersion", VERSION),
        ])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])]),
    ],
)

datas = [
    (str(ROOT / "assets" / "models" / "u2netp.onnx"), "assets/models"),
    (str(ROOT / "assets" / "icons"), "assets/icons"),
    (str(ROOT / "assets" / "sounds"), "assets/sounds"),
]
licenses = ROOT / "build" / "licenses"
if licenses.is_dir():
    datas.append((str(licenses), "licenses"))

a = Analysis(  # noqa: F821
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    datas=datas,
    excludes=["tkinter", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtPdf", "PySide6.QtSvg",
              "PySide6.QtOpenGL", "PySide6.QtDesigner", "PySide6.QtUiTools"],
    noarchive=False,
)

# Qt pieces PetMaker never uses. Dropping them keeps the download small:
# software OpenGL (~20 MB), QML/Quick, PDF/SVG image plugins (they drag in
# Qt6Pdf/Qt6Svg), TLS/network-information plugins (PetMaker never goes online)
# and Qt's UI translations (the app is English-only).
_DROP_PLUGINS = {
    "qpdf", "qsvg", "qtiff", "qtga", "qwbmp", "qicns", "qdirect2d", "qminimal",
    "qmodernwindowsstyle", "qsvgicon", "qtuiotouchplugin", "qtvirtualkeyboardplugin",
    "qnetworklistmanager", "qcertonlybackend", "qopensslbackend", "qschannelbackend",
}
_DROP_DLL_PREFIXES = ("opengl32sw", "qt6pdf", "qt6svg", "qt6qml", "qt6quick", "qt6virtualkeyboard",
                      "qt6designer", "qt6labs")


def _keep(entry) -> bool:
    dest = entry[0].replace("\\", "/").lower()
    name = dest.rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0]
    if "/plugins/" in dest and stem in _DROP_PLUGINS:
        return False
    if name.endswith(".dll") and name.startswith(_DROP_DLL_PREFIXES):
        return False
    if "pyside6/translations/" in dest:
        return False
    return True


a.binaries = [b for b in a.binaries if _keep(b)]
a.datas = [d for d in a.datas if _keep(d)]

pyz = PYZ(a.pure)  # noqa: F821

_common = dict(
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # UPX-packed apps trigger far more antivirus false positives
    console=False,
    disable_windowed_traceback=True,  # never show a Python traceback dialog to the user
    icon=ICON,
    version=VERSION_INFO,
)

exe_folder = EXE(  # noqa: F821
    pyz, a.scripts, [],
    exclude_binaries=True,
    name=APP_NAME,
    **_common,
)
COLLECT(  # noqa: F821
    exe_folder, a.binaries, a.datas,
    strip=False, upx=False,
    name=APP_NAME,
)

EXE(  # noqa: F821
    pyz, a.scripts, a.binaries, a.datas, [],
    name=f"{APP_NAME}-Portable",
    runtime_tmpdir=None,
    **_common,
)
