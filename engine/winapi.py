"""Small Windows helpers (ctypes). Everything is a safe no-op on other systems
and never raises: a failed Win32 call just means "don't know"."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)

_WIN = sys.platform == "win32"

if _WIN:
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    try:
        _dwmapi = ctypes.WinDLL("dwmapi")
    except OSError:  # pragma: no cover - dwmapi exists on every supported Windows
        _dwmapi = None

    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    class _LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    _user32.MonitorFromWindow.restype = wintypes.HMONITOR
    _user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFOEXW)]
    _user32.IsZoomed.argtypes = [wintypes.HWND]
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.GetWindowLongW.restype = ctypes.c_long

_GWL_STYLE = -16
_WS_CAPTION = 0x00C00000
_MONITOR_DEFAULTTONEAREST = 2
_DWMWA_CLOAKED = 14
_QUNS_RUNNING_D3D_FULL_SCREEN = 3
_QUNS_PRESENTATION_MODE = 4
_SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}


def _monitor_of(hwnd: int) -> tuple[str, tuple[int, int, int, int]] | None:
    mon = _user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
    if not mon:
        return None
    info = _MONITORINFOEXW()
    info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
    if not _user32.GetMonitorInfoW(mon, ctypes.byref(info)):
        return None
    r = info.rcMonitor
    return info.szDevice, (r.left, r.top, r.right, r.bottom)


def _cloaked(hwnd: int) -> bool:
    if _dwmapi is None:
        return False
    value = ctypes.c_int(0)
    hr = _dwmapi.DwmGetWindowAttribute(wintypes.HWND(hwnd), _DWMWA_CLOAKED, ctypes.byref(value), ctypes.sizeof(value))
    return hr == 0 and value.value != 0


def _notification_state() -> int:
    state = ctypes.c_int(0)
    try:
        if _shell32.SHQueryUserNotificationState(ctypes.byref(state)) == 0:
            return state.value
    except (AttributeError, OSError):
        pass
    return 0


def fullscreen_monitor() -> str | None:
    """Device name (e.g. ``\\\\.\\DISPLAY1``) of the monitor where a fullscreen
    app (video, game, presentation) is in front, else None."""
    if not _WIN:
        return None
    try:
        hwnd = _user32.GetForegroundWindow()
        if not hwnd:
            return None
        pid = wintypes.DWORD(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid():
            return None
        monitor = _monitor_of(hwnd)
        if monitor is None:
            return None
        device, (ml, mt, mr, mb) = monitor
        # Exclusive-mode games and presentations say so directly.
        if _notification_state() in (_QUNS_RUNNING_D3D_FULL_SCREEN, _QUNS_PRESENTATION_MODE):
            return device
        buf = ctypes.create_unicode_buffer(64)
        _user32.GetClassNameW(hwnd, buf, 64)
        if buf.value in _SHELL_CLASSES:
            return None  # the desktop or the taskbar has focus
        if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd) or _cloaked(hwnd):
            return None
        rect = wintypes.RECT()
        if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        if not (rect.left <= ml and rect.top <= mt and rect.right >= mr and rect.bottom >= mb):
            return None
        # A normal maximised window covers the whole screen too when the
        # taskbar auto-hides; it keeps its title bar style, a fullscreen app doesn't.
        style = _user32.GetWindowLongW(hwnd, _GWL_STYLE)
        if (style & _WS_CAPTION) == _WS_CAPTION and _user32.IsZoomed(hwnd):
            return None
        return device
    except Exception:  # noqa: BLE001 - "don't know" is a fine answer here
        log.debug("fullscreen check failed", exc_info=True)
        return None


def window_monitor(hwnd: int) -> str | None:
    """Device name of the monitor a window is (mostly) on, in the same form as
    fullscreen_monitor(). Qt's screen names are monitor models, not device
    names, so pets are matched to the fullscreen monitor through Windows."""
    if not _WIN or not hwnd:
        return None
    try:
        monitor = _monitor_of(hwnd)
        return monitor[0] if monitor else None
    except Exception:  # noqa: BLE001
        log.debug("monitor lookup failed", exc_info=True)
        return None


def system_idle_seconds() -> float:
    """Seconds since the last keyboard or mouse input anywhere (0 if unknown)."""
    if not _WIN:
        return 0.0
    try:
        info = _LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not _user32.GetLastInputInfo(ctypes.byref(info)):
            return 0.0
        now = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF
        return max(0.0, ((now - info.dwTime) & 0xFFFFFFFF) / 1000.0)
    except Exception:  # noqa: BLE001
        return 0.0


def play_sound(path: Path | str) -> None:
    """Play a short .wav without waiting. Silent if anything is missing."""
    if not _WIN:
        return
    try:
        import winsound

        if Path(path).is_file():
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
    except Exception:  # noqa: BLE001
        log.debug("could not play %s", path, exc_info=True)
