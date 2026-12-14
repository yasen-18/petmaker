"""Start with Windows: one value in HKCU\\...\\Run (per user, no admin). Never raises."""
from __future__ import annotations

import logging
import sys

from storage import paths

log = logging.getLogger(__name__)

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE = "PetMaker"


def _winreg():
    if sys.platform != "win32":
        return None
    import winreg

    return winreg


def command() -> str:
    return paths.launch_command(["--background"])


def is_enabled() -> bool:
    reg = _winreg()
    if reg is None:
        return False
    try:
        with reg.OpenKey(reg.HKEY_CURRENT_USER, RUN_KEY, 0, reg.KEY_READ) as key:
            value, _ = reg.QueryValueEx(key, VALUE)
            return bool(value)
    except OSError:
        return False


def set_enabled(on: bool) -> bool:
    """Turn starting with Windows on or off; True when it worked."""
    reg = _winreg()
    if reg is None:
        return False
    try:
        with reg.CreateKeyEx(reg.HKEY_CURRENT_USER, RUN_KEY, 0, reg.KEY_SET_VALUE) as key:
            if on:
                reg.SetValueEx(key, VALUE, 0, reg.REG_SZ, command())
            else:
                try:
                    reg.DeleteValue(key, VALUE)
                except FileNotFoundError:
                    pass
        return True
    except OSError as exc:
        log.warning("could not change start-with-Windows: %s", exc)
        return False
