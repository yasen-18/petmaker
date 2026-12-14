"""App settings, stored as JSON in the data folder. Never raises."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields

from storage import paths

log = logging.getLogger(__name__)

DEFAULT_LINES: list[str] = [
    "Hi there!",
    "You're doing great.",
    "Time for a little stretch?",
    "Don't forget to drink some water.",
    "I'm right here if you need me.",
    "What a cosy day.",
    "Take a deep breath with me.",
]
MAX_LINES = 30
MAX_LINE_LENGTH = 80


@dataclass
class AppSettings:
    start_with_windows: bool = False
    always_on_top: bool = True
    quiet_mode: bool = False  # breathing only, no wandering
    fullscreen_friendly: bool = True
    speech_bubbles: bool = False
    bubble_lines: list[str] = field(default_factory=lambda: list(DEFAULT_LINES))
    sounds: bool = False
    welcomed: bool = False  # the first-run tray hint was shown


def _clean_lines(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    lines = []
    for item in value[: MAX_LINES * 2]:
        if isinstance(item, str):
            text = " ".join(item.split())[:MAX_LINE_LENGTH]
            if text:
                lines.append(text)
    return lines[:MAX_LINES]


def from_dict(data: object) -> AppSettings:
    """Settings from parsed JSON; anything missing or invalid keeps its default, field by field."""
    s = AppSettings()
    if not isinstance(data, dict):
        return s
    for f in fields(AppSettings):
        if f.name not in data:
            continue
        value = data[f.name]
        if f.name == "bubble_lines":
            lines = _clean_lines(value)
            if lines is not None:
                s.bubble_lines = lines
        elif isinstance(value, bool):
            setattr(s, f.name, value)
        else:
            log.warning("settings: ignoring invalid %s=%r", f.name, value)
    return s


def load_settings() -> AppSettings:
    path = paths.settings_file()
    try:
        if not path.exists():
            return AppSettings()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("settings file is not an object")
        return from_dict(data)
    except Exception as exc:  # noqa: BLE001 - a broken settings file must never stop the app
        log.warning("settings file unreadable (%s); starting with defaults", exc)
        try:
            path.replace(path.with_name(path.stem + ".bad.json"))
        except OSError:
            pass
        return AppSettings()


def save_settings(s: AppSettings) -> bool:
    path = paths.settings_file()
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(asdict(s), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError as exc:
        log.warning("could not save settings: %s", exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False
