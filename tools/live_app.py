"""Live check of the whole app on the real desktop (developer tool, ~15 s).

    .venv\\Scripts\\python.exe tools\\live_app.py [OUT_DIR] [PICTURE]

Uses a throwaway data folder and never touches the registry. Drives the
wizard in code (it never moves your mouse), creates a pet, opens My Pets and
Settings, and saves real screen captures plus live_app.json to OUT_DIR.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["PETMAKER_HOME"] = tempfile.mkdtemp(prefix="petmaker-live-")

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "samples" / "out" / "live_app"
    picture = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "samples" / "02_cartoon_on_color.png"
    out.mkdir(parents=True, exist_ok=True)
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    qapp = QApplication(sys.argv)
    qapp.setQuitOnLastWindowClosed(False)
    from storage import autostart, logs

    logs.setup_logging()
    no_registry = mock.patch.object(autostart, "_winreg", return_value=None)
    no_registry.start()
    from imaging import model
    from ui import theme
    from ui.app import PetMakerApp

    theme.apply_theme(qapp)
    model.warm_up_async()
    app = PetMakerApp(qapp)
    report: dict = {"picture": picture.name}
    t0 = time.monotonic()

    def capture(w, name: str) -> None:
        screen = w.screen() or QGuiApplication.primaryScreen()
        g = w.frameGeometry()
        sg = screen.geometry()
        screen.grabWindow(0, g.x() - sg.x(), g.y() - sg.y(), g.width(), g.height()).save(str(out / f"{name}.png"))
        report.setdefault("captures", []).append(name)

    def wait_for(cond, then, limit: float = 20.0) -> None:
        start = time.monotonic()

        def poll() -> None:
            if cond():
                then()
            elif time.monotonic() - start > limit:
                report["timeout"] = getattr(then, "__name__", "?")
                finish()
            else:
                QTimer.singleShot(50, poll)

        poll()

    def at_preview() -> None:
        wiz = app.wizard
        report["seconds_to_preview"] = round(time.monotonic() - t0, 2)
        report["page"] = type(wiz.stack.currentWidget()).__name__
        QTimer.singleShot(600, lambda: (capture(wiz, "1_preview"), QTimer.singleShot(100, create)))

    def create() -> None:
        wiz = app.wizard
        if wiz.stack.currentWidget() is wiz.editor:
            wiz.editor.ok.click()
        wiz.preview.ok.click()
        wiz.personality.name.setText("Robin")
        QTimer.singleShot(400, lambda: capture(wiz, "2_personality"))
        QTimer.singleShot(700, lambda: (wiz.personality.create_button.click(), after_create()))

    def after_create() -> None:
        report["seconds_to_pet"] = round(time.monotonic() - t0, 2)
        report["pets_running"] = len(app.manager.windows)

        def corner() -> None:
            screen = QGuiApplication.primaryScreen()
            g = screen.availableGeometry()
            screen.grabWindow(0, g.width() - 500, g.height() - 360, 500, 360).save(str(out / "3_pet_landed.png"))
            report.setdefault("captures", []).append("3_pet_landed")
            app.open_library()
            QTimer.singleShot(700, lambda: (capture(app.library_window, "4_my_pets"), app.open_settings(),
                                            QTimer.singleShot(700, lambda: (capture(app.settings_window, "5_settings"),
                                                                            finish()))))

        QTimer.singleShot(2500, corner)

    def finish() -> None:
        report["seconds"] = round(time.monotonic() - t0, 1)
        (out / "live_app.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        app.quit()

    app.start(background=False, picture=picture)
    wait_for(lambda: app.wizard is not None and app.wizard.stack.currentWidget() in (app.wizard.preview, app.wizard.editor),
             at_preview)
    code = qapp.exec()
    no_registry.stop()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
