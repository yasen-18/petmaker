"""Live check on the real desktop (developer tool, ~25 seconds).

    .venv\\Scripts\\python.exe tools\\live_pet.py [OUT_DIR]

Shows two pets in the bottom-right corner, drives them through code (it never
moves your mouse), and writes OUT_DIR/live_report.json plus screenshots:
- click-through, as Windows itself sees it (WindowFromPoint on a transparent
  and an opaque pixel of the pet window),
- CPU use while the pets rest, and while they play,
- screenshots of landing, a click jump, sleeping, a spin and a drag.
"""
from __future__ import annotations

import ctypes
import json
import logging
import random
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from engine import personality, winapi  # noqa: E402
from engine.pet_window import EngineOptions, PetLook, PetWindow  # noqa: E402
from imaging import cutout, loader  # noqa: E402
from imaging.convert import qimage_to_pil  # noqa: E402

user32 = ctypes.WinDLL("user32")
user32.WindowFromPoint.argtypes = [wintypes.POINT]
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
user32.GetAncestor.restype = wintypes.HWND
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]


def hit_test(win: PetWindow) -> dict:
    """Ask Windows which window is under an opaque and a transparent pixel of the pet."""
    hwnd = int(win.winId())
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    alpha = np.asarray(qimage_to_pil(win.grab().toImage()))[..., 3]
    scale = (rect.right - rect.left) / alpha.shape[1]
    ys, xs = np.nonzero(alpha == 255)
    mid = len(xs) // 2
    opaque = (rect.left + int(xs[mid] * scale), rect.top + int(ys[mid] * scale))
    clear_ys, clear_xs = np.nonzero(alpha == 0)
    corner = (rect.left + int(clear_xs[0] * scale), rect.top + int(clear_ys[0] * scale))

    def owner(pt: tuple[int, int]) -> int:
        h = user32.WindowFromPoint(wintypes.POINT(*pt))
        return int(user32.GetAncestor(h, 2) or 0) if h else 0  # GA_ROOT

    return {
        "pet_hwnd": hwnd,
        "opaque_point": opaque,
        "opaque_hits_pet": owner(opaque) == hwnd,
        "transparent_point": corner,
        "transparent_passes_through": owner(corner) != hwnd,
    }


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "samples" / "out" / "live"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    mochi = loader.load_path(ROOT / "samples" / "01_transparent_pet.png").image
    bird = cutout.cut_out(loader.load_path(ROOT / "samples" / "02_cartoon_on_color.png").image).image
    screen = QGuiApplication.primaryScreen()
    g = screen.availableGeometry()
    floor = g.y() + g.height()
    calm = EngineOptions(quiet_mode=True, speech_bubbles=True, bubble_lines=["Hi! I'm Peach."])
    a = PetWindow("a", mochi, PetLook("Peach", 112), personality.get("calm"), calm,
                  position={"x": g.x() + g.width() - 110.0, "y": float(floor)}, rng=random.Random(1))
    # Both rest calmly first (the CPU figure for resting pets), then Robin plays.
    b = PetWindow("b", bird, PetLook("Robin", 112), personality.get("calm"), EngineOptions(quiet_mode=True),
                  position={"x": g.x() + g.width() - 330.0, "y": float(floor)}, rng=random.Random(2))
    pets = [a, b]
    report: dict = {"screen": screen.name(), "dpr": screen.devicePixelRatio(), "available": [g.x(), g.y(), g.width(), g.height()]}
    t0 = time.monotonic()
    cpu: dict = {}

    def shot(name: str) -> None:
        left = g.x() + g.width() - 640
        top = floor - 420
        pm = screen.grabWindow(0, left - screen.geometry().x(), top - screen.geometry().y(), 640, 420)
        pm.save(str(out / f"{name}.png"))
        report.setdefault("shots", []).append(name)

    def at(seconds: float, fn) -> None:
        QTimer.singleShot(int(seconds * 1000), fn)

    def cpu_start(key: str) -> None:
        cpu[key] = (time.process_time(), time.monotonic())

    def cpu_stop(key: str) -> None:
        c0, w0 = cpu[key]
        report[f"cpu_percent_{key}"] = round(100.0 * (time.process_time() - c0) / (time.monotonic() - w0), 2)

    for pet in pets:
        pet.start(drop_in=True)
    at(2.5, lambda: shot("1_landed"))
    at(2.7, lambda: report.update(hit_peach=hit_test(a), hit_robin=hit_test(b)))
    at(3.0, lambda: cpu_start("resting"))
    at(11.0, lambda: cpu_stop("resting"))
    at(11.0, lambda: report.update(timer_ms_resting=[p._timer.interval() for p in pets]))
    at(11.1, lambda: (b.set_options(EngineOptions(quiet_mode=False)), b.set_personality(personality.get("playful"))))
    at(11.2, lambda: b.controller.click(time.monotonic()))
    at(11.45, lambda: shot("2_click_jump"))
    at(11.5, lambda: a.overlay.say("Hi! I'm Peach.", a._head_top()))
    at(12.0, lambda: shot("3_speech_bubble"))
    at(12.5, lambda: a.sleep_now())
    at(16.5, lambda: (shot("4_sleeping"), report.update(peach_state_when_sleep_shot=a.controller.state.name,
                                                        peach_dim=round(a._pose.dim, 2))))
    at(17.0, lambda: b.controller.double_click(time.monotonic()))
    at(17.45, lambda: shot("5_spin"))
    at(17.0, lambda: cpu_start("playing"))

    def drag() -> None:
        fx, fy = b.controller.foot
        start = time.monotonic()
        b.controller.drag_begin((0.0, -80.0), start)
        b._kick()

        def step() -> None:
            t = time.monotonic() - start
            if t < 1.2:
                b.controller.drag_to((fx - 260 * t, fy - 80 - 220 * min(t, 0.5) + 60 * max(0.0, t - 0.5)), time.monotonic())
                QTimer.singleShot(16, step)
            else:
                b.controller.drag_end(time.monotonic())

        step()

    at(19.5, drag)
    at(20.3, lambda: shot("6_dragging"))
    at(22.5, lambda: shot("7_after_throw"))
    at(23.0, lambda: cpu_stop("playing"))

    def finish() -> None:
        report["fullscreen_monitor_now"] = winapi.fullscreen_monitor()
        report["feet"] = {p.pet_id: p.feet_position() for p in pets}
        report["seconds"] = round(time.monotonic() - t0, 1)
        (out / "live_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        for p in pets:
            p.dispose()
        app.quit()

    at(24.0, finish)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
