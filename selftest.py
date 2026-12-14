"""Headless check that a built PetMaker works: `PetMaker.exe --selftest report.json`.

Runs the real pipeline (AI model, cut-out, rendering, the pet library) on
pictures drawn here, in a throwaway data folder, without opening any window.
Exit code 0 = everything works. Used by build.bat after every build.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Callable


def _synthetic_photo(w: int = 640, h: int = 480):
    """A soft-lit 'photo': a shaded ball on a two-tone background with noise."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wall = np.stack([200 - yy * 0.08, 190 - yy * 0.06, 175 - yy * 0.05], axis=-1)
    table = np.stack([150 + 0 * yy, 110 + 0 * yy, 80 + 0 * yy], axis=-1)
    img = np.where((yy > h * 0.62)[..., None], table, wall)
    cx, cy, r = w * 0.5, h * 0.5, h * 0.22
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    inside = d < 1.0
    nz = np.sqrt(np.clip(1.0 - d ** 2, 0, 1))
    light = np.clip(0.25 + 0.75 * (nz * 0.8 + (cx - xx) / r * 0.2 + (cy - yy) / r * 0.3), 0, 1.2)
    ball = np.stack([60 + 180 * light, 90 + 120 * light, 200 + 40 * light], axis=-1)
    img = np.where(inside[..., None], ball, img)
    img = img + rng.normal(0, 3.0, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype("uint8"), "RGB").convert("RGBA")


def _synthetic_cartoon(w: int = 300, h: int = 360):
    """A flat cartoon blob with a dark outline on a teal background."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (w, h), (40, 170, 170, 255))
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 240, 340), fill=(250, 250, 250, 255), outline=(30, 25, 35, 255), width=8)
    d.ellipse((115, 150, 135, 175), fill=(30, 25, 35, 255))
    d.ellipse((165, 150, 185, 175), fill=(30, 25, 35, 255))
    return img


def run(report_path: Path) -> int:
    home = Path(tempfile.mkdtemp(prefix="petmaker-selftest-"))
    os.environ["PETMAKER_HOME"] = str(home)  # never touch the person's real pets
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    report: dict = {"ok": False, "checks": {}}
    try:
        from appinfo import VERSION
        from storage import paths

        report.update(version=VERSION, frozen=paths.is_frozen(), python=platform.python_version(),
                      windows=platform.platform())
        state: dict = {}

        def check(name: str, fn: Callable[[], object]) -> None:
            start = time.perf_counter()
            try:
                detail = fn()
                report["checks"][name] = {"ok": True, "ms": round((time.perf_counter() - start) * 1000),
                                          "detail": detail}
            except BaseException as exc:  # noqa: BLE001 - every failure goes into the report
                report["checks"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                                          "trace": traceback.format_exc(limit=6)}

        def qt() -> str:
            from PySide6 import __version__ as pyside_version
            from PySide6.QtWidgets import QApplication

            state["app"] = QApplication.instance() or QApplication([])
            return pyside_version

        def assets() -> list[str]:
            needed = [paths.model_file(), paths.resource("icons", "petmaker.ico")]
            missing = [str(p) for p in needed if not p.is_file()]
            if missing:
                raise FileNotFoundError(", ".join(missing))
            return sorted(p.name for p in paths.resource("sounds").glob("*.wav"))

        def ai_model() -> str:
            import numpy as np

            from imaging.model import get_segmenter

            seg = get_segmenter()
            if not seg.load() or not seg.available:
                raise RuntimeError("model did not load")
            out = seg.predict(np.zeros((64, 48, 3), dtype=np.uint8) + 128)
            if out.shape != (64, 48):
                raise RuntimeError(f"unexpected mask shape {out.shape}")
            return "u2netp ok"

        def cut_photo() -> dict:
            from imaging.cutout import cut_out

            res = cut_out(_synthetic_photo())
            state["cutout"] = res.image
            return {"method": res.method, "kept": round(res.kept_fraction, 3), "looks_ok": res.looks_ok}

        def cut_cartoon() -> dict:
            from imaging.cutout import cut_out

            res = cut_out(_synthetic_cartoon())
            if res.method not in ("plain-background", "ai"):
                raise RuntimeError(f"unexpected method {res.method}")
            state.setdefault("cutout", res.image)
            return {"method": res.method, "kept": round(res.kept_fraction, 3)}

        def render() -> dict:
            from PySide6.QtCore import QPointF, Qt
            from PySide6.QtGui import QImage, QPainter

            from engine.pose import Pose
            from engine.renderer import PetSprite

            info = {}
            for pixel in (False, True):
                sprite = PetSprite(state["cutout"], 112, pixel, 32, 1.0, False)
                canvas = QImage(400, 400, QImage.Format.Format_ARGB32_Premultiplied)
                canvas.fill(Qt.GlobalColor.transparent)
                painter = QPainter(canvas)
                sprite.paint(painter, QPointF(200, 360), Pose(sy=1.02, rot=3.0))
                painter.end()
                opaque = sum(1 for y in range(0, 400, 4) for x in range(0, 400, 4) if canvas.pixelColor(x, y).alpha() > 0)
                if opaque == 0:
                    raise RuntimeError("nothing was drawn")
                info["pixel" if pixel else "smooth"] = opaque
            return info

        def library() -> int:
            from storage.library import PetLibrary

            lib = PetLibrary()
            rec = lib.create("Selftest", state["cutout"])
            count = len(lib.list())
            if lib.get(rec.id) is None or not lib.delete(rec.id):
                raise RuntimeError("library round trip failed")
            return count

        for name, fn in (("qt", qt), ("assets", assets), ("ai_model", ai_model), ("cutout_photo", cut_photo),
                         ("cutout_cartoon", cut_cartoon), ("render", render), ("library", library)):
            if name in ("render", "library") and "cutout" not in state:
                report["checks"][name] = {"ok": False, "error": "skipped: no cut-out"}
                continue
            check(name, fn)
        report["ok"] = all(c.get("ok") for c in report["checks"].values())
    except BaseException as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["trace"] = traceback.format_exc(limit=8)
    finally:
        shutil.rmtree(home, ignore_errors=True)
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except OSError:
        pass
    if sys.stdout is not None and not getattr(sys, "frozen", False):
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report.get("ok") else 1
