"""Run every sample picture through the loader and cut-out engine and draw a contact sheet.

    .venv\\Scripts\\python.exe tools\\preview_cutouts.py

Writes samples/out/contact_sheet.png and samples/out/report.md. Each row shows
the original, the cut-out on a checkerboard, the cut-out on a dark desktop
colour (a fringe left from the old background shows up here), and the
pixel-art look with the feet anchor marked. Pictures the loader refuses get a
row with the friendly message the person would see.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from appinfo import FriendlyError  # noqa: E402
from imaging import anchor, cutout, loader, model, pixelate  # noqa: E402

SAMPLES = ROOT / "samples"
OUT = SAMPLES / "out"
CELL = 220
LABEL_W = 300
PAD = 10
DARK = (32, 36, 48)


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _checker(w: int, h: int, step: int = 10) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    tile = ((yy // step + xx // step) % 2).astype(bool)
    arr = np.where(tile[..., None], np.array([239, 233, 226], np.uint8), np.array([255, 255, 255], np.uint8))
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def _fit(img: Image.Image, nearest: bool = False) -> Image.Image:
    img = img.copy()
    scale = min(CELL / img.width, CELL / img.height)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    method = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    return img.resize(size, method)


def _on(bg: Image.Image, fg: Image.Image) -> Image.Image:
    cell = bg.copy().convert("RGBA")
    x, y = (CELL - fg.width) // 2, (CELL - fg.height) // 2
    cell.alpha_composite(fg.convert("RGBA"), (x, y))
    return cell.convert("RGB")


def _pixel_cell(cut: Image.Image) -> Image.Image:
    art = pixelate.pixelate(anchor.trim(cut, pad=0), 32)
    a = anchor.find_anchor(art)
    fitted = _fit(art, nearest=True)
    cell = _on(_checker(CELL, CELL), fitted)
    scale = fitted.width / art.width
    ox, oy = (CELL - fitted.width) // 2, (CELL - fitted.height) // 2
    fx, fy = ox + (a.foot_x + 0.5) * scale, oy + (a.foot_y + 1) * scale
    d = ImageDraw.Draw(cell)
    d.line([(fx - 8, fy), (fx + 8, fy)], fill=(255, 60, 60), width=2)
    d.line([(fx, fy - 8), (fx, fy)], fill=(255, 60, 60), width=2)
    return cell


def _alpha_stats(cut: Image.Image) -> tuple[int, int]:
    """(pixels with 0 < alpha < ALPHA_FLOOR, pixels at alpha 0) - the first must be 0."""
    a = np.asarray(cut.getchannel("A"))
    return int(((a > 0) & (a < cutout.ALPHA_FLOOR)).sum()), int((a == 0).sum())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in SAMPLES.iterdir() if p.is_file() and p.suffix.lower() != ".md")
    files += sorted(p for p in (SAMPLES / "tricky").iterdir() if p.is_file())
    seg = model.get_segmenter()
    seg.predict(np.zeros((64, 64, 3), np.uint8))  # warm up so the first timing is fair

    font, small = _font(16), _font(13)
    rows: list[Image.Image] = []
    report = ["# Cut-out contact sheet", "", "| picture | loaded | route | kept | verdict | load s | cut s | dust px | notes |",
              "|---|---|---|---|---|---|---|---|---|"]
    for path in files:
        row = Image.new("RGB", (LABEL_W + 4 * (CELL + PAD) + PAD, CELL + 2 * PAD), (255, 249, 242))
        d = ImageDraw.Draw(row)
        rel = path.relative_to(SAMPLES).as_posix()
        d.text((PAD, PAD), rel, fill=(45, 42, 50), font=font)
        t0 = time.perf_counter()
        try:
            loaded = loader.load_path(path)
        except FriendlyError as exc:
            took = time.perf_counter() - t0
            d.text((PAD, PAD + 28), "refused (friendly):", fill=(255, 138, 101), font=small)
            words, line, y = exc.message.split(), "", PAD + 48
            for w in words:
                if d.textlength(line + " " + w, font=small) > LABEL_W + 3 * CELL:
                    d.text((PAD, y), line, fill=(45, 42, 50), font=small)
                    line, y = w, y + 18
                else:
                    line = (line + " " + w).strip()
            d.text((PAD, y), line, fill=(45, 42, 50), font=small)
            report.append(f"| {rel} | refused | - | - | - | {took:.2f} | - | - | {exc.message} |")
            rows.append(row)
            continue
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        res = cutout.cut_out(loaded.image, segmenter=seg)
        t_cut = time.perf_counter() - t1
        dust, _clear = _alpha_stats(res.image)
        verdict = "ok" if res.looks_ok else f"needs touch-up ({res.problem})"
        info = [
            f"{loaded.original_size[0]}x{loaded.original_size[1]} -> {loaded.image.width}x{loaded.image.height}",
            f"route: {res.method}",
            f"kept {res.kept_fraction * 100:.1f}%  {verdict}",
            f"load {t_load:.2f}s  cut {t_cut:.2f}s",
            f"name: {loaded.name}",
        ] + [n[:44] for n in loaded.notes]
        for i, text in enumerate(info):
            colour = (46, 182, 125) if (i == 2 and res.looks_ok) else (255, 138, 101) if i == 2 else (122, 115, 128)
            d.text((PAD, PAD + 26 + i * 19), text, fill=colour, font=small)

        cut = anchor.trim(res.image, pad=2) if res.kept_fraction > 0 else res.image
        cells = [
            _on(_checker(CELL, CELL), _fit(loaded.image, nearest=loaded.upscaled)),
            _on(_checker(CELL, CELL), _fit(cut, nearest=loaded.upscaled)),
            _on(Image.new("RGB", (CELL, CELL), DARK), _fit(cut, nearest=loaded.upscaled)),
        ]
        try:
            cells.append(_pixel_cell(res.image))
        except Exception as exc:  # pixelate refuses an empty cut-out
            blank = Image.new("RGB", (CELL, CELL), (230, 230, 230))
            ImageDraw.Draw(blank).text((10, 10), f"no pixel art:\n{type(exc).__name__}", fill=(0, 0, 0), font=small)
            cells.append(blank)
        for i, c in enumerate(cells):
            row.paste(c, (LABEL_W + PAD + i * (CELL + PAD), PAD))
        notes = "; ".join(loaded.notes) or ""
        report.append(
            f"| {rel} | {loaded.image.width}x{loaded.image.height} | {res.method} | {res.kept_fraction * 100:.1f}% | "
            f"{verdict} | {t_load:.2f} | {t_cut:.2f} | {dust} | {notes} |"
        )
        rows.append(row)
        print(f"{rel:32} {res.method:17} kept {res.kept_fraction * 100:5.1f}%  {verdict:28} load {t_load:.2f}s cut {t_cut:.2f}s dust {dust}")

    header = Image.new("RGB", (rows[0].width, 34), (255, 249, 242))
    hd = ImageDraw.Draw(header)
    for i, title in enumerate(("original", "cut-out", "on a dark desktop", "pixel look (red = feet)")):
        hd.text((LABEL_W + PAD + i * (CELL + PAD), 8), title, fill=(124, 92, 255), font=font)
    sheet = Image.new("RGB", (rows[0].width, header.height + sum(r.height for r in rows)), (255, 249, 242))
    sheet.paste(header, (0, 0))
    y = header.height
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(OUT / "contact_sheet.png")
    (OUT / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'contact_sheet.png'} ({sheet.width}x{sheet.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
