"""Draw the PetMaker app icon (a little violet sprout blob) into assets/icons.

    .venv\\Scripts\\python.exe tools\\make_icons.py

Writes petmaker.ico (16-256 px, each size rendered from a 1024 px master) and
petmaker.png (256 px, for the tray and window icons).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "icons"
M = 1024
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def _leaf(draw: ImageDraw.ImageDraw, cx: float, cy: float, length: float, width: float, angle: float, fill) -> None:
    pts = []
    for i in range(61):
        t = i / 60 * 2 * math.pi
        x, y = length / 2 * math.cos(t), width / 2 * math.sin(t) * (1 - 0.35 * math.cos(t))
        a = math.radians(angle)
        pts.append((cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)))
    draw.polygon(pts, fill=fill)


def master() -> Image.Image:
    body = Image.new("L", (M, M), 0)
    d = ImageDraw.Draw(body)
    d.ellipse((150, 250, 874, 930), fill=255)
    d.rounded_rectangle((150, 560, 874, 930), radius=200, fill=255)

    top, bottom = (164, 140, 255), (110, 80, 240)
    grad = Image.new("RGBA", (M, M))
    gd = ImageDraw.Draw(grad)
    for y in range(M):
        t = min(1.0, max(0.0, (y - 250) / 680))
        gd.line([(0, y), (M, y)], fill=tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)) + (255,))
    img = Image.new("RGBA", (M, M), (0, 0, 0, 0))
    img.paste(grad, (0, 0), body)

    # Soft rim shade and a glossy highlight.
    shade = ImageChops.subtract(body, body.filter(ImageFilter.GaussianBlur(40)).point(lambda v: 255 if v > 250 else v))
    img = Image.alpha_composite(img, Image.merge("RGBA", [Image.new("L", (M, M), 70)] * 2 + [Image.new("L", (M, M), 170), shade.point(lambda v: v // 3)]))
    hi = Image.new("L", (M, M), 0)
    ImageDraw.Draw(hi).ellipse((270, 330, 520, 500), fill=110)
    hi = ImageChops.multiply(hi.filter(ImageFilter.GaussianBlur(30)), body)
    img = Image.alpha_composite(img, Image.merge("RGBA", [Image.new("L", (M, M), 255)] * 3 + [hi]))

    d = ImageDraw.Draw(img)
    # Sprout.
    d.line([(512, 262), (512, 170)], fill=(46, 182, 125, 255), width=26)
    _leaf(d, 432, 160, 190, 96, -18, (62, 200, 140, 255))
    _leaf(d, 596, 150, 210, 104, 22, (46, 182, 125, 255))
    # Face.
    for ex in (392, 632):
        d.ellipse((ex - 46, 560, ex + 46, 670), fill=(45, 42, 50, 255))
        d.ellipse((ex - 20, 578, ex + 8, 610), fill=(255, 255, 255, 255))
    cheeks = Image.new("RGBA", (M, M), (0, 0, 0, 0))
    cd = ImageDraw.Draw(cheeks)
    for cx in (300, 724):
        cd.ellipse((cx - 62, 680, cx + 62, 740), fill=(255, 138, 101, 150))
    img = Image.alpha_composite(img, cheeks.filter(ImageFilter.GaussianBlur(8)))
    d = ImageDraw.Draw(img)
    d.arc((470, 660, 554, 720), start=20, end=160, fill=(45, 42, 50, 255), width=14)
    return img


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    big = master()
    frames = [big.resize((s, s), Image.Resampling.LANCZOS) for s in ICO_SIZES]
    frames[-1].save(OUT / "petmaker.ico", format="ICO", sizes=[(s, s) for s in ICO_SIZES],
                    append_images=frames[:-1])
    frames[-1].save(OUT / "petmaker.png")
    big.resize((512, 512), Image.Resampling.LANCZOS).save(OUT / "petmaker-512.png")
    print(f"wrote {OUT / 'petmaker.ico'} and petmaker.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
