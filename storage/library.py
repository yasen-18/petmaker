"""The user's pets on disk: one folder per pet under the data folder.

pets/<id>/pet.json, cutout.png (RGBA, trimmed, <= 1024 px), thumb.png
(128x128), and for touching up later source.png (the picture) + edit.png (the
un-trimmed cut-out), both the same size, <= 1024 px. A broken pet is skipped
and logged, never fatal.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path

from PIL import Image

from appinfo import FriendlyError
from imaging import anchor
from storage import paths

log = logging.getLogger(__name__)

PERSONALITIES = ("calm", "playful", "sleepy", "curious")
SIZES = {"tiny": 56, "small": 80, "medium": 112, "large": 160}  # on-screen character height, logical px
# The pixel-art look: how many screen pixels (each way) one art pixel takes. Bigger
# pets get more art pixels, not bigger ones, so a large pet keeps more detail.
PIXEL_DETAIL = {"fine": 2, "normal": 3, "chunky": 4}
FORMAT = 1
CUTOUT_SIDE = 1024
SOURCE_SIDE = 1024  # source.png and edit.png (same size, so they line up)
THUMB = 128
NAME_LENGTH = 24
DEFAULT_NAME = "My pet"
_ID = re.compile(r"^[a-f0-9]{8,32}$")
_SHEET = re.compile(r"^sheets/[a-z0-9_-]{1,32}\.png$")


@dataclass
class PetRecord:
    id: str
    name: str
    personality: str = "calm"
    size: str = "medium"
    pixel_art: bool = False
    pixel_detail: str = "fine"  # a PIXEL_DETAIL key
    faces_left: bool = False  # the picture looks left (so "facing right" = mirrored)
    running: bool = True  # shown on the desktop
    position: dict | None = None  # {"x", "y", "screen"}: feet point, global logical px
    created: str = ""  # ISO time
    sheets: dict = field(default_factory=dict)  # mood -> {"file", "frames", "fps"}
    folder: Path = field(default=Path(), compare=False, repr=False)  # not serialised

    @property
    def pixel_grid(self) -> int:
        """Rows of art pixels in the pixel-art look, for this size and detail."""
        return pixel_rows(self.size, self.pixel_detail)

    def to_json(self) -> dict:
        data = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "folder"}
        data["format"] = FORMAT
        return data

    @property
    def height_px(self) -> int:
        return SIZES.get(self.size, SIZES["medium"])


def clean_name(raw: object) -> str:
    text = " ".join(str(raw or "").split())[:NAME_LENGTH].strip()
    return text or DEFAULT_NAME


def _clean_position(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    try:
        x, y = float(value["x"]), float(value["y"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)) or abs(x) > 1e6 or abs(y) > 1e6:
        return None
    screen = value.get("screen")
    return {"x": x, "y": y, "screen": screen if isinstance(screen, str) else ""}


def _clean_sheets(value: object) -> dict:
    if not isinstance(value, dict):
        return {}
    out = {}
    for mood, info in list(value.items())[:16]:
        if not (isinstance(mood, str) and re.fullmatch(r"[a-z0-9_-]{1,32}", mood) and isinstance(info, dict)):
            continue
        file = info.get("file")
        frames, fps = info.get("frames"), info.get("fps")
        if not (isinstance(file, str) and _SHEET.match(file)):
            continue
        if not (isinstance(frames, int) and 1 <= frames <= 64):
            continue
        if not (isinstance(fps, (int, float)) and 1 <= fps <= 30):
            continue
        out[mood] = {"file": file, "frames": frames, "fps": float(fps)}
    return out


def pixel_rows(size: str, detail: str) -> int:
    """Art-pixel rows (outline excluded) that make a pet of ``size`` with
    art pixels of ``detail``: e.g. a medium pet in fine detail is 54 + 2 rows
    of 2 x 2 screen pixels, 112 px tall."""
    height = SIZES.get(size, SIZES["medium"])
    return max(10, round(height / PIXEL_DETAIL.get(detail, PIXEL_DETAIL["fine"])) - 2)


def record_from_json(data: object, pet_id: str, folder: Path) -> PetRecord:
    """A record from pet.json contents; invalid fields fall back to defaults one by one."""
    d = data if isinstance(data, dict) else {}
    rec = PetRecord(id=pet_id, name=clean_name(d.get("name")), folder=folder)
    if d.get("personality") in PERSONALITIES:
        rec.personality = d["personality"]
    if d.get("size") in SIZES:
        rec.size = d["size"]
    for flag in ("pixel_art", "faces_left", "running"):
        if isinstance(d.get(flag), bool):
            setattr(rec, flag, d[flag])
    if d.get("pixel_detail") in PIXEL_DETAIL:  # (files from 1.0.0 had a fixed "pixel_grid": ignored)
        rec.pixel_detail = d["pixel_detail"]
    rec.position = _clean_position(d.get("position"))
    if isinstance(d.get("created"), str):
        rec.created = d["created"][:40]
    rec.sheets = _clean_sheets(d.get("sheets"))
    return rec


def _fit(img: Image.Image, side: int) -> Image.Image:
    if max(img.size) <= side:
        return img
    scale = side / max(img.size)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    if img.mode == "RGBA":
        return img.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
    return img.resize(size, Image.Resampling.LANCZOS)


def make_thumb(cutout: Image.Image) -> Image.Image:
    img = anchor.trim(cutout.convert("RGBA"), pad=0)
    img = _fit(img, THUMB - 8)
    if max(img.size) < THUMB // 2:  # tiny pixel art: grow it crisply
        k = max(1, (THUMB - 8) // max(img.size))
        img = img.resize((img.width * k, img.height * k), Image.Resampling.NEAREST)
    thumb = Image.new("RGBA", (THUMB, THUMB), (0, 0, 0, 0))
    thumb.alpha_composite(img, ((THUMB - img.width) // 2, (THUMB - img.height) // 2))
    return thumb


def _atomic_png(img: Image.Image, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    img.save(tmp, "PNG", optimize=False)
    os.replace(tmp, path)


class PetLibrary:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else paths.pets_dir()
        self.root.mkdir(parents=True, exist_ok=True)

    # -- reading ---------------------------------------------------------------

    def list(self) -> list[PetRecord]:
        pets = []
        try:
            folders = sorted(p for p in self.root.iterdir() if p.is_dir())
        except OSError as exc:
            log.warning("could not read the pets folder: %s", exc)
            return []
        for folder in folders:
            rec = self._read(folder)
            if rec is not None:
                pets.append(rec)
        pets.sort(key=lambda r: (r.created, r.id))
        return pets

    def get(self, pet_id: str) -> PetRecord | None:
        if not _ID.match(str(pet_id)):
            return None
        folder = self.root / pet_id
        return self._read(folder) if folder.is_dir() else None

    def _read(self, folder: Path) -> PetRecord | None:
        if not _ID.match(folder.name):
            return None
        try:
            data = json.loads((folder / "pet.json").read_text(encoding="utf-8"))
            if not (folder / "cutout.png").is_file():
                raise FileNotFoundError("cutout.png is missing")
            return record_from_json(data, folder.name, folder)
        except Exception as exc:  # noqa: BLE001 - one broken pet must not hide the others
            log.warning("skipping broken pet %s: %s", folder.name, exc)
            return None

    def load_cutout(self, rec: PetRecord) -> Image.Image | None:
        return self._load_png(rec.folder / "cutout.png")

    def load_source(self, rec: PetRecord) -> Image.Image | None:
        return self._load_png(rec.folder / "source.png")

    def load_edit_pair(self, rec: PetRecord) -> tuple[Image.Image, Image.Image] | None:
        """(picture, un-trimmed cut-out), the same size, for the touch-up brush; None if not kept."""
        source, edit = self._load_png(rec.folder / "source.png"), self._load_png(rec.folder / "edit.png")
        if source is None or edit is None or source.size != edit.size:
            return None
        return source, edit

    def can_touch_up(self, rec: PetRecord) -> bool:
        return (rec.folder / "source.png").is_file() and (rec.folder / "edit.png").is_file()

    def thumb_path(self, rec: PetRecord) -> Path:
        return rec.folder / "thumb.png"

    @staticmethod
    def _load_png(path: Path) -> Image.Image | None:
        try:
            with Image.open(path) as im:
                if im.width * im.height > 4096 * 4096:
                    raise ValueError("picture too large")
                return im.convert("RGBA")
        except Exception as exc:  # noqa: BLE001
            log.warning("could not load %s: %s", path, exc)
            return None

    # -- writing ---------------------------------------------------------------

    def unique_name(self, wanted: str, ignore_id: str | None = None) -> str:
        base = clean_name(wanted)
        taken = {r.name.casefold() for r in self.list() if r.id != ignore_id}
        if base.casefold() not in taken:
            return base
        n = 2
        while True:
            suffix = f" {n}"
            candidate = base[: NAME_LENGTH - len(suffix)].rstrip() + suffix
            if candidate.casefold() not in taken:
                return candidate
            n += 1

    def create(self, name: str, cutout: Image.Image, source: Image.Image | None = None, **fields_: object) -> PetRecord:
        pet_id = uuid.uuid4().hex[:12]
        folder = self.root / pet_id
        unique = self.unique_name(name)  # before the new folder exists, so list() doesn't see it half-made
        try:
            folder.mkdir(parents=True)
            trimmed = anchor.trim(cutout.convert("RGBA"), pad=2)
            _atomic_png(_fit(trimmed, CUTOUT_SIDE), folder / "cutout.png")
            if source is not None and source.size == cutout.size:
                _atomic_png(_fit(source.convert("RGBA"), SOURCE_SIDE), folder / "source.png")
                _atomic_png(_fit(cutout.convert("RGBA"), SOURCE_SIDE), folder / "edit.png")
            _atomic_png(make_thumb(trimmed), folder / "thumb.png")
            data = {**fields_, "name": unique, "created": datetime.now().isoformat(timespec="seconds")}
            rec = record_from_json(data, pet_id, folder)
            if not self.save(rec):
                raise OSError("could not write pet.json")
            return rec
        except Exception as exc:
            shutil.rmtree(folder, ignore_errors=True)
            log.exception("could not create a pet")
            raise FriendlyError(
                "I couldn't save your pet. Please check there's some free space on your computer and try again.",
                detail=repr(exc),
            ) from exc

    def save(self, rec: PetRecord) -> bool:
        path = rec.folder / "pet.json"
        tmp = path.with_name("pet.json.tmp")
        try:
            tmp.write_text(json.dumps(rec.to_json(), indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
            return True
        except OSError as exc:
            log.warning("could not save pet %s: %s", rec.id, exc)
            return False

    def update_cutout(self, rec: PetRecord, cutout: Image.Image) -> bool:
        """A touched-up cut-out; when it matches source.png's size it is kept for the next touch-up too."""
        try:
            pair = self.load_edit_pair(rec)
            if pair is not None and pair[0].size == cutout.size:
                _atomic_png(cutout.convert("RGBA"), rec.folder / "edit.png")
            trimmed = anchor.trim(cutout.convert("RGBA"), pad=2)
            _atomic_png(_fit(trimmed, CUTOUT_SIDE), rec.folder / "cutout.png")
            _atomic_png(make_thumb(trimmed), rec.folder / "thumb.png")
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("could not update the picture of %s: %s", rec.id, exc)
            return False

    def delete(self, pet_id: str) -> bool:
        if not _ID.match(str(pet_id)):
            return False
        folder = self.root / pet_id
        try:
            shutil.rmtree(folder)
            return True
        except FileNotFoundError:
            return True
        except OSError as exc:
            log.warning("could not delete pet %s: %s", pet_id, exc)
            return False
