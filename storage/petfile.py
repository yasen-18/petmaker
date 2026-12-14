"""Share a pet as one ".pet" file (a zip) and bring one back in.

Only the finished pet travels: pet.json, cutout.png, thumb.png and any
sheets. The original picture (which may show a room, people, a desk...) stays
on this computer. Import treats the file as hostile: size caps, a whitelist of
names, every picture decoded and size-checked, JSON validated field by field.
"""
from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from pathlib import Path

from PIL import Image

from appinfo import FriendlyError
from storage.library import PetLibrary, PetRecord, record_from_json

log = logging.getLogger(__name__)

MAX_FILE = 50 * 1024 * 1024
MAX_TOTAL = 150 * 1024 * 1024
MAX_ENTRIES = 64
MAX_JSON = 256 * 1024
MAX_SIDE = 4096
_ALLOWED = re.compile(r"^(pet\.json|cutout\.png|thumb\.png|sheets/[a-z0-9_-]{1,32}\.png)$")
NOT_A_PET = "That doesn't look like a PetMaker pet file."


def export_pet(lib: PetLibrary, pet_id: str, dest: Path) -> None:
    rec = lib.get(pet_id)
    if rec is None:
        raise FriendlyError("I couldn't find that pet any more.")
    data = rec.to_json()
    data.pop("position", None)  # a spot on this screen means nothing elsewhere
    data["running"] = True
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("pet.json", json.dumps(data, indent=2, ensure_ascii=False))
            z.write(rec.folder / "cutout.png", "cutout.png")
            if (rec.folder / "thumb.png").is_file():
                z.write(rec.folder / "thumb.png", "thumb.png")
            for info in rec.sheets.values():
                sheet = rec.folder / info["file"]
                if sheet.is_file():
                    z.write(sheet, info["file"])
        tmp.replace(dest)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise FriendlyError("I couldn't save the pet file there. Please try another folder.", detail=repr(exc)) from exc


def _picture(raw: bytes, name: str) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != "PNG" or im.width * im.height > MAX_SIDE * MAX_SIDE or max(im.size) > MAX_SIDE:
                raise ValueError(f"{name}: not a sensible PNG")
            im.load()
            return im.convert("RGBA")
    except Exception as exc:  # noqa: BLE001
        raise FriendlyError(NOT_A_PET, detail=f"{name}: {exc!r}") from exc


def import_pet(lib: PetLibrary, src: Path) -> PetRecord:
    src = Path(src)
    try:
        size = src.stat().st_size
    except OSError as exc:
        raise FriendlyError("I couldn't open that file.", detail=repr(exc)) from exc
    if size > MAX_FILE:
        raise FriendlyError("That pet file is too big for me.")
    try:
        with zipfile.ZipFile(src) as z:
            infos = z.infolist()
            if len(infos) > MAX_ENTRIES or sum(i.file_size for i in infos) > MAX_TOTAL:
                raise FriendlyError("That pet file is too big for me.")
            files: dict[str, bytes] = {}
            for info in infos:
                if info.is_dir():
                    continue
                if not _ALLOWED.match(info.filename):
                    log.info("pet import: ignoring %r", info.filename)
                    continue
                files[info.filename] = z.read(info)
    except FriendlyError:
        raise
    except (zipfile.BadZipFile, OSError, ValueError, RuntimeError, NotImplementedError) as exc:
        raise FriendlyError(NOT_A_PET, detail=repr(exc)) from exc
    if "pet.json" not in files or "cutout.png" not in files or len(files["pet.json"]) > MAX_JSON:
        raise FriendlyError(NOT_A_PET)
    try:
        data = json.loads(files["pet.json"].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise FriendlyError(NOT_A_PET, detail=repr(exc)) from exc
    if not isinstance(data, dict):
        raise FriendlyError(NOT_A_PET)
    cutout = _picture(files["cutout.png"], "cutout.png")
    if cutout.getchannel("A").getbbox() is None:
        raise FriendlyError(NOT_A_PET, detail="empty cut-out")
    sheets = {k: v for k, v in files.items() if k.startswith("sheets/")}
    for name, raw in sheets.items():
        _picture(raw, name)
    clean = record_from_json(data, "x", Path())
    fields = {
        "personality": clean.personality, "size": clean.size, "pixel_art": clean.pixel_art,
        "pixel_detail": clean.pixel_detail, "faces_left": clean.faces_left,
    }
    rec = lib.create(clean.name, cutout, **fields)
    if sheets:
        kept = {}
        (rec.folder / "sheets").mkdir(exist_ok=True)
        for mood, info in clean.sheets.items():
            raw = sheets.get(info["file"])
            if raw is not None:
                (rec.folder / info["file"]).write_bytes(raw)
                kept[mood] = info
        rec.sheets = kept
        lib.save(rec)
    log.info("imported pet %s (%s)", rec.id, rec.name)
    return rec
