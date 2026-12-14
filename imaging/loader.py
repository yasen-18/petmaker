"""Turn whatever picture someone hands us into a clean RGBA working image.

A file, dropped or pasted bytes, or a QImage from the clipboard all come
through here. The content decides, not the file name: a JPEG called "cat.png"
still loads. The result is RGBA, turned upright (EXIF orientation), the first
frame of an animation, and fits within MAX_SIDE. Tiny pictures (often pixel
art) are enlarged by a whole factor so their pixels stay crisp.

The load_* functions raise nothing but appinfo.FriendlyError: its message is
safe to show as-is, while the technical detail only goes to the log.
"""
from __future__ import annotations

import io
import logging
import math
import os
import re
import stat
import threading
import unicodedata
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
from PIL import ExifTags, Image, UnidentifiedImageError

from appinfo import FriendlyError

if TYPE_CHECKING:
    from PySide6.QtGui import QImage, QPixmap

log = logging.getLogger(__name__)

__all__ = [
    "SUPPORTED_EXTS", "MAX_SIDE", "TINY_SIDE", "MAX_PIXELS", "MAX_FILE_BYTES",
    "SMALL_PICTURE_NOTE", "MOVING_PICTURE_NOTE", "DEFAULT_NAME",
    "LoadedImage", "load_path", "load_bytes", "load_qimage", "to_rgba", "tidy_name",
]

SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
MAX_SIDE = 2048            # working size cap
TINY_SIDE = 96             # longest side below this -> nearest-neighbour upscale + friendly note
MAX_PIXELS = 120_000_000   # checked before decoding: a few bytes of header can claim gigapixels
MAX_FILE_BYTES = 200 * 1024 * 1024
UPSCALE_TARGET = 256       # tiny pictures grow by the whole factor that reaches at least this
DEFAULT_NAME = "My pet"
MAX_NAME_LENGTH = 24

SMALL_PICTURE_NOTE = (
    "This picture is quite small, so your pet may look a little blocky. "
    "A bigger picture gives a smoother pet."
)
MOVING_PICTURE_NOTE = "This is a moving picture, so I used its first frame."

# The only Pillow readers allowed near untrusted input, most common first.
# Left out on purpose: EPS (runs Ghostscript), ICO (can hide an oversized PNG
# that skips the size check), and signature-less ones like TGA.
_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF", "AVIF")
_AVAILABLE_FORMATS: tuple[str, ...] | None = None   # filled in by _open_formats()
_ANIMATED_FORMATS = frozenset({"GIF", "PNG", "WEBP", "AVIF"})

# Same mapping as ImageOps.exif_transpose. We apply it ourselves so a damaged
# metadata block can never cost us the rotation or the picture.
_ORIENTATION_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}
_ORIENTATIONS_THAT_SWAP_SIDES = frozenset({5, 6, 7, 8})

# Pillow expands 2- and 4-bit grey PNG pixels to 0..255 but keeps the tRNS
# colour in the file's bit depth, so the transparent colour would never match.
_LOW_BIT_GREY_STEP = {"L;2": 85, "L;4": 17}

# --- What the person sees -------------------------------------------------------

_MSG_MISSING = "I couldn't find that picture. It may have been moved, renamed or deleted."
_MSG_FOLDER = "That's a folder, not a picture. Open the folder and choose one picture inside it."
_MSG_UNREADABLE = (
    "I couldn't open that picture. If it's open in another program or still downloading, "
    "wait a moment and try again."
)
_MSG_EMPTY = "That picture is empty, so there's nothing for me to use. Try saving it again, or choose a different one."
_MSG_FILE_TOO_BIG = "That picture is too big for me to open. Try a smaller copy of it."
_MSG_TOO_MANY_PIXELS = "That picture is far too big for me. Try a smaller copy of it."
_MSG_OUT_OF_MEMORY = (
    "That picture is too big for me to open right now. "
    "Try a smaller copy of it, or close a few other programs first."
)
_MSG_NOT_A_PICTURE = "That doesn't look like a picture I can use. Try a photo or drawing saved as JPG or PNG."
_MSG_DAMAGED = "That picture seems to be damaged, so I can't open it. Try saving it again, or choose a different picture."
_MSG_NOTHING_PASTED = "I couldn't find a picture there. Try copying the picture again."
_MSG_UNEXPECTED = "Something went wrong while I was opening that picture. Please try again, or choose a different one."

_KIND_MESSAGES = {
    "heic": (
        "This looks like an iPhone photo, which I can't open directly. "
        "Open it in the Photos app, save it as a JPG, then try again with that copy."
    ),
    "svg": (
        "This drawing is saved in a way I can't open directly. Save the drawing as a PNG first "
        "(most drawing apps can do this), then try again with that."
    ),
    "document": (
        "That's a document, not a picture. Save the picture you want as a JPG or PNG first, "
        "then try again with that."
    ),
    "psd": "That's a Photoshop project. Save it as a PNG first, then try again with that.",
    "raw": (
        "That's an original camera photo, which I can't open directly. Save it as a JPG first "
        "(your camera's photo app can do this), then try again with that."
    ),
    "video": "That looks like a video. Please choose a still picture instead, like a photo saved as JPG or PNG.",
    "shortcut": "That's a shortcut, not the picture itself. Please choose the picture from the folder where it really is.",
    "archive": "That's a zipped folder. Open it, take out the picture you want, then try again with that.",
}

_EXT_KINDS = {
    **dict.fromkeys((".heic", ".heif", ".hif"), "heic"),
    **dict.fromkeys((".svg", ".svgz"), "svg"),
    **dict.fromkeys(
        (".pdf", ".doc", ".docx", ".odt", ".rtf", ".ppt", ".pptx", ".odp", ".xls", ".xlsx"), "document"
    ),
    **dict.fromkeys((".psd", ".psb"), "psd"),
    **dict.fromkeys(
        (".dng", ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".orf",
         ".rw2", ".pef", ".srw", ".raw", ".3fr", ".erf", ".kdc", ".mrw", ".x3f"),
        "raw",
    ),
    **dict.fromkeys(
        (".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".3gp", ".mpg", ".mpeg", ".flv"), "video"
    ),
    **dict.fromkeys((".lnk", ".url"), "shortcut"),
    **dict.fromkeys((".zip", ".7z", ".rar"), "archive"),
}
# Extensions we strip from names ("cat.png" -> "cat").
_KNOWN_EXTS = frozenset(SUPPORTED_EXTS) | frozenset(_EXT_KINDS) | {
    ".apng", ".avif", ".tif", ".tiff", ".jfif", ".jpe", ".ico", ".dib",
}

# ISO media "ftyp" brands (bytes 8..12) of things that are not pictures we read.
_HEIF_BRANDS = frozenset({b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs"})
_GENERIC_HEIF_BRANDS = frozenset({b"mif1", b"msf1"})   # shared by HEIC and AVIF
_AVIF_BRANDS = frozenset({b"avif", b"avis"})
_VIDEO_BRANDS = frozenset({
    b"isom", b"iso2", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"mp71", b"avc1", b"M4V ",
    b"M4VH", b"M4VP", b"qt  ", b"3gp4", b"3gp5", b"3gp6", b"3g2a", b"dash", b"f4v ", b"MSNV", b"XAVC",
})
_PICTURE_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM",
    b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+",
)

# warnings.catch_warnings swaps process-wide state, so decodes take turns.
_DECODE_LOCK = threading.Lock()


@dataclass
class LoadedImage:
    image: Image.Image    # RGBA, EXIF-rotated, first frame, <= MAX_SIDE
    name: str             # tidied display name for the pet
    original_size: tuple[int, int]   # as the person sees it (after EXIF rotation, before resizing)
    downscaled: bool = False
    upscaled: bool = False
    notes: list[str] = field(default_factory=list)   # friendly notes for the UI


# --- Public API -----------------------------------------------------------------

def load_path(path: Path | str) -> LoadedImage:
    """Load a picture file. Raises FriendlyError on any problem."""
    with _only_friendly_errors("picture file"):
        file_path = _as_path(path)
        data = _read_file(file_path)
        return _load_data(
            data,
            name=_strip_known_exts(file_path.stem),
            ext=file_path.suffix.lower(),
            source=file_path.name or str(file_path),
        )


def load_bytes(data: bytes, name: str = "picture") -> LoadedImage:
    """Load a picture from memory (dragged or pasted data). `name` may be a file name."""
    with _only_friendly_errors("dropped picture"):
        stem, ext = _name_and_ext(name)
        if data is None:
            raise FriendlyError(_MSG_EMPTY, "load_bytes got None")
        blob = data if isinstance(data, bytes) else bytes(data)
        return _load_data(blob, name=stem, ext=ext, source=stem or "dropped picture")


def load_qimage(img: QImage | QPixmap, name: str = "pasted picture") -> LoadedImage:
    """Load a picture that is already in Qt (clipboard). A QPixmap works too."""
    with _only_friendly_errors("pasted picture"):
        if img is not None and hasattr(img, "toImage"):
            img = img.toImage()
        if img is None or img.isNull() or img.width() < 1 or img.height() < 1:
            raise FriendlyError(_MSG_NOTHING_PASTED, "null or empty QImage")
        width, height = img.width(), img.height()
        if width * height > MAX_PIXELS:
            raise FriendlyError(_MSG_TOO_MANY_PIXELS, f"pasted picture is {width}x{height}")
        from imaging.convert import qimage_to_pil   # keeps Qt out of this module until needed

        picture = qimage_to_pil(img)
        stem, _ = _name_and_ext(name)
        result = _finish(picture, name=tidy_name(stem), original_size=(width, height), orientation=1, notes=[])
        log.info("Loaded pasted picture %dx%d (Qt format %s) as %dx%d",
                 width, height, img.format(), *result.image.size)
        return result


def to_rgba(img: Image.Image) -> Image.Image:
    """An independent RGBA copy of any Pillow image.

    Keeps every kind of transparency (alpha bands, palette transparency,
    transparent colour keys) and scales 16/32-bit and float greys into 0..255
    instead of letting them clip to white.
    """
    converted = _to_rgb_or_rgba(img)
    if converted.mode != "RGBA":
        converted = converted.convert("RGBA")
    return converted.copy() if converted is img else converted


def tidy_name(raw: str | None) -> str:
    """A friendly pet name from a file name: "fluffy_cat-2" -> "Fluffy cat 2".

    Camera and screenshot names ("IMG_1234", "Screenshot 2024-05-01") and
    names with nothing left in them become DEFAULT_NAME.
    """
    text = unicodedata.normalize("NFC", raw or "")
    text = "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in text)
    text = _COPY_MARKER.sub("", text.strip())
    text = " ".join(_DASHES.sub(" ", text).split()).strip(" .,;:")
    if not text or _GENERIC_NAME.fullmatch(text):
        return DEFAULT_NAME
    if len(text) > MAX_NAME_LENGTH:
        cut = text.rfind(" ", 0, MAX_NAME_LENGTH + 1)
        text = (text[:cut] if cut >= MAX_NAME_LENGTH // 2 else text[:MAX_NAME_LENGTH]).rstrip(" .,;:")
    if text.islower():
        text = text[0].upper() + text[1:]
    return text or DEFAULT_NAME


# --- Reading --------------------------------------------------------------------

@contextmanager
def _only_friendly_errors(source: str) -> Iterator[None]:
    """Last line of defence: nothing but FriendlyError may leave a load_* call."""
    try:
        yield
    except FriendlyError as exc:
        log.warning("Could not load %s: %s", source, exc.detail or exc.message)
        raise
    except MemoryError as exc:
        log.warning("Ran out of memory loading %s", source)
        raise FriendlyError(_MSG_OUT_OF_MEMORY, f"{source}: out of memory") from exc
    except Exception as exc:
        log.exception("Unexpected problem loading %s", source)
        raise FriendlyError(_MSG_UNEXPECTED, f"{source}: {type(exc).__name__}: {exc}") from exc


def _as_path(path: Path | str) -> Path:
    """Also accepts "quoted" paths (Explorer's "Copy as path") and file:// URLs."""
    if isinstance(path, Path):
        return path
    text = os.fsdecode(path).strip().strip('"').strip()
    if text.lower().startswith("file:"):
        url = urlparse(text)
        text = url2pathname(url.path)
        if url.netloc and url.netloc.lower() != "localhost":
            text = f"\\\\{url.netloc}{text}"
    if not text:
        raise FriendlyError(_MSG_MISSING, "empty path")
    return Path(text)


def _read_file(file_path: Path) -> bytes:
    where = str(file_path)
    try:
        info = file_path.stat()
    except PermissionError as exc:
        raise FriendlyError(_MSG_UNREADABLE, f"{where}: {exc}") from exc
    except (OSError, ValueError) as exc:   # missing, odd characters, too long...
        raise FriendlyError(_MSG_MISSING, f"{where}: {exc}") from exc
    if stat.S_ISDIR(info.st_mode):
        raise FriendlyError(_MSG_FOLDER, f"{where} is a folder")
    if not stat.S_ISREG(info.st_mode):
        raise FriendlyError(_MSG_NOT_A_PICTURE, f"{where} is not a regular file")
    if info.st_size == 0:
        raise FriendlyError(_MSG_EMPTY, f"{where} is 0 bytes")
    if info.st_size > MAX_FILE_BYTES:
        raise FriendlyError(_MSG_FILE_TOO_BIG, f"{where} is {info.st_size} bytes")
    try:
        with file_path.open("rb") as handle:
            # Read it all now: no file handle stays open (on Windows that would block
            # moving or deleting the picture), and the +1 catches a file that grew.
            return handle.read(MAX_FILE_BYTES + 1)
    except FileNotFoundError as exc:
        raise FriendlyError(_MSG_MISSING, f"{where}: {exc}") from exc
    except IsADirectoryError as exc:
        raise FriendlyError(_MSG_FOLDER, f"{where}: {exc}") from exc
    except OSError as exc:   # locked by another program, cloud file not downloaded, ...
        raise FriendlyError(_MSG_UNREADABLE, f"{where}: {exc}") from exc


def _load_data(data: bytes, *, name: str, ext: str, source: str) -> LoadedImage:
    if not data:
        raise FriendlyError(_MSG_EMPTY, f"{source}: no data")
    if len(data) > MAX_FILE_BYTES:
        raise FriendlyError(_MSG_FILE_TOO_BIG, f"{source}: {len(data)} bytes")
    return _decode(data, name=tidy_name(name), ext=ext, source=source)


def _decode(data: bytes, *, name: str, ext: str, source: str) -> LoadedImage:
    """Bytes -> LoadedImage. Pillow's warnings (decompression bomb, odd metadata) are logged, never shown."""
    with _DECODE_LOCK, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            return _decode_unguarded(data, name=name, ext=ext, source=source)
        except FriendlyError:
            raise
        except Exception as exc:
            raise _friendly_failure(exc, data, ext, source) from exc
        finally:
            for item in caught:
                log.debug("%s: %s: %s", source, item.category.__name__, item.message)


def _decode_unguarded(data: bytes, *, name: str, ext: str, source: str) -> LoadedImage:
    canvas = _webp_canvas_size(data)
    if canvas and canvas[0] * canvas[1] > MAX_PIXELS:
        # Pillow's WebP reader sets aside memory for the whole canvas while opening.
        raise FriendlyError(_MSG_TOO_MANY_PIXELS, f"{source}: WEBP canvas is {canvas[0]}x{canvas[1]}")
    with Image.open(io.BytesIO(data), formats=_open_formats()) as im:
        fmt = im.format or "unknown"
        width, height = im.size
        # Only the header has been read so far: refuse giants before anything is allocated.
        if width < 1 or height < 1:
            raise FriendlyError(_MSG_DAMAGED, f"{source}: {fmt} header says {width}x{height}")
        if width * height > MAX_PIXELS:
            raise FriendlyError(_MSG_TOO_MANY_PIXELS, f"{source}: {fmt} is {width}x{height}")
        if fmt == "TIFF" and _EXT_KINDS.get(ext) == "raw":
            # Camera raw files are TIFF-shaped; Pillow would show a thumbnail or noise.
            raise FriendlyError(_KIND_MESSAGES["raw"], f"{source}: camera raw ({ext})")
        if fmt in ("JPEG", "MPO") and max(width, height) > MAX_SIDE:
            # libjpeg can decode at 1/2, 1/4 or 1/8 scale for almost free. Asking for the
            # fitted size keeps the result at least that big; LANCZOS finishes the job.
            im.draft("RGB", _fit_size((width, height), MAX_SIDE))
        _keep_animated_webp_transparency(im)
        _match_png_transparency(im)
        im.load()
        orientation = _exif_orientation(im, source)
        mode = im.mode
        upright_size = (height, width) if orientation in _ORIENTATIONS_THAT_SWAP_SIDES else (width, height)
        # _finish always returns a new image: `im` is closed when this block ends.
        result = _finish(_to_rgb_or_rgba(im), name=name, original_size=upright_size,
                         orientation=orientation, notes=[])
        # Asked last on purpose: counting a GIF's frames moves it off the first one.
        if fmt in _ANIMATED_FORMATS and _is_animated(im):
            result.notes.insert(0, MOVING_PICTURE_NOTE)
    log.info(
        "Loaded %s: %s %s %dx%d (orientation %d) -> %dx%d%s%s",
        source, fmt, mode, *upright_size, orientation, *result.image.size,
        " downscaled" if result.downscaled else "",
        " upscaled" if result.upscaled else "",
    )
    return result


def _open_formats() -> tuple[str, ...]:
    """_FORMATS minus any reader missing from this build (Image.open fails on unknown names)."""
    global _AVAILABLE_FORMATS
    if _AVAILABLE_FORMATS is None:
        Image.init()
        _AVAILABLE_FORMATS = tuple(fmt for fmt in _FORMATS if fmt in Image.OPEN)
    return _AVAILABLE_FORMATS


def _webp_canvas_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from a WebP header, or None if it isn't one."""
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP" or len(data) < 30:
        return None
    chunk = data[12:16]
    if chunk == b"VP8X":
        return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
    if chunk == b"VP8L" and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
        return int.from_bytes(data[26:28], "little") & 0x3FFF, int.from_bytes(data[28:30], "little") & 0x3FFF
    return None


def _keep_animated_webp_transparency(im: Image.Image) -> None:
    """libwebp marks an animation opaque when every frame is, even if the frames don't
    cover the canvas: the rest is see-through (that is how browsers show it), but Pillow
    would read it as RGB and paint it black. Its decoder has the alpha anyway: ask for it."""
    if im.format != "WEBP" or getattr(im, "rawmode", None) != "RGBX" or getattr(im, "n_frames", 1) < 2:
        return
    im.rawmode = "RGBA"
    im._mode = "RGBA"


def _friendly_failure(exc: Exception, data: bytes, ext: str, source: str) -> FriendlyError:
    detail = f"{source}: {type(exc).__name__}: {exc} (starts with {data[:16].hex(' ')})"
    if isinstance(exc, Image.DecompressionBombError):
        return FriendlyError(_MSG_TOO_MANY_PIXELS, detail)
    if isinstance(exc, MemoryError):
        return FriendlyError(_MSG_OUT_OF_MEMORY, detail)
    looks_like_picture = _has_picture_signature(data)
    # Trust the content first; the name only helps when the content says nothing.
    kind = _content_kind(data) or (None if looks_like_picture else _EXT_KINDS.get(ext))
    if kind:
        return FriendlyError(_KIND_MESSAGES[kind], detail)
    if isinstance(exc, UnidentifiedImageError) and not looks_like_picture:
        return FriendlyError(_MSG_NOT_A_PICTURE, detail)
    return FriendlyError(_MSG_DAMAGED, detail)


def _has_picture_signature(data: bytes) -> bool:
    return (
        data.startswith(_PICTURE_SIGNATURES)
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
        or (data[4:8] == b"ftyp" and data[8:12] in _AVIF_BRANDS)
    )


def _content_kind(data: bytes) -> str | None:
    """Recognise, from the first bytes, things people mistake for pictures we can read."""
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in _HEIF_BRANDS:
            return "heic"
        if brand in _GENERIC_HEIF_BRANDS:
            box_end = min(int.from_bytes(data[0:4], "big"), 256, len(data))
            compatible = {data[i:i + 4] for i in range(16, box_end - 3, 4)}
            return None if compatible & _AVIF_BRANDS else "heic"
        if brand == b"crx ":
            return "raw"
        return "video" if brand in _VIDEO_BRANDS else None
    if b"%PDF-" in data[:1024]:
        return "document"
    if data.startswith(b"8BPS"):
        return "psd"
    if data.startswith((b"\x1aE\xdf\xa3", b"0&\xb2u\x8ef\xcf\x11")) or (
        data[:4] == b"RIFF" and data[8:12] == b"AVI "
    ):
        return "video"
    if data.startswith((b"FUJIFILMCCD-RAW", b"IIRO", b"IIRS", b"MMOR", b"IIU\x00")):
        return "raw"
    return "svg" if _looks_like_svg(data) else None


def _looks_like_svg(data: bytes) -> bool:
    head = data[:4096]
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    head = head.lstrip().lower()
    if head.startswith(b"<svg"):
        return True
    return head.startswith((b"<?xml", b"<!--", b"<!doctype svg")) and b"<svg" in head


def _match_png_transparency(im: Image.Image) -> None:
    key = im.info.get("transparency")
    if im.format != "PNG" or key is None or not im.tile:
        return
    args = im.tile[0][3]
    rawmode = args if isinstance(args, str) else (args[0] if args else None)
    if rawmode in _LOW_BIT_GREY_STEP and isinstance(key, int):
        im.info["transparency"] = key * _LOW_BIT_GREY_STEP[rawmode]
    elif rawmode == "RGB;16B" and isinstance(key, tuple):
        im.info["transparency"] = tuple(value >> 8 for value in key)   # Pillow keeps the high bytes


def _exif_orientation(im: Image.Image, source: str) -> int:
    try:
        value = im.getexif().get(ExifTags.Base.Orientation, 1)
    except Exception as exc:   # damaged photo details must never cost us the picture
        log.info("%s: ignoring unreadable EXIF (%s: %s)", source, type(exc).__name__, exc)
        return 1
    if isinstance(value, tuple) and len(value) == 1:
        value = value[0]
    if isinstance(value, int) and value in _ORIENTATION_TRANSPOSE:
        return value
    return 1


def _is_animated(im: Image.Image) -> bool:
    try:
        return bool(getattr(im, "is_animated", False))
    except Exception:   # a broken later frame doesn't matter: we only use the first
        return False


# --- Converting -----------------------------------------------------------------

def _to_rgb_or_rgba(im: Image.Image) -> Image.Image:
    """Any mode -> RGB, or RGBA when there is any transparency.

    RGBA and plain RGB come back as `im` itself (no full-size copy of a big
    picture); every other mode gives a new image.
    """
    mode = im.mode
    if mode == "RGBA":
        return im
    if mode == "RGB":
        return _with_transparency(im) if "transparency" in im.info else im
    if mode in ("1", "L", "P", "LA", "PA", "RGBa"):
        return _with_transparency(im)
    if mode == "La":
        return im.convert("LA").convert("RGBA")   # Pillow has no direct La -> RGBA
    if mode in ("RGBX", "CMYK", "YCbCr", "HSV", "LAB"):
        # Stop at RGB: LAB -> RGBA leaves alpha at 0 (invisible). CMYK JPEGs,
        # including Adobe's inverted ones, are already un-inverted by Pillow.
        return im.convert("RGB")
    if mode in ("I", "F") or mode.startswith("I;"):
        return _deep_grey(im)
    try:
        return im.convert("RGBA")
    except ValueError:
        return im.convert("RGB")


def _with_transparency(im: Image.Image) -> Image.Image:
    if im.mode == "P" and "transparency" in im.info:
        im = im.copy()   # Pillow writes the transparency into the palette of the image it converts
    try:
        return im.convert("RGBA")
    except (ValueError, TypeError) as exc:
        # A malformed transparency entry must not cost us the picture itself.
        log.info("Ignoring unusable transparency (%s)", exc)
        plain = im.copy()
        plain.info.pop("transparency", None)
        return plain.convert("RGBA")


def _deep_grey(im: Image.Image) -> Image.Image:
    """16/32-bit integer or float grey -> 8-bit, scaled rather than clipped."""
    values = np.asarray(im)
    key = im.info.get("transparency")
    alpha = None
    if isinstance(key, int) and not isinstance(key, bool) and values.dtype.kind in "iu":
        alpha = np.where(values == key, 0, 255).astype(np.uint8)
    grey = _scale_to_uint8(values)
    if alpha is None:
        return Image.fromarray(grey).convert("RGB")
    rgba = np.empty((*grey.shape, 4), dtype=np.uint8)
    rgba[..., :3] = grey[..., None]
    rgba[..., 3] = alpha
    return Image.fromarray(rgba)


def _scale_to_uint8(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind == "u" and values.dtype.itemsize == 2:
        # 16-bit: the full range, exactly as other picture viewers show it.
        return ((values.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
    data = values.astype(np.float64)
    finite = np.isfinite(data)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.uint8)
    low = float(data[finite].min())
    high = float(data[finite].max())
    if values.dtype.kind == "f" and low >= 0.0 and high <= 1.0:
        low, high = 0.0, 1.0           # float pictures are usually 0..1
    elif low >= 0.0 and high <= 255.0:
        low, high = 0.0, 255.0         # already 8-bit values
    # Anything else: stretch the range the data actually uses.
    if high <= low:
        return np.full(values.shape, 128, dtype=np.uint8)
    scaled = (data - low) * (255.0 / (high - low)) + 0.5
    scaled[~finite] = 0.0
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _finish(
    image: Image.Image,
    *,
    name: str,
    original_size: tuple[int, int],
    orientation: int,
    notes: list[str],
) -> LoadedImage:
    """Sized for work, upright, RGBA, no leftover metadata, and always a new image."""
    source = image
    longest = max(image.size)
    if longest > MAX_SIDE:
        # Shrink before turning upright: same fitted size either way, less to turn.
        # Pillow premultiplies RGBA while resampling, so edges get no dark fringe.
        image = image.resize(_fit_size(image.size, MAX_SIDE), Image.Resampling.LANCZOS, reducing_gap=3.0)
    method = _ORIENTATION_TRANSPOSE.get(orientation)
    if method is not None:
        image = image.transpose(method)
    upscaled = longest < TINY_SIDE
    if upscaled:
        # A whole factor and nearest neighbour keep every pixel a crisp square (pixel art).
        factor = math.ceil(UPSCALE_TARGET / longest)
        image = image.resize((image.width * factor, image.height * factor), Image.Resampling.NEAREST)
        notes.append(SMALL_PICTURE_NOTE)
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    if image is source:
        image = image.copy()
    image.info.clear()
    return LoadedImage(
        image=image,
        name=name,
        original_size=original_size,
        downscaled=max(original_size) > MAX_SIDE,
        upscaled=upscaled,
        notes=notes,
    )


def _fit_size(size: tuple[int, int], limit: int) -> tuple[int, int]:
    width, height = size
    scale = limit / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


# --- Names ----------------------------------------------------------------------

# "cat (1)", "cat - Copy", "cat - Copy (2)", "cat copy 2"
_COPY_MARKER = re.compile(r"(?:\s+-\s+copy(?:\s*\(\d+\))?|\s+copy(?:\s+\d+)?|\s*\(\d+\))+$", re.IGNORECASE)
_DASHES = re.compile(r"[_\-\u2010-\u2015]+")
# Names a camera, phone or app made up, plus nothing but numbers and dates.
_GENERIC_NAME = re.compile(
    r"(?:img|image|dsc[fn]?|pxl|mvimg|photo|pic|picture|pasted picture|screenshot|screen shot|snip|"
    r"capture|untitled|untitled design|unnamed|download|clipboard|whatsapp image|new|file)?"
    r"(?:[\s\d.,:;()#]|\b(?:at|am|pm)\b)*",
    re.IGNORECASE,
)


def _strip_known_exts(name: str) -> str:
    while True:
        stem, dot, ext = name.rpartition(".")
        if dot and stem.strip() and f".{ext.lower()}" in _KNOWN_EXTS:
            name = stem
        else:
            return name


def _name_and_ext(name: str | None) -> tuple[str, str]:
    """("C:/x/cat.png") -> ("cat", ".png"); unknown endings are left alone ("Mr. Whiskers")."""
    base = re.split(r"[\\/]", str(name or "").strip())[-1]
    stem, dot, suffix = base.rpartition(".")
    ext = f".{suffix.lower()}" if dot and stem.strip() else ""
    return _strip_known_exts(base), (ext if ext in _KNOWN_EXTS else "")
