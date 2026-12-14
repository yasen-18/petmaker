"""Hand pictures between Pillow and Qt. Each direction makes a full copy, so
neither side ever points into memory the other one may free."""
from __future__ import annotations

import logging

from PIL import Image
from PySide6.QtGui import QImage

from imaging.loader import to_rgba

log = logging.getLogger(__name__)

__all__ = ["pil_to_qimage", "qimage_to_pil"]

_RGBA8888 = QImage.Format.Format_RGBA8888


def pil_to_qimage(img: Image.Image) -> QImage:
    """An independent Format_RGBA8888 QImage of any Pillow image (any mode)."""
    rgba = img if img.mode == "RGBA" else to_rgba(img)
    width, height = rgba.size
    if width < 1 or height < 1:
        return QImage()
    data = rgba.tobytes("raw", "RGBA")
    # This QImage only borrows `data`; copy() gives it pixels of its own.
    return QImage(data, width, height, width * 4, _RGBA8888).copy()


def qimage_to_pil(q: QImage) -> Image.Image:
    """An RGBA Pillow image of any QImage.

    Premultiplied formats (e.g. ARGB32_Premultiplied from the clipboard) come
    back un-premultiplied. Raises ValueError for a null QImage.
    """
    if q.isNull():
        raise ValueError("cannot convert a null QImage")
    if q.format() != _RGBA8888:
        converted = q.convertToFormat(_RGBA8888)
        if converted.isNull():
            raise MemoryError(f"Qt could not convert a {q.width()}x{q.height()} {q.format()} image")
        q = converted
    width, height = q.width(), q.height()
    # Rows can be longer than width * 4 (padding): Pillow reads with Qt's real row length.
    return Image.frombytes("RGBA", (width, height), q.constBits(), "raw", "RGBA", q.bytesPerLine())
