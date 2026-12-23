"""Check a screenshot before it goes to the model: only PNG or JPEG, not too
many bytes, not bigger than the configured size. Reads the image header
only, so no imaging library is needed (none is installed in the .venv)."""

from __future__ import annotations

import struct
from dataclasses import dataclass


class ScreenImageError(ValueError):
    """The image can't be used; the message is shown to the user."""


@dataclass(frozen=True)
class ImageInfo:
    kind: str  # "png" or "jpeg"
    width: int
    height: int


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# JPEG "start of frame" markers carry the size (C4, C8 and CC are other things).
_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def image_info(data: bytes) -> ImageInfo:
    if data.startswith(_PNG_SIGNATURE):
        if len(data) < 24 or data[12:16] != b"IHDR":
            raise ScreenImageError("The screenshot is damaged.")
        width, height = struct.unpack(">II", data[16:24])
        return ImageInfo("png", width, height)
    if data.startswith(b"\xff\xd8"):
        return _jpeg_info(data)
    raise ScreenImageError("Only PNG or JPEG screenshots can be used.")


def _jpeg_info(data: bytes) -> ImageInfo:
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xFF:  # padding
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # markers without a length
            i += 2
            continue
        (length,) = struct.unpack(">H", data[i + 2:i + 4])
        if marker in _JPEG_SOF:
            if i + 9 > len(data):
                break
            height, width = struct.unpack(">HH", data[i + 5:i + 9])
            return ImageInfo("jpeg", width, height)
        i += 2 + length
    raise ScreenImageError("The screenshot is damaged.")


def check_image(data: bytes, max_bytes: int, max_side: int) -> ImageInfo:
    if not data:
        raise ScreenImageError("The screenshot is empty.")
    if len(data) > max_bytes:
        raise ScreenImageError(f"The screenshot is too big ({len(data) // 1024} KB; the limit is {max_bytes // 1024} KB).")
    info = image_info(data)
    if not (0 < info.width <= max_side and 0 < info.height <= max_side):
        raise ScreenImageError(f"The screenshot is {info.width}x{info.height}; it should be scaled to at most {max_side} px.")
    return info
