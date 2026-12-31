"""Verify the actual container, dimensions and decoded pixels of a single still image."""

from io import BytesIO

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError, WebPImagePlugin

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000
FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


def check_container(raw: bytes) -> None:
    """Require the final PNG checksum and bound WebP before Pillow allocates pixels."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and not raw.endswith(
        bytes.fromhex("00000000 49454e44 ae426082")
    ):
        raise HTTPException(422, "invalid_image")

    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        if int.from_bytes(raw[4:8], "little") + 8 != len(raw):
            raise HTTPException(422, "invalid_image")
        # Pillow 13 allocates the WebP canvas at open time, so inspect its header first.
        size = WebPImagePlugin._get_size(raw[:30])
        if size is None:
            raise HTTPException(422, "invalid_image")
        if size[0] * size[1] > MAX_PIXELS:
            raise HTTPException(413, "image_too_large")


def validate_image(raw: bytes, mime_type: str) -> None:
    """Check structure first, then fully decode to detect truncated pixel data."""
    expected = FORMATS[mime_type]
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image_too_large")
    check_container(raw)
    try:
        with Image.open(BytesIO(raw), formats=tuple(FORMATS.values())) as image:
            if image.format != expected:
                raise HTTPException(415, "image_type_mismatch")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "image_too_large")
            if getattr(image, "is_animated", False):
                raise HTTPException(415, "animated_image")
            image.verify()

        # verify() consumes the stream. Reopen to exercise the actual decoder.
        with Image.open(BytesIO(raw), formats=(expected,)) as image:
            image.load()
    except Image.DecompressionBombError:
        raise HTTPException(413, "image_too_large") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError):
        raise HTTPException(422, "invalid_image") from None
