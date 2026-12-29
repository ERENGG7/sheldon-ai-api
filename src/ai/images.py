"""Проверка на единствената снимка към въпрос, преди да я изпратим на модел."""

import base64
import binascii
from io import BytesIO

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError, WebPImagePlugin
from pydantic import BaseModel, ConfigDict, Field

from src.ai.provider import ImageInput

# Ограничаваме и броя пиксели, защото малък компресиран файл може да запълни
# паметта при отваряне. Base64 представя всеки три байта с четири символа.
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_BASE64_LENGTH = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


class Attachment(BaseModel):
    """Снимка в JSON. Приемаме само тип и данни, без URL или път до локален файл."""

    model_config = ConfigDict(extra="forbid")
    mime_type: str
    data: str = Field(repr=False)


def check_container(raw: bytes) -> None:
    """Проверява края на PNG и размера на WebP, преди декодерът да задели памет."""
    # Pillow спира проверката на PNG при името IEND. Последният блок винаги
    # е празен и завършва с една и съща контролна сума, която също изискваме.
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and not raw.endswith(
        bytes.fromhex("00000000 49454e44 ae426082")
    ):
        raise HTTPException(422, "invalid_image")

    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        # В заглавната част на RIFF размерът не включва първите осем байта.
        if int.from_bytes(raw[4:8], "little") + 8 != len(raw):
            raise HTTPException(422, "invalid_image")
        # Декодерът за WebP заделя памет още при Image.open(). Използваме
        # вътрешната проверка на Pillow 13 за трите варианта на заглавната част,
        # за да приложим нашия по-нисък лимит, без да променяме глобалния.
        size = WebPImagePlugin._get_size(raw[:30])
        if size is None:
            raise HTTPException(422, "invalid_image")
        if size[0] * size[1] > MAX_PIXELS:
            raise HTTPException(413, "image_too_large")


def validate_image(attachment: Attachment) -> ImageInput:
    """Декодира Base64 и проверява съдържанието. Връща байтове за избрания доставчик."""
    expected = FORMATS.get(attachment.mime_type)
    if expected is None:
        raise HTTPException(415, "unsupported_image_type")
    if len(attachment.data) > MAX_BASE64_LENGTH:
        raise HTTPException(413, "image_too_large")
    try:
        # Не допускаме допълнителен текст, например префикс от FileReader.
        raw = base64.b64decode(attachment.data, validate=True)
    except (ValueError, binascii.Error):
        raise HTTPException(422, "invalid_image") from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image_too_large")

    check_container(raw)
    try:
        # Името на файла не доказва формата му. Проверяваме разпознатия от
        # Pillow формат и целостта на файла, преди да разопаковаме пикселите.
        with Image.open(BytesIO(raw), formats=tuple(FORMATS.values())) as image:
            if image.format != expected:
                raise HTTPException(415, "image_type_mismatch")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "image_too_large")
            if getattr(image, "is_animated", False):
                raise HTTPException(415, "animated_image")
            image.verify()

        # След verify() е нужно повторно отваряне. load() открива и прекъснати
        # файлове, чието заглавие само по себе си изглежда правилно.
        with Image.open(BytesIO(raw), formats=(expected,)) as image:
            image.load()
    except Image.DecompressionBombError:
        raise HTTPException(413, "image_too_large") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError):
        raise HTTPException(422, "invalid_image") from None

    return ImageInput.model_validate({"data": raw, "mime_type": attachment.mime_type})
