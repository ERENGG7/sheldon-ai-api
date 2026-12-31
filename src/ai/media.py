"""Limit multipart uploads and pass only verified binary inputs to the AI adapters."""

import os
import subprocess
import sys
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from src.ai.images import FORMATS, MAX_IMAGE_BYTES, validate_image
from src.ai.provider import MediaInput

# A 12 MiB binary expands to 16 MiB when Gemini's SDK serializes inline data.
MAX_FILE_BYTES = 12 * 1024 * 1024
EXTENSIONS = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
    "audio/wav": ".wav", "audio/mpeg": ".mp3", "video/mp4": ".mp4",
    "application/pdf": ".pdf",
}
ALIASES = {"audio/x-wav": "audio/wav", "audio/mp3": "audio/mpeg"}
_slots = BoundedSemaphore(2)


def validate_media(raw: bytes, mime: str) -> MediaInput:
    """Bound parallel decoding and translate parser verdicts into client errors."""
    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "validation_busy")
    try:
        if mime in FORMATS:
            validate_image(raw, mime)
        else:
            # Use a fixed script and MIME allowlist. No filename, URL or shell command
            # comes from the client. A timeout kills the worker and closes its pipes.
            try:
                result = subprocess.run(
                    [sys.executable, "-I", str(Path(__file__).with_name("media_check.py")), mime],
                    input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    # The decoder has no use for application keys or database credentials.
                    env={k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ},
                    timeout=20, check=True,
                )
            except subprocess.TimeoutExpired:
                raise HTTPException(422, "validation_timeout") from None
            except (OSError, subprocess.CalledProcessError):
                raise HTTPException(503, "validation_unavailable") from None
            verdict = result.stdout.decode("ascii").strip()
            if verdict in ("media_too_long", "video_too_large", "pdf_too_large"):
                raise HTTPException(413, verdict)
            if verdict in ("unsupported_track", "unsupported_pdf"):
                raise HTTPException(415, verdict)
            if verdict != "ok":
                raise HTTPException(422, "invalid_media" if mime != "application/pdf" else "invalid_pdf")
        return MediaInput.model_validate({"data": raw, "mime_type": mime})
    finally:
        _slots.release()


async def read_upload(file: UploadFile, *, local: bool) -> MediaInput:
    """Read at most the allowed size plus one byte, ignoring the client's filename."""
    label = (file.content_type or "").lower().strip()
    mime = ALIASES.get(label, label)
    if mime not in EXTENSIONS:
        raise HTTPException(415, "unsupported_media_type")
    if local and mime not in FORMATS:
        raise HTTPException(415, "unsupported_media_for_model")
    limit = MAX_IMAGE_BYTES if mime in FORMATS else MAX_FILE_BYTES
    raw = await file.read(limit + 1)
    if not raw:
        raise HTTPException(422, "empty_file")
    if len(raw) > limit:
        raise HTTPException(413, "image_too_large" if mime in FORMATS else "file_too_large")
    return await run_in_threadpool(validate_media, raw, mime)
