"""Exercise the real FastAPI app and shared services with no live Supabase or AI calls."""

import asyncio
import json
import wave
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import UUID, uuid4, uuid5

import av
import httpx2
import pikepdf
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from supabase_auth.errors import AuthError

from src.ai import service
from src.ai.errors import ProviderError
from src.ai.images import MAX_IMAGE_BYTES
from src.ai.media import MAX_FILE_BYTES
from src.ai.provider import GenerationRequest, GenerationResult
from src.dependencies.dependencies import (
    get_chats_repo, get_messages_repo, get_supabase_client, get_supabase_storage,
)
from src.exceptions.storage import UnsupportedFileException
from src.main import app
from src.models.chat import Chat
from src.models.message import Message
from src.repository.chats import ChatRepository
from src.repository.messages import MessagesRepository
from src.routers.ai import MAX_BODY_BYTES
from src.storage.supabase_storage import SupabaseFilesStorage

OWNER = uuid4()
CHAT = uuid4()
URL = f"/chats/{CHAT}/generate"
LOCAL = "qwen3.5:9b"
CLOUD = "gemini-3.5-flash-lite"
SAVED_AT = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)
Upload = tuple[str, bytes, str]


def picture(fmt: str = "PNG") -> Upload:
    """Supply a genuine image with a misleading filename to test server-side naming."""
    buffer = BytesIO()
    Image.new("RGB", (4, 4), "blue").save(buffer, format=fmt)
    return "../../untrusted.txt", buffer.getvalue(), "image/" + fmt.lower()


def row(role: str, text: str, chat_id: UUID = CHAT) -> Message:
    """Represent a previous message returned by the shared repository."""
    return Message.model_validate({
        "message_id": uuid4(), "chat_id": chat_id, "message_type": role,
        "content": text, "file_path": None, "input_tokens": None,
        "output_tokens": None, "total_tokens": None,
    })


def saved_row(message: Message) -> Message:
    """Simulate a returned DB row with a server-generated timestamp."""
    return message.model_copy(update={"created_at": SAVED_AT})


@dataclass
class Backend:
    """Keep the live route and services while exposing external calls for assertions."""

    client: TestClient
    db: MagicMock
    chats: MagicMock
    messages: MagicMock
    storage: MagicMock
    gemini: MagicMock
    ollama: MagicMock

    def send(
        self, file: Upload | None = None, *, model: str | None = None,
        request_id: str | None = None, **fields: object,
    ) -> httpx2.Response:
        """Serialize browser FormData, including multipart boundaries on text-only turns."""
        question = {"chat_id": str(CHAT), "message_type": "request", "content": "Hi", **fields}
        parts: dict[str, tuple[None, str] | Upload] = {
            "message": (None, json.dumps(question)),
            "request_id": (None, request_id or str(uuid4())),
        }
        if model is not None:
            parts["model"] = (None, model)
        if file:
            parts["file"] = file
        return self.client.post(URL, files=parts)

    def assert_no_generation(self) -> None:
        """Prove invalid requests never reached a provider or persistence."""
        self.gemini.generate.assert_not_awaited()
        self.ollama.generate.assert_not_awaited()
        self.messages.insert.assert_not_called()
        self.storage.upload_file.assert_not_called()


def fake_provider(model: str) -> MagicMock:
    """Report a total including hidden usage to catch incorrect recalculation."""
    provider = MagicMock(model=model)
    provider.generate = AsyncMock(return_value=GenerationResult(
        text="Hello!", model=model, input_tokens=12, output_tokens=3, total_tokens=17
    ))
    return provider


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Iterator[Backend]:
    """Run the real lifespan, bearer checks and service constructors with isolated I/O."""
    db = MagicMock()
    db.auth.get_user.return_value = SimpleNamespace(user=SimpleNamespace(id=str(OWNER)))
    chats = MagicMock(spec=ChatRepository)
    chats.get_by_id.return_value = Chat(chat_id=CHAT, user_id=OWNER, title="Example")
    messages = MagicMock(spec=MessagesRepository)
    messages.get_by_id.side_effect = HTTPException(404, "Message not found")
    messages.get_last_messages.return_value = []
    messages.insert.side_effect = saved_row
    storage = MagicMock(spec=SupabaseFilesStorage)
    storage.upload_file.return_value = "stored/path"
    storage.get_url.return_value = "https://example.invalid/temporary"
    gemini, ollama = fake_provider(CLOUD), fake_provider(LOCAL)

    monkeypatch.setattr(app, "dependency_overrides", {
        get_supabase_client: lambda: db, get_chats_repo: lambda: chats,
        get_messages_repo: lambda: messages, get_supabase_storage: lambda: storage,
    })
    monkeypatch.setattr(service, "get_gemini_provider", Mock(return_value=gemini))
    monkeypatch.setattr(service, "get_ollama_provider", Mock(return_value=ollama))
    monkeypatch.delenv("AI_DEFAULT_MODEL", raising=False)
    with patch("src.main.get_supabase_key_url") as config:
        with TestClient(app, headers={"Authorization": "Bearer unused"}) as client:
            config.assert_called_once()
            yield Backend(client, db, chats, messages, storage, gemini, ollama)


def test_swagger_and_models(backend: Backend) -> None:
    """Verify startup, discovery, bearer security, error schema and multipart OpenAPI."""
    assert backend.client.get("/docs").status_code == 200
    schema = backend.client.get("/openapi.json").json()
    assert schema["info"]["title"] == "Truvera AI"
    generate = schema["paths"]["/chats/{chat_id}/generate"]["post"]
    for op in (generate, schema["paths"]["/ai/models"]["get"]):
        assert {"HTTPBearer": []} in op["security"] and "401" in op["responses"]
    schemas = schema["components"]["schemas"]
    assert schemas["AIError"]["properties"]["detail"]["type"] == "string"
    body = generate["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert set(schemas[body["$ref"].split("/")[-1]]["properties"]) == {
        "message", "request_id", "model", "file",
    }
    models = backend.client.get("/ai/models").json()["data"]
    assert models["default_model"] == LOCAL
    options = {m["model"]: m["media_types"] for m in models["models"]}
    assert "application/pdf" in options[CLOUD] and "application/pdf" not in options[LOCAL]
    backend.assert_no_generation()


@pytest.mark.parametrize("model", [LOCAL, CLOUD])
def test_generate_and_save(backend: Backend, model: str) -> None:
    """Compare the returned Message objects with both inserted rows and the actual IDs."""
    request_id = str(uuid4())
    response = backend.send(model=model, request_id=request_id, file_path=None,
                            total_tokens=None, input_tokens=None, output_tokens=None)
    assert response.status_code == 200, response.text
    backend.db.auth.get_user.assert_called_once_with("unused")
    selected, other = (backend.ollama, backend.gemini) if model == LOCAL else (backend.gemini, backend.ollama)
    selected.generate.assert_awaited_once()
    other.generate.assert_not_awaited()
    question, answer = [call.args[0] for call in backend.messages.insert.call_args_list]
    assert question.chat_id == answer.chat_id == CHAT
    assert question.content == "Hi" and question.message_type == "request"
    assert question.input_tokens is question.output_tokens is question.total_tokens is None
    assert answer.content == "Hello!" and answer.message_type == "response"
    assert (answer.input_tokens, answer.output_tokens, answer.total_tokens) == (12, 3, 17)
    assert question.message_id == uuid5(CHAT, f"{OWNER}:{request_id}:request")
    assert answer.message_id.version == 4
    body = response.json()
    assert body["model"] == model and body["request_id"] == request_id
    assert Message.model_validate(body["request"]) == saved_row(question)
    assert Message.model_validate(body["data"]) == saved_row(answer)
    backend.storage.upload_file.assert_not_called()


def test_default_and_history(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reverse repository order, omit old files and include the new user text only once."""
    monkeypatch.setenv("AI_DEFAULT_MODEL", CLOUD)
    backend.messages.get_last_messages.return_value = [
        row("response", "Second"), row("request", ""), row("request", "First"),
    ]
    assert backend.send().status_code == 200
    backend.messages.get_last_messages.assert_called_once_with(CHAT)
    request = backend.gemini.generate.await_args.args[0]
    assert [(t.role, t.content) for t in request.history] == [
        ("user", "First"), ("assistant", "Second")
    ]
    assert request.text == "Hi" and request.system_instruction == ""
    backend.storage.get_url.assert_not_called()


@pytest.mark.parametrize("field", [
    "user_id", "base_url", "provider", "system_instruction", "history", "file_path",
    "file_url", "message_id", "created_at", "input_tokens", "output_tokens", "total_tokens",
])
def test_untrusted_fields(backend: Backend, field: str) -> None:
    """Keep client-controlled metadata out of the DB and error responses."""
    message = {"chat_id": str(CHAT), "message_type": "request", "content": "Hi",
               field: "private-value"}
    response = backend.client.post(URL, files={
        "message": (None, json.dumps(message)), "request_id": (None, str(uuid4()))
    })
    assert response.status_code == 422 and "private-value" not in response.text
    backend.messages.get_last_messages.assert_not_called()
    backend.assert_no_generation()


@pytest.mark.parametrize("model", ["", "other", "gemini-3.1-flash-lite", "qwen3.5:cloud"])
def test_invalid_model(backend: Backend, model: str) -> None:
    """Reject model aliases and unknown names rather than selecting a fallback."""
    assert backend.send(model=model).status_code == 422
    backend.assert_no_generation()


def test_invalid_form(backend: Backend) -> None:
    """Reject obsolete JSON, duplicate files, untrusted fields and invalid turn data."""
    assert backend.client.post(URL, json={}).status_code == 415
    assert backend.send(chat_id=str(uuid4())).status_code == 422
    assert backend.send(message_type="response").status_code == 422
    assert backend.send(content=" ").status_code == 422
    assert backend.send(content="x" * 16001).status_code == 422
    assert backend.send(request_id=str(uuid5(CHAT, "invalid"))).status_code == 422
    parts = [("message", (None, json.dumps({"chat_id": str(CHAT), "message_type": "request"}))),
             ("request_id", (None, str(uuid4())))]
    extras: list[list[tuple[str, Upload | tuple[None, str]]]] = [
        [("file", picture()), ("file", picture())], [("user_id", (None, "bad"))],
    ]
    for extra in extras:
        response = backend.client.post(URL, files=[*parts, *extra])
        assert response.status_code == 422 and response.json()["detail"] == "invalid_form"
    backend.assert_no_generation()


def test_mismatched_environment(backend: Backend) -> None:
    """Fail closed if the provider environment disagrees with the model picker."""
    backend.ollama.model = "different"
    assert backend.send().status_code == 503
    backend.assert_no_generation()


def test_no_credentials(backend: Backend) -> None:
    """Require authentication on both endpoints before accessing the chat."""
    backend.client.headers.pop("Authorization")
    for response in (backend.client.get("/ai/models"), backend.send()):
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
    backend.db.auth.get_user.assert_not_called()
    backend.chats.get_by_id.assert_not_called()
    backend.assert_no_generation()


def test_invalid_session(backend: Backend) -> None:
    """Reject an invalid bearer token without touching private history."""
    backend.db.auth.get_user.side_effect = AuthError("bad signature", None)
    assert backend.send().status_code == 401
    backend.chats.get_by_id.assert_not_called()
    backend.assert_no_generation()


@pytest.mark.parametrize("case, status", [("foreign", 403), ("missing", 404), ("failure", 503)])
def test_chat_access(backend: Backend, case: str, status: int) -> None:
    """Distinguish another owner, missing chat and failed DB access before history."""
    if case == "foreign":
        backend.chats.get_by_id.return_value = Chat(chat_id=CHAT, user_id=uuid4(), title="Other")
    else:
        backend.chats.get_by_id.side_effect = IndexError if case == "missing" else RuntimeError
    assert backend.send().status_code == status
    backend.messages.get_by_id.assert_not_called()
    backend.messages.get_last_messages.assert_not_called()
    backend.assert_no_generation()


def test_owner_changed(backend: Backend) -> None:
    """Recheck chat ownership after generation and before file upload or inserts."""
    backend.chats.get_by_id.side_effect = [
        Chat(chat_id=CHAT, user_id=OWNER, title="Example"),
        Chat(chat_id=CHAT, user_id=uuid4(), title="Changed"),
    ]
    response = backend.send(picture())
    assert response.status_code == 403 and "Hello!" not in response.text
    backend.ollama.generate.assert_awaited_once()
    backend.messages.insert.assert_not_called()
    backend.storage.upload_file.assert_not_called()


@pytest.mark.parametrize("case", ["foreign", "role", "read_error", "lookup_error", "index_error"])
def test_bad_history(backend: Backend, case: str) -> None:
    """Refuse foreign rows, injected roles and any duplicate lookup failure except 404."""
    if case == "foreign":
        backend.messages.get_last_messages.return_value = [row("request", "private-value", uuid4())]
    elif case == "role":
        backend.messages.get_last_messages.return_value = [
            row("request", "private-value").model_copy(update={"message_type": "system"})
        ]
    elif case == "read_error":
        backend.messages.get_last_messages.side_effect = RuntimeError("private-value")
    else:
        backend.messages.get_by_id.side_effect = (
            HTTPException(400, "private-value") if case == "lookup_error" else IndexError()
        )
    response = backend.send()
    assert response.status_code == 503 and "private-value" not in response.text
    backend.assert_no_generation()


@pytest.mark.parametrize("fmt,suffix", [("PNG", ".png"), ("JPEG", ".jpg"), ("WEBP", ".webp")])
@pytest.mark.parametrize("caption", [None, "Describe this"])
def test_image(backend: Backend, fmt: str, suffix: str, caption: str | None) -> None:
    """Use one verified image for inference and storage with or without a caption."""
    upload = picture(fmt)
    response = backend.send(upload, content=caption, content_type="pdf")
    assert response.status_code == 200
    request = backend.ollama.generate.await_args.args[0]
    assert request.attachment.data == upload[1] and request.text == (caption or "")
    saved = backend.messages.insert.call_args_list[0].args[0]
    assert saved.content_type == "image" and saved.content == caption
    assert saved.file_path == "stored/path" and saved.file_url is None
    backend.storage.upload_file.assert_called_once_with(
        file_bytes=upload[1], filename="upload" + suffix, mime_type=upload[2],
        chat_id=CHAT, message_id=saved.message_id,
    )
    backend.storage.get_url.assert_called_once_with("stored/path")
    question = response.json()["request"]
    assert question["file_path"] is None and question["file_url"] == backend.storage.get_url.return_value
    assert question["message_id"] == str(saved.message_id)


def test_real_storage_contract(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the real storage adapter's bucket, path, expiration and binary payload."""
    client = MagicMock()
    bucket = client.storage.from_.return_value
    bucket.create_signed_url.return_value = {"signedURL": "https://example.invalid/signed"}
    storage = SupabaseFilesStorage(client)
    overrides = app.dependency_overrides.copy()
    overrides[get_supabase_storage] = lambda: storage
    monkeypatch.setattr(app, "dependency_overrides", overrides)
    upload = picture()
    response = backend.send(upload)
    assert response.status_code == 200
    path = f"{CHAT}/{response.json()['request']['message_id']}.png"
    client.storage.from_.assert_called_with("files")
    bucket.upload.assert_called_once_with(
        path=path, file=upload[1], file_options={"content-type": "image/png"}
    )
    bucket.create_signed_url.assert_called_once_with(path, 3600)


def test_invalid_attachments(backend: Backend) -> None:
    """Reject MIME mismatch, missing bytes, disguised files and incomplete PNG checksums."""
    raw = picture()[1]
    for data, mime, status in [
        (raw, "image/jpeg", 415), (raw, "image/gif", 415), (b"", "image/png", 422),
        (b"not an image", "image/png", 422), (raw[:-1], "image/png", 422),
        (raw[:-4] + bytes(4), "image/png", 422), (raw, "application/octet-stream", 415),
    ]:
        assert backend.send(("image.png", data, mime)).status_code == status
    backend.assert_no_generation()


def test_size_limits(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce the complete body, per-file byte limits and decoded dimensions."""
    for size, mime in [
        (MAX_IMAGE_BYTES, "image/png"), (MAX_FILE_BYTES, "audio/wav"), (MAX_BODY_BYTES, "video/mp4")
    ]:
        response = backend.send(("upload", bytes(size + 1), mime), model=CLOUD)
        assert response.status_code == 413
    monkeypatch.setattr("src.ai.images.MAX_PIXELS", 8)
    assert backend.send(picture()).status_code == 413
    webp = picture("WEBP")
    with patch("src.ai.images.Image.open") as open_image:
        assert backend.send(webp).status_code == 413
        open_image.assert_not_called()
    backend.assert_no_generation()


def test_decompression_bomb(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Map Pillow's own decompression safety exception to HTTP 413."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 2)
    assert backend.send(picture()).status_code == 413
    backend.assert_no_generation()


def test_animated_picture(backend: Backend) -> None:
    """Keep multi-frame content out of the still-image path."""
    buffer = BytesIO()
    Image.new("RGB", (4, 4), "blue").save(
        buffer, format="PNG", save_all=True, append_images=[Image.new("RGB", (4, 4), "red")]
    )
    response = backend.send(("animation.png", buffer.getvalue(), "image/png"))
    assert response.status_code == 415 and response.json()["detail"] == "animated_image"
    backend.assert_no_generation()


@pytest.mark.parametrize("error,status", [
    (ProviderError("timeout"), 504), (ProviderError("rate_limit"), 429),
    (ProviderError("unavailable"), 503), (ProviderError("invalid_response"), 502),
    (ProviderError("empty_response"), 502), (ProviderError("configuration"), 503),
    (ProviderError("authentication"), 502), (ProviderError("model_not_found"), 503),
    (ProviderError("invalid_request"), 422),
])
def test_provider_failure(backend: Backend, error: ProviderError, status: int) -> None:
    """Map generation errors before any upload, insert or fallback can occur."""
    backend.ollama.generate.side_effect = error
    response = backend.send(picture())
    assert response.status_code == status and response.json() == {"detail": f"provider_{error.code}"}
    backend.gemini.generate.assert_not_awaited()
    backend.storage.upload_file.assert_not_called()
    backend.messages.insert.assert_not_called()


@pytest.mark.parametrize("error,status", [(RuntimeError("private-value"), 503),
                                          (UnsupportedFileException(), 415)])
def test_failed_upload(backend: Backend, error: Exception, status: int) -> None:
    """Never insert messages or remove a preexisting object when an upload fails."""
    backend.storage.upload_file.side_effect = error
    response = backend.send(picture())
    assert response.status_code == status and "private-value" not in response.text
    backend.messages.insert.assert_not_called()
    backend.storage.delete.assert_not_called()


@pytest.mark.parametrize("failure", ["question", "answer", "none"])
def test_persistence_and_retry(backend: Backend, failure: str) -> None:
    """Simulate a committed insert with a lost reply and suppress a later duplicate."""
    request_id = str(uuid4())

    def maybe_fail(message: Message) -> Message:
        """Fail at a specific boundary after the storage upload has succeeded."""
        if (failure, message.message_type) in (("question", "request"), ("answer", "response")):
            raise HTTPException(500, "private-value")
        return saved_row(message)

    backend.messages.insert.side_effect = maybe_fail
    first = backend.send(picture(), request_id=request_id)
    assert first.status_code == (200 if failure == "none" else 503)
    if failure != "none":
        assert first.json() == {"detail": "persistence_failed"}
    question = backend.messages.insert.call_args_list[0].args[0]
    backend.messages.get_by_id.side_effect = None
    backend.messages.get_by_id.return_value = question
    retry = backend.send(picture(), request_id=request_id)
    assert retry.status_code == 409 and retry.json()["detail"] == "request_already_saved"
    backend.messages.get_by_id.assert_called_with(question.message_id)
    backend.ollama.generate.assert_awaited_once()
    backend.storage.upload_file.assert_called_once()
    backend.storage.delete.assert_not_called()
    backend.messages.delete.assert_not_called()
    assert backend.messages.insert.call_count == (1 if failure == "question" else 2)


def test_signing_failed(backend: Backend) -> None:
    """A missing signed URL must not turn a successfully saved pair into a retry."""
    backend.storage.get_url.side_effect = RuntimeError("private-value")
    response = backend.send(picture())
    assert response.status_code == 200 and response.json()["request"]["file_url"] is None
    assert "private-value" not in response.text
    assert backend.messages.insert.call_count == 2
    backend.storage.delete.assert_not_called()


def test_concurrent_retry(backend: Backend) -> None:
    """Allow only one active generation for a duplicate request in the same process."""
    request_id = str(uuid4())
    started, release = Event(), Event()

    async def delayed_reply(request: GenerationRequest) -> GenerationResult:
        """Pause the first generation until the second request has been checked."""
        started.set()
        assert await asyncio.to_thread(release.wait, 10)
        return GenerationResult(text="Hello", model=LOCAL)

    backend.ollama.generate.side_effect = delayed_reply
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(backend.send, request_id=request_id)
        try:
            assert started.wait(5)
            retry = backend.send(request_id=request_id)
            assert retry.status_code == 409 and retry.json()["detail"] == "request_in_progress"
            backend.messages.insert.assert_not_called()
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 200
    backend.ollama.generate.assert_awaited_once()
    assert backend.messages.insert.call_count == 2


def test_retry_after_timeout(backend: Backend) -> None:
    """Release the reservation after timeout so the original ID can be used again."""
    request_id = str(uuid4())
    backend.ollama.generate.side_effect = [
        ProviderError("timeout"), GenerationResult(text="Hello", model=LOCAL),
    ]
    assert backend.send(request_id=request_id).status_code == 504
    backend.messages.insert.assert_not_called()
    assert backend.send(request_id=request_id).status_code == 200
    assert backend.messages.insert.call_count == 2



def make_wav(seconds: int = 1) -> bytes:
    """Generate silent 8 kHz mono PCM with an exact number of samples."""
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", "NONE"))
        stream.writeframes(bytes(seconds * 16000))
    return buffer.getvalue()


def make_mp3() -> bytes:
    """Encode short synthetic silence without needing a microphone or personal media."""
    buffer = BytesIO()
    with av.open(buffer, "w", format="mp3") as media:
        track = media.add_stream("libmp3lame", rate=44100)
        track.codec_context.layout = "mono"
        frame = av.AudioFrame(format="s16", layout="mono", samples=44100)
        frame.sample_rate = 44100
        frame.planes[0].update(bytes(frame.planes[0].buffer_size))
        media.mux(track.encode(frame))
        media.mux(track.encode())
    return buffer.getvalue()


def make_video(seconds: int = 2) -> bytes:
    """Create one small H.264 frame per second so a limit test stays inexpensive."""
    buffer = BytesIO()
    with av.open(buffer, "w", format="mp4") as media:
        track = media.add_stream("libx264", rate=1)
        track.codec_context.width = track.codec_context.height = 64
        track.codec_context.pix_fmt = "yuv420p"
        for index in range(seconds):
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), "blue"))
            frame.pts = index
            media.mux(track.encode(frame))
        media.mux(track.encode())
    return buffer.getvalue()


def make_pdf(pages: int = 1) -> bytes:
    """Build a real PDF page tree entirely in memory."""
    buffer = BytesIO()
    with pikepdf.Pdf.new() as pdf:
        for _ in range(pages):
            pdf.add_blank_page()
        pdf.save(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("mime", ["audio/wav", "audio/mpeg", "video/mp4", "application/pdf"])
def test_local_media_rejection(backend: Backend, mime: str) -> None:
    """Refuse unsupported local inputs without decoding them or contacting Google."""
    response = backend.send(("upload", b"sample", mime), model=LOCAL)
    assert response.status_code == 415
    assert response.json()["detail"] == "unsupported_media_for_model"
    backend.assert_no_generation()


@pytest.mark.parametrize("factory,mime,canonical,kind", [
    (make_wav, "audio/x-wav", "audio/wav", "audio"),
    (make_mp3, "audio/mpeg", "audio/mpeg", "audio"),
    (make_video, "video/mp4", "video/mp4", "video"),
    (make_pdf, "application/pdf", "application/pdf", "pdf"),
])
def test_gemini_media(
    backend: Backend, factory: Callable[[], bytes], mime: str, canonical: str, kind: str,
) -> None:
    """Decode genuine binary uploads and store the exact bytes Gemini received."""
    raw = factory()
    response = backend.send(("wrong.exe", raw, mime), model=CLOUD, content=None)
    assert response.status_code == 200, response.text
    media = backend.gemini.generate.await_args.args[0].attachment
    assert media.mime_type == canonical and media.data == raw
    assert response.json()["request"]["content_type"] == kind
    assert backend.storage.upload_file.call_args.kwargs["file_bytes"] == raw
    assert backend.storage.upload_file.call_args.kwargs["mime_type"] == canonical
    backend.ollama.generate.assert_not_awaited()


@pytest.mark.parametrize("mime", ["audio/wav", "audio/mpeg", "video/mp4", "application/pdf"])
def test_forged_media(backend: Backend, mime: str) -> None:
    """Fail closed on an image carrying an allowed but incorrect media label."""
    response = backend.send(("file", picture()[1], mime), model=CLOUD)
    assert response.status_code == 422
    backend.assert_no_generation()


@pytest.mark.parametrize("factory,mime,limit", [
    (make_wav, "audio/wav", 120), (make_video, "video/mp4", 60), (make_pdf, "application/pdf", 100)
])
def test_exact_media_limits(
    backend: Backend, factory: Callable[[int], bytes], mime: str, limit: int,
) -> None:
    """Accept the exact seconds or page cap and reject any overrun before generation."""
    over = backend.send(("file", factory(limit + 1), mime), model=CLOUD)
    assert over.status_code == 413
    backend.assert_no_generation()
    assert backend.send(("file", factory(limit), mime), model=CLOUD).status_code == 200


def test_restricted_pdf(backend: Backend) -> None:
    """Reject PDFs carrying embedded files even if their outer container is valid."""
    buffer = BytesIO()
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.attachments["extra"] = b"example"
        pdf.save(buffer)
    response = backend.send(("file", buffer.getvalue(), "application/pdf"), model=CLOUD)
    assert response.status_code == 415 and response.json()["detail"] == "unsupported_pdf"
    backend.assert_no_generation()



def test_encrypted_pdf(backend: Backend) -> None:
    """Present encrypted documents as unsupported without prompting for a password."""
    buffer = BytesIO()
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        pdf.save(buffer, encryption=pikepdf.Encryption(owner=str(uuid4()), user=str(uuid4())))
    response = backend.send(("file", buffer.getvalue(), "application/pdf"), model=CLOUD)
    assert response.status_code == 415 and response.json()["detail"] == "unsupported_pdf"
    backend.assert_no_generation()


def test_inconsistent_saved_row(backend: Backend) -> None:
    """Refuse an unexpected saved ID before inserting an answer or signing a URL."""
    backend.messages.insert.side_effect = [saved_row(row("request", "Hi"))]
    response = backend.send(picture())
    assert response.status_code == 503
    backend.messages.insert.assert_called_once()
    backend.storage.get_url.assert_not_called()
    backend.storage.delete.assert_not_called()


def test_real_repository_contract(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the actual repository with a fake Supabase table to verify wire fields and IDs."""
    client = MagicMock()
    table = client.table.return_value
    query = table.select.return_value.eq.return_value
    query.execute.return_value = SimpleNamespace(data=[])
    query.order.return_value.limit.return_value.execute.return_value = SimpleNamespace(data=[])
    stored: list[dict[str, object]] = []

    def insert(payload: dict[str, object]) -> MagicMock:
        """Simulate Supabase returning persisted values with database defaults."""
        stored.append(payload)
        operation = MagicMock()
        operation.execute.return_value = SimpleNamespace(data=[{
            "file_path": None, "file_url": None, "input_tokens": None, "output_tokens": None,
            "total_tokens": None, "created_at": SAVED_AT, **payload,
        }])
        return operation

    table.insert.side_effect = insert
    overrides = app.dependency_overrides.copy()
    overrides[get_messages_repo] = lambda: MessagesRepository(client=client)
    monkeypatch.setattr(app, "dependency_overrides", overrides)
    response = backend.send(picture())
    assert response.status_code == 200
    query.order.assert_called_once_with("created_at", desc=True)
    query.order.return_value.limit.assert_called_once_with(20)
    assert len(stored) == 2 and stored[0]["file_path"] == "stored/path"
    assert all("file_url" not in record for record in stored)
    assert stored[0]["message_id"] == response.json()["request"]["message_id"]
    assert stored[1]["message_id"] == response.json()["data"]["message_id"]
