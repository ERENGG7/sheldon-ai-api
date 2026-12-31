"""Coordinate authenticated AI turns using the existing chat, message and storage services."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from uuid import UUID, uuid5

from fastapi import HTTPException, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from src.ai.errors import ProviderError
from src.ai.gemini import DEFAULT_MODEL
from src.ai.media import EXTENSIONS, read_upload
from src.ai.provider import AIProvider, GenerationRequest, MediaInput, Turn
from src.dependencies.ai import get_gemini_provider, get_ollama_provider
from src.exceptions.storage import UnsupportedFileException
from src.models.message import Message
from src.repository.messages import MessagesRepository
from src.services.chats import ChatService
from src.services.message import MessageService, get_content_type

LOCAL_MODEL = "qwen3.5:9b"
MODELS = {LOCAL_MODEL: "ollama", DEFAULT_MODEL: "gemini"}

_active_requests: set[UUID] = set()
_active_lock = Lock()


class ChatReply(BaseModel):
    """Expose the actual saved messages and generation metadata outside the DB schema."""

    data: Message
    request: Message
    request_id: UUID
    model: str


@contextmanager
def reserve_request(question_id: UUID) -> Iterator[None]:
    """Suppress concurrent retries in this worker without locking model or storage I/O."""
    with _active_lock:
        if question_id in _active_requests:
            raise HTTPException(409, "request_in_progress")
        _active_requests.add(question_id)
    try:
        yield
    finally:
        # Even cancellation or a provider timeout must release the in-memory reservation.
        with _active_lock:
            _active_requests.remove(question_id)


def default_model() -> str:
    """Use local inference by default and fail closed on unknown server settings."""
    name = os.getenv("AI_DEFAULT_MODEL", LOCAL_MODEL)
    if name not in MODELS:
        raise ProviderError("configuration")
    return name


def select_provider(name: str) -> AIProvider:
    """Construct only the requested adapter and never switch a local turn to Gemini."""
    if name not in MODELS:
        raise HTTPException(422, "invalid_model")
    provider = get_ollama_provider() if name == LOCAL_MODEL else get_gemini_provider()
    if provider.model != name:
        raise ProviderError("configuration")
    return provider


def verify_owner(chats: ChatService, chat_id: UUID, user_id: UUID) -> None:
    """Check the verified account against ChatService before reading or saving a turn."""
    try:
        chat = chats.get_by_id(chat_id)
    except IndexError:
        # ChatRepository currently indexes the first row even for an empty result.
        raise HTTPException(404, "chat_not_found") from None
    except HTTPException as error:
        if error.status_code == 404:
            raise HTTPException(404, "chat_not_found") from None
        raise HTTPException(503, "database_unavailable") from None
    except Exception:
        raise HTTPException(503, "database_unavailable") from None
    if chat is None:
        raise HTTPException(404, "chat_not_found")
    if chat.chat_id != chat_id or chat.user_id != user_id:
        raise HTTPException(403, "chat_forbidden")


def load_history(
    messages: MessagesRepository, chat_id: UUID, question_id: UUID
) -> tuple[Turn, ...]:
    """Check the durable ID even outside the last 20 rows, then replay text oldest first."""
    try:
        messages.get_by_id(question_id)
    except HTTPException as error:
        # Only an explicit missing row permits generation. Fail closed on DB errors.
        if error.status_code != 404:
            raise HTTPException(503, "database_unavailable") from None
    except Exception:
        raise HTTPException(503, "database_unavailable") from None
    else:
        raise HTTPException(409, "request_already_saved")

    try:
        # Read rows directly to avoid signing or fetching older attachments.
        newest_first = messages.get_last_messages(chat_id)
    except Exception:
        raise HTTPException(503, "history_unavailable") from None
    history: list[Turn] = []
    for row in reversed(newest_first):
        if row.chat_id != chat_id or row.message_type not in ("request", "response"):
            raise HTTPException(503, "invalid_history")
        if row.message_id == question_id:
            raise HTTPException(409, "request_already_saved")
        if row.content and row.content.strip():
            history.append(Turn(
                role="user" if row.message_type == "request" else "assistant",
                content=row.content,
            ))
    return tuple(history)


def save_pair(
    service: MessageService, question: Message, answer: Message, media: MediaInput | None
) -> tuple[Message, Message]:
    """Upload once and save in order, preserving the deterministic question ID."""
    question_id = question.message_id
    if question_id is None:
        raise HTTPException(500, "missing_question_id")
    if media:
        try:
            # SupabaseFilesStorage derives the object name from chat, ID and suffix.
            question.file_path = service.file_storage.upload_file(
                file_bytes=media.data,
                filename="upload" + EXTENSIONS[media.mime_type],
                mime_type=media.mime_type,
                chat_id=question.chat_id,
                message_id=question_id,
            )
        except UnsupportedFileException:
            raise HTTPException(415, "storage_unsupported_media") from None
        except Exception:
            raise HTTPException(503, "upload_failed") from None

    try:
        # MessageService.insert always assigns a random ID. Use its repository for
        # the question, then let the service allocate the text answer's real ID.
        saved = service.messages.insert(question)
        if (
            saved.message_id != question_id or saved.chat_id != question.chat_id
            or saved.created_at is None
            or saved.message_type != "request" or saved.file_path != question.file_path
        ):
            raise ValueError("Unexpected question row")
        reply = service.insert(answer)
        if (
            reply.message_id is None or reply.message_id == question_id
            or reply.created_at is None
            or reply.chat_id != question.chat_id or reply.message_type != "response"
        ):
            raise ValueError("Unexpected answer row")
    except Exception:
        # A lost response or SELECT policy can hide a committed row. Never delete
        # its file or automatically retry with a new ID after an ambiguous insert.
        raise HTTPException(503, "persistence_failed") from None

    signed_url = None
    if saved.file_path:
        try:
            signed_url = service.file_storage.get_url(saved.file_path)
        except Exception:
            # Both rows are durable. A link failure must not trigger a second turn.
            signed_url = None
    return (
        saved.model_copy(update={"file_path": None, "file_url": signed_url}),
        reply.model_copy(update={"file_path": None, "file_url": None}),
    )


async def generate_reply(
    question: Message,
    request_id: UUID,
    model: str | None,
    file: UploadFile | None,
    user_id: UUID,
    chats: ChatService,
    messages: MessageService,
) -> ChatReply:
    """Authorize, validate, generate asynchronously, then return the two stored rows."""
    chat_id = question.chat_id
    # Supabase uses synchronous I/O. Keep it off FastAPI's event loop.
    await run_in_threadpool(verify_owner, chats, chat_id, user_id)
    name = model if model is not None else default_model()
    if name not in MODELS:
        raise HTTPException(422, "invalid_model")
    question_id = uuid5(chat_id, f"{user_id}:{request_id}:request")
    with reserve_request(question_id):
        history = await run_in_threadpool(load_history, messages.messages, chat_id, question_id)
        media = await read_upload(file, local=name == LOCAL_MODEL) if file else None
        question.message_id = question_id
        question.content_type = get_content_type(media.mime_type) if media else "text"
        text = (question.content or "").strip()
        if not text and not media:
            raise HTTPException(422, "empty_message")
        question.content = text or None

        # No writes before generation. The current question is absent from history.
        provider = select_provider(name)
        result = await provider.generate(GenerationRequest(text=text, attachment=media, history=history))
        answer = Message(
            chat_id=chat_id,
            message_type="response",
            content=result.text,
            file_path=None,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_tokens=result.total_tokens,
        )
        # The conversation might have changed while the provider was working.
        await run_in_threadpool(verify_owner, chats, chat_id, user_id)
        saved, reply = await run_in_threadpool(save_pair, messages, question, answer, media)
        return ChatReply(data=reply, request=saved, request_id=request_id, model=result.model)
