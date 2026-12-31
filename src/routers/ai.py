"""Expose authenticated model discovery and multipart generation in an existing chat."""

import json
from collections.abc import AsyncGenerator, Callable, Coroutine
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import UUID4, BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from supabase_auth.types import User

from src.ai.errors import ProviderError
from src.ai.gemini import DEFAULT_MODEL
from src.ai.images import FORMATS
from src.ai.media import EXTENSIONS, MAX_FILE_BYTES
from src.ai.service import MODELS, ChatReply, default_model, generate_reply
from src.dependencies.dependencies import get_chat_service, get_current_user, get_message_service
from src.exceptions.supabase_exceptions import (
    MissingSupabaseKeyException,
    MissingSupabaseUrlException,
)
from src.models.message import Message
from src.services.chats import ChatService
from src.services.message import MessageService

# Leave space for the JSON field and multipart boundaries, including chunked requests.
MAX_BODY_BYTES = MAX_FILE_BYTES + 1024 * 1024
PROVIDER_STATUS = {
    "unsupported_media": 415,
    "rate_limit": 429,
    "timeout": 504,
    "configuration": 503,
    "unavailable": 503,
    "model_not_found": 503,
    # A bad provider key should never make the frontend refresh a user's session.
    "authentication": 502,
    "invalid_request": 422,
    "invalid_response": 502,
    "empty_response": 502,
}


class LimitedRequest(Request):
    """Count actual bytes even if Content-Length is missing or incorrect."""

    async def stream(self) -> AsyncGenerator[bytes, None]:
        """Stop parsing immediately when the request exceeds the multipart budget."""
        size = 0
        async for chunk in super().stream():
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                raise HTTPException(413, "request_too_large")
            yield chunk


class AIRoute(APIRoute):
    """Limit size and sanitize errors only on AI routes."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Wrap FastAPI validation, authentication and route execution."""
        handle = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            """Avoid echoing credentials, raw inputs or upstream failures."""
            try:
                if request.method == "POST":
                    mime = request.headers.get("content-type", "").split(";", 1)[0].strip()
                    if mime.lower() != "multipart/form-data":
                        raise HTTPException(415, "multipart_required")
                return await handle(LimitedRequest(request.scope, request.receive))
            except RequestValidationError:
                raise HTTPException(422, "invalid_request") from None
            except ProviderError as error:
                status = PROVIDER_STATUS.get(error.code, 502)
                raise HTTPException(status, f"provider_{error.code}") from None
            except (MissingSupabaseKeyException, MissingSupabaseUrlException):
                raise HTTPException(503, "database_unavailable") from None
            except StarletteHTTPException as error:
                if error.status_code == 400:
                    raise HTTPException(400, "invalid_multipart") from None
                if error.status_code == 401:
                    raise HTTPException(
                        401, "unauthenticated", headers={"WWW-Authenticate": "Bearer"}
                    ) from None
                raise
            except Exception:
                raise HTTPException(500, "internal_error") from None

        return guarded


class AIError(BaseModel):
    """Describe the short error code returned to the frontend."""

    detail: str


router = APIRouter(
    tags=["AI"],
    route_class=AIRoute,
    responses={code: {"model": AIError} for code in (401, 500, 503)},
)


def parse_message(raw: str, chat_id: UUID) -> Message:
    """Validate a serialized Message while keeping ownership, paths and usage server-only."""
    try:
        fields = json.loads(raw)
        if not isinstance(fields, dict) or fields.keys() - Message.model_fields.keys():
            raise ValueError
        # Accept the shared model's null placeholders as well as a compact form.
        for key in ("message_id", "file_path", "file_url", "created_at",
                    "input_tokens", "output_tokens", "total_tokens"):
            if fields.get(key) is not None:
                raise ValueError
            fields[key] = None
        fields.setdefault("content", None)
        message = Message.model_validate(fields)
    except (ValueError, RecursionError):
        raise HTTPException(422, "invalid_message") from None
    if message.chat_id != chat_id or message.message_type != "request":
        raise HTTPException(422, "invalid_message")
    if len(message.content or "") > 16_000:
        raise HTTPException(422, "message_too_long")
    # Ignore any supplied content_type. The service derives it from validated bytes.
    return message


@router.get("/ai/models")
def list_models(user: Annotated[User, Depends(get_current_user)]) -> dict[str, Any]:
    """List accepted media for each model without contacting either provider."""
    return {"data": {
        "default_model": default_model(),
        "models": [
            {"model": name, "provider": source,
             "media_types": list(EXTENSIONS) if name == DEFAULT_MODEL else list(FORMATS)}
            for name, source in MODELS.items()
        ],
    }}


@router.post(
    "/chats/{chat_id}/generate",
    responses={code: {"model": AIError} for code in (400, 403, 404, 409, 413, 415, 422, 429, 502, 504)},
)
async def generate(
    request: Request,
    chat_id: UUID,
    message: Annotated[str, Form(description="JSON Message with chat_id, message_type=request and optional content")],
    request_id: Annotated[UUID4, Form()],
    user: Annotated[User, Depends(get_current_user)],
    chats: Annotated[ChatService, Depends(get_chat_service)],
    messages: Annotated[MessageService, Depends(get_message_service)],
    model: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
) -> ChatReply:
    """Save one question and its AI answer for the authenticated chat owner."""
    # FastAPI caches the parsed form. Check all parts before choosing any single value.
    form = await request.form()
    if set(form) - {"message", "request_id", "model", "file"} or len(form.multi_items()) != len(form):
        raise HTTPException(422, "invalid_form")
    if "model" in form and not model:
        raise HTTPException(422, "invalid_model")
    if "file" in form and file is None:
        raise HTTPException(422, "invalid_file")
    return await generate_reply(
        parse_message(message, chat_id), request_id, model, file, UUID(user.id), chats, messages
    )
