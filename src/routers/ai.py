"""Маршрути за избор на модел и нов отговор в съществуващ, защитен разговор."""

from collections.abc import AsyncGenerator, Callable, Coroutine
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from supabase import Client
from supabase_auth.types import User

from src.ai.errors import ProviderError
from src.ai.service import MODELS, ChatReply, ChatRequest, default_model, generate_reply
from src.dependencies.dependencies import get_chats_repo, get_current_user, get_supabase_client
from src.exceptions.supabase_exceptions import (
    MissingSupabaseKeyException,
    MissingSupabaseUrlException,
)
from src.models.chat import Chat
from src.repository.messages import MessagesRepository
from src.repository.repository import Repository

# Пет MiB изображение заемат около 6,67 MiB след Base64. Оставяме място и
# за въпроса, но ограничаваме цялата заявка преди преобразуването от JSON.
MAX_BODY_BYTES = 7 * 1024 * 1024
PROVIDER_STATUS = {
    "rate_limit": 429,
    "timeout": 504,
    "configuration": 503,
    "unavailable": 503,
    "model_not_found": 503,
    # Грешка в ключа на сървъра не означава, че потребителят трябва да влезе отново.
    "authentication": 502,
    "invalid_request": 422,
    "invalid_response": 502,
    "empty_response": 502,
}


class LimitedRequest(Request):
    """Брои получените байтове дори при липсващ или неточен Content-Length."""

    async def stream(self) -> AsyncGenerator[bytes, None]:
        """Спира четенето при превишаване на лимита, преди да се натрупа цялото тяло."""
        size = 0
        async for chunk in super().stream():
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                raise HTTPException(413, "request_too_large")
            yield chunk


class AIRoute(APIRoute):
    """Прилага ограничението и обработката на грешки само за двата нови маршрута."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Обвива стандартния обработчик, включително проверката на входа и зависимостите."""
        handle = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            """Преобразува грешките в кратки кодове без ключове, история и прикачени данни."""
            try:
                return await handle(LimitedRequest(request.scope, request.receive))
            except RequestValidationError:
                # Стандартното описание понякога повтаря целия невалиден вход.
                raise HTTPException(422, "invalid_request") from None
            except ProviderError as error:
                status = PROVIDER_STATUS.get(error.code, 502)
                raise HTTPException(status, f"provider_{error.code}") from None
            except (MissingSupabaseKeyException, MissingSupabaseUrlException):
                raise HTTPException(503, "database_unavailable") from None
            except StarletteHTTPException as error:
                if error.status_code == 401:
                    raise HTTPException(
                        401, "unauthenticated", headers={"WWW-Authenticate": "Bearer"}
                    ) from None
                raise
            except Exception:
                # Непредвидена грешка, например при връзката с услугата за вход.
                # Никога не изпращаме съобщението на вътрешното изключение на клиента.
                raise HTTPException(500, "internal_error") from None

        return guarded


class AIError(BaseModel):
    """Описва в OpenAPI краткия код на грешката, който клиентът получава в полето detail."""

    detail: str


# Описваме общите грешки само за двата маршрута, без да засягаме останалите.
router = APIRouter(
    tags=["AI"],
    route_class=AIRoute,
    responses={code: {"model": AIError} for code in (401, 500, 503)},
)


def get_messages_repo(
    client: Annotated[Client, Depends(get_supabase_client)],
) -> MessagesRepository:
    """FastAPI подава съществуващия клиент на Supabase. Не създаваме втора база или сесия."""
    return MessagesRepository(client=client)


@router.get("/ai/models")
def list_models(
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Показва разрешените модели след вход. Не изпраща пробни заявки и не харчи квота."""
    return {
        "data": {
            "default_model": default_model(),
            "models": [{"model": name, "provider": source} for name, source in MODELS.items()],
        }
    }


@router.post(
    "/chats/{chat_id}/generate",
    # За статус 422 FastAPI обикновено описва списък с грешки. Тук
    # описваме действителния отговор, който съдържа един текстов код.
    responses={code: {"model": AIError} for code in (403, 404, 409, 413, 415, 422, 429, 502, 504)},
)
async def generate(
    chat_id: UUID,
    payload: ChatRequest,
    user: Annotated[User, Depends(get_current_user)],
    chats: Annotated[Repository[Chat], Depends(get_chats_repo)],
    messages: Annotated[MessagesRepository, Depends(get_messages_repo)],
) -> dict[str, ChatReply]:
    """Добавя един въпрос и отговор. Идентичността идва от проверения токен, не от JSON."""
    # FastAPI разрешава зависимостите преди извикването на функцията.
    # await изчаква резултата, без да задържа цикъла за останалите заявки.
    reply = await generate_reply(payload, chat_id, UUID(user.id), chats, messages)
    return {"data": reply}
