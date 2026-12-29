"""Свързва двата AI доставчика със съществуващите разговори и съобщения."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from uuid import UUID, uuid5

from fastapi import HTTPException
from pydantic import UUID4, BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from src.ai.errors import ProviderError
from src.ai.gemini import DEFAULT_MODEL
from src.ai.images import Attachment, validate_image
from src.ai.provider import AIProvider, GenerationRequest, GenerationResult, Turn
from src.dependencies.ai import get_gemini_provider, get_ollama_provider
from src.models.chat import Chat
from src.models.message import Message
from src.repository.messages import MessagesRepository
from src.repository.repository import Repository

# Клиентът избира само от тези имена. Сървърът не приема адрес, ключ или системни инструкции.
LOCAL_MODEL = "qwen3.5:9b"
MODELS = {LOCAL_MODEL: "ollama", DEFAULT_MODEL: "gemini"}


# Пазим само идентификаторите на незавършените заявки в текущия процес.
# Заключването защитава множеството, без да спира разговорите на други потребители.
_active_requests: set[UUID] = set()
_active_lock = Lock()


@contextmanager
def reserve_request(question_id: UUID) -> Iterator[None]:
    """Допуска само един опит за същия въпрос в процеса до края на записването."""
    with _active_lock:
        if question_id in _active_requests:
            raise HTTPException(409, "request_in_progress")
        _active_requests.add(question_id)
    try:
        # Извикванията към модела и базата се изпълняват извън заключената част.
        yield
    finally:
        # Освобождаваме номера и при грешка, изтекъл срок или отменена заявка.
        # При следващ опит проверяваме в базата дали вече има записан въпрос.
        with _active_lock:
            _active_requests.remove(question_id)


class ChatRequest(BaseModel):
    """Данните за един ход. При повторно изпращане клиентът запазва същия request_id."""

    # Едно поле за снимка, а не списък. Забраната на допълнителни полета
    # предотвратява и подаването на чужд user_id, история или настройки на сървъра.
    model_config = ConfigDict(extra="forbid")
    request_id: UUID4
    model: str | None = None
    content: str = Field(default="", max_length=16_000)
    image: Attachment | None = None


class ChatReply(GenerationResult):
    """Отговорът на модела заедно с идентификаторите на двата записани реда."""

    chat_id: UUID
    request_id: UUID
    request_message_id: UUID
    message_id: UUID


def default_model() -> str:
    """Избира локалния модел по подразбиране, за да не изпращаме неволно данни в облака."""
    name = os.getenv("AI_DEFAULT_MODEL", LOCAL_MODEL)
    if name not in MODELS:
        raise ProviderError("configuration")
    return name


def select_provider(name: str) -> AIProvider:
    """Създава само избрания доставчик и сверява действителната му настройка с избора."""
    if name not in MODELS:
        raise HTTPException(422, "invalid_model")
    provider = get_ollama_provider() if name == LOCAL_MODEL else get_gemini_provider()
    if provider.model != name:
        # Не подменяме модела при различие между .env и заявката.
        raise ProviderError("configuration")
    return provider


def verify_owner(chats: Repository[Chat], chat_id: UUID, user_id: UUID) -> None:
    """Сравнява собственика с удостоверения потребител, преди да се четат или пишат съобщения."""
    try:
        chat = chats.get_by_id(chat_id)
    except IndexError:
        # Съществуващото хранилище взема първия ред и при празен резултат.
        raise HTTPException(404, "chat_not_found") from None
    except Exception:
        # Неработеща база не е доказателство за липсващ разговор.
        raise HTTPException(503, "database_unavailable") from None
    if chat is None:
        raise HTTPException(404, "chat_not_found")
    if chat.chat_id != chat_id or chat.user_id != user_id:
        raise HTTPException(403, "chat_forbidden")


def load_history(
    messages: MessagesRepository, chat_id: UUID, request_message_id: UUID
) -> tuple[Turn, ...]:
    """Отказва повторен запис и връща до 20 предишни съобщения в реда на разговора."""
    try:
        # Търсим по първичен ключ и извън последните 20 реда. Така и закъснял
        # повторен опит след прекъсване не добавя втори път същия въпрос.
        previous = messages.get_by_id(request_message_id)
    except IndexError:
        previous = None
    except Exception:
        raise HTTPException(503, "database_unavailable") from None
    if previous is not None:
        raise HTTPException(409, "request_already_saved")

    try:
        newest_first = messages.get_last_messages(chat_id)
    except Exception:
        raise HTTPException(503, "history_unavailable") from None

    history: list[Turn] = []
    # Хранилището връща най-новите първи. Моделът трябва да види първо въпроса,
    # после неговия отговор. Не променяме списъка, който сме получили от базата.
    for row in reversed(newest_first):
        if row.chat_id != chat_id or row.message_type not in ("request", "response"):
            # Отказваме цялата заявка, вместо да издадем чужда история или
            # да тълкуваме неочаквана роля като системна инструкция.
            raise HTTPException(503, "invalid_history")
        if row.message_id == request_message_id:
            raise HTTPException(409, "request_already_saved")
        if row.content and row.content.strip():
            # Не изтегляме файлове от стари съобщения и не изпращаме file_path.
            history.append(Turn(
                role="user" if row.message_type == "request" else "assistant",
                content=row.content,
            ))
    return tuple(history)


def save_pair(
    messages: MessagesRepository, question: Message, answer: Message
) -> None:
    """Записва първо въпроса и после отговора. Двете операции не са обща транзакция."""
    try:
        messages.insert(question)
        messages.insert(answer)
    except Exception:
        # Възможно е първият запис да е успешен, а вторият да е отказан.
        # Не изтриваме редове и не повтаряме с нови идентификатори на сляпо.
        raise HTTPException(503, "persistence_failed") from None


async def generate_reply(
    payload: ChatRequest,
    chat_id: UUID,
    user_id: UUID,
    chats: Repository[Chat],
    messages: MessagesRepository,
) -> ChatReply:
    """Проверява достъпа, генерира един отговор и го връща след успешно записване."""
    # Операциите със Supabase са синхронни. Изпълняваме ги в работна нишка,
    # за да може FastAPI да обслужва и други потребители през това време.
    await run_in_threadpool(verify_owner, chats, chat_id, user_id)
    text = payload.content.strip()
    if not text and payload.image is None:
        raise HTTPException(422, "empty_message")

    name = payload.model if payload.model is not None else default_model()
    provider = select_provider(name)
    image = None
    if payload.image is not None:
        # Разопаковането на пикселите също е синхронна операция.
        image = await run_in_threadpool(validate_image, payload.image)

    # Идентификаторите са възпроизводими за този потребител, разговор и опит.
    # При отделни процеси разчитаме и на уникалността на ключовете в базата.
    question_id = uuid5(chat_id, f"{user_id}:{payload.request_id}:request")
    answer_id = uuid5(chat_id, f"{user_id}:{payload.request_id}:response")
    with reserve_request(question_id):
        history = await run_in_threadpool(load_history, messages, chat_id, question_id)
        # Въпросът още не е записан и се подава само тук. Доставчикът добавя
        # споделената системна инструкция отделно от предишните реплики.
        result = await provider.generate(GenerationRequest(text=text, image=image, history=history))

        # Пазим надписа, но не и байтовете на снимката. При липса на надпис
        # оставяме обозначение, за да не създадем ред без съдържание и без път.
        question = Message(
            message_id=question_id,
            chat_id=chat_id,
            message_type="request",
            content_type="image" if image else "text",
            content=text or "[Image]",
            file_path=None,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
        )
        answer = Message(
            message_id=answer_id,
            chat_id=chat_id,
            message_type="response",
            content=result.text,
            file_path=None,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_tokens=result.total_tokens,
        )
        # Докато чакаме модела, разговорът може да е изтрит или прехвърлен.
        await run_in_threadpool(verify_owner, chats, chat_id, user_id)
        await run_in_threadpool(save_pair, messages, question, answer)
        # В Message няма поле за модел. Връщаме името на клиента, без да
        # променяме схемата или да добавяме технически данни към самия текст.
        return ChatReply(
            **result.model_dump(),
            chat_id=chat_id,
            request_id=payload.request_id,
            request_message_id=question_id,
            message_id=answer_id,
        )
