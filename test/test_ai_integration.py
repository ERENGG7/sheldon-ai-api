"""Проверки на реалните маршрути на FastAPI с имитации на Supabase, Gemini и Ollama."""

import asyncio
import base64
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from supabase_auth.errors import AuthError

from src.ai import service
from src.ai.errors import ProviderError
from src.ai.images import MAX_IMAGE_BYTES
from src.ai.provider import GenerationRequest, GenerationResult
from src.dependencies.dependencies import get_chats_repo, get_supabase_client
from src.main import app
from src.models.chat import Chat
from src.models.message import Message
from src.repository.chats import Chats
from src.repository.messages import MessagesRepository
from src.routers.ai import MAX_BODY_BYTES, get_messages_repo

OWNER = uuid4()
CHAT = uuid4()
URL = f"/chats/{CHAT}/generate"
LOCAL = "qwen3.5:9b"
CLOUD = "gemini-3.5-flash-lite"


@dataclass
class Backend:
    """Обединява тестовия клиент и обектите, чиито извиквания проверяваме."""

    client: TestClient
    db: MagicMock
    chats: MagicMock
    messages: MagicMock
    gemini: MagicMock
    ollama: MagicMock

    def assert_no_generation(self) -> None:
        """Доказва, че отказана заявка не е стигнала до модел или до запис."""
        self.gemini.generate.assert_not_awaited()
        self.ollama.generate.assert_not_awaited()
        self.messages.insert.assert_not_called()


def fake_provider(model: str) -> MagicMock:
    """Връща асинхронна имитация с известни броячи, за да проверим записаните стойности."""
    provider = MagicMock(model=model)
    provider.generate = AsyncMock(return_value=GenerationResult(
        text="Здравей!", model=model, input_tokens=12, output_tokens=3, total_tokens=17
    ))
    return provider


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Iterator[Backend]:
    """Запазва истинската проверка на Bearer заглавката, но спира външните извиквания."""
    db = MagicMock()
    db.auth.get_user.return_value = SimpleNamespace(user=SimpleNamespace(id=str(OWNER)))
    chats = MagicMock(spec=Chats)
    chats.get_by_id.return_value = Chat(chat_id=CHAT, user_id=OWNER, title="Проба")
    messages = MagicMock(spec=MessagesRepository)
    # Както в хранилището на проекта, празният резултат от rows[0] дава IndexError.
    messages.get_by_id.side_effect = IndexError
    messages.get_last_messages.return_value = []
    gemini, ollama = fake_provider(CLOUD), fake_provider(LOCAL)

    def test_db() -> MagicMock:
        """Подменя клиента преди създаване на реална връзка към Supabase."""
        return db

    def test_chats() -> MagicMock:
        """Дава на маршрута само тестовото хранилище за разговори."""
        return chats

    def test_messages() -> MagicMock:
        """Записите остават в имитацията и никога не достигат споделената база."""
        return messages

    # След всяка проверка pytest възстановява оригиналните зависимости.
    overrides = app.dependency_overrides.copy()
    overrides[get_supabase_client] = test_db
    overrides[get_chats_repo] = test_chats
    overrides[get_messages_repo] = test_messages
    monkeypatch.setattr(app, "dependency_overrides", overrides)
    monkeypatch.setattr(service, "get_gemini_provider", Mock(return_value=gemini))
    monkeypatch.setattr(service, "get_ollama_provider", Mock(return_value=ollama))
    monkeypatch.delenv("AI_DEFAULT_MODEL", raising=False)
    with TestClient(app, headers={"Authorization": "Bearer unused"}) as client:
        yield Backend(client, db, chats, messages, gemini, ollama)


def payload(**changes: object) -> dict[str, object]:
    """Създава нов идентификатор за всяко логическо изпращане от интерфейса."""
    return {"request_id": str(uuid4()), "content": "Здравей", **changes}


def row(role: str, text: str, chat_id: UUID = CHAT) -> Message:
    """Създава стар ред с конкретна роля и разговор за проверка на контекста."""
    return Message.model_validate({
        "message_id": uuid4(), "chat_id": chat_id, "message_type": role,
        "content": text, "file_path": None, "input_tokens": None,
        "output_tokens": None, "total_tokens": None,
    })


def picture(fmt: str = "PNG") -> dict[str, str]:
    """Генерира истинска малка снимка в паметта, без да чете лични файлове."""
    buffer = BytesIO()
    Image.new("RGB", (4, 4), "blue").save(buffer, format=fmt)
    return {
        "mime_type": f"image/{fmt.lower()}",
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def test_models(backend: Backend) -> None:
    """Проверява точния списък и локалния избор по подразбиране без пробна генерация."""
    response = backend.client.get("/ai/models")
    assert response.status_code == 200
    assert response.json()["data"] == {
        "default_model": LOCAL,
        "models": [
            {"model": LOCAL, "provider": "ollama"},
            {"model": CLOUD, "provider": "gemini"},
        ],
    }
    backend.assert_no_generation()


@pytest.mark.parametrize("model", [LOCAL, CLOUD])
def test_generate_and_save(backend: Backend, model: str) -> None:
    """Проверява избора, двете роли, точния модел в отговора и токените само върху отговора."""
    body = payload(model=model)
    response = backend.client.post(URL, json=body)
    assert response.status_code == 200
    backend.db.auth.get_user.assert_called_once()
    selected, other = (
        (backend.gemini, backend.ollama) if model == CLOUD else (backend.ollama, backend.gemini)
    )
    selected.generate.assert_awaited_once()
    other.generate.assert_not_awaited()
    question, answer = [call.args[0] for call in backend.messages.insert.call_args_list]
    assert question.chat_id == answer.chat_id == CHAT
    assert question.content == "Здравей" and question.message_type == "request"
    assert question.input_tokens is question.output_tokens is question.total_tokens is None
    assert answer.content == "Здравей!" and answer.message_type == "response"
    assert (answer.input_tokens, answer.output_tokens, answer.total_tokens) == (12, 3, 17)
    assert response.json()["data"] == {
        "request_id": body["request_id"], "chat_id": str(CHAT),
        "request_message_id": str(question.message_id), "message_id": str(answer.message_id),
        "model": model, "text": answer.content, "input_tokens": 12,
        "output_tokens": 3, "total_tokens": 17,
    }


def test_default_and_history(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Обръща редовете, запазва ролите и подава текущия въпрос само веднъж, извън историята."""
    monkeypatch.setenv("AI_DEFAULT_MODEL", CLOUD)
    backend.messages.get_last_messages.return_value = [
        row("response", "София"), row("request", "Столица на България?")
    ]
    assert backend.client.post(URL, json=payload()).status_code == 200
    backend.messages.get_last_messages.assert_called_once_with(CHAT)
    request = backend.gemini.generate.await_args.args[0]
    assert [(turn.role, turn.content) for turn in request.history] == [
        ("user", "Столица на България?"), ("assistant", "София")
    ]
    assert request.text == "Здравей"
    assert request.system_instruction == ""  # Общата инструкция се добавя от доставчика.


@pytest.mark.parametrize("field", ["user_id", "base_url", "provider", "system_instruction", "history"])
def test_untrusted_fields(backend: Backend, field: str) -> None:
    """Отхвърля опит за подмяна на самоличността, адреса или контекста чрез JSON."""
    response = backend.client.post(URL, json=payload(**{field: "private-value"}))
    assert response.status_code == 422 and "private-value" not in response.text
    backend.messages.get_last_messages.assert_not_called()
    backend.assert_no_generation()


@pytest.mark.parametrize("model", ["", "other", "gemini-3.1-flash-lite", "qwen3.5:cloud"])
def test_invalid_model(backend: Backend, model: str) -> None:
    """Дори разпознаваемо име извън двата разрешени модела се отказва."""
    response = backend.client.post(URL, json=payload(model=model))
    assert response.status_code == 422 and response.json()["detail"] == "invalid_model"
    backend.assert_no_generation()


def test_mismatched_environment(backend: Backend) -> None:
    """Несъответствие с настройките на сървъра не води до подмяна на модела."""
    backend.ollama.model = "other"
    assert backend.client.post(URL, json=payload()).status_code == 503
    backend.assert_no_generation()


def test_no_credentials(backend: Backend) -> None:
    """И двата маршрута изискват вход, преди да се извърши заявка към базата."""
    del backend.client.headers["Authorization"]
    for response in (backend.client.get("/ai/models"), backend.client.post(URL, json=payload())):
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
    backend.db.auth.get_user.assert_not_called()
    backend.chats.get_by_id.assert_not_called()
    backend.messages.get_by_id.assert_not_called()
    backend.assert_no_generation()


def test_invalid_session(backend: Backend) -> None:
    """Невалидна сесия се отхвърля от съществуващата зависимост, без четене на разговор."""
    backend.db.auth.get_user.side_effect = AuthError("bad signature", None)
    response = backend.client.post(URL, json=payload())
    assert response.status_code == 401
    backend.chats.get_by_id.assert_not_called()
    backend.messages.get_last_messages.assert_not_called()
    backend.assert_no_generation()


@pytest.mark.parametrize("case, status", [("foreign", 403), ("missing", 404), ("failure", 503)])
def test_chat_access(backend: Backend, case: str, status: int) -> None:
    """Различава чужд разговор, липсващ ред и повреда, без да прочете съобщения."""
    if case == "foreign":
        backend.chats.get_by_id.return_value.user_id = uuid4()
    else:
        backend.chats.get_by_id.side_effect = IndexError if case == "missing" else RuntimeError
    response = backend.client.post(URL, json=payload())
    assert response.status_code == status
    backend.messages.get_by_id.assert_not_called()
    backend.messages.get_last_messages.assert_not_called()
    backend.assert_no_generation()


def test_owner_changed(backend: Backend) -> None:
    """Ако достъпът е отнет по време на генериране, не записваме и не връщаме отговора."""
    backend.chats.get_by_id.side_effect = [
        Chat(chat_id=CHAT, user_id=owner, title="Проба") for owner in (OWNER, uuid4())
    ]
    response = backend.client.post(URL, json=payload())
    assert response.status_code == 403 and "Здравей!" not in response.text
    backend.ollama.generate.assert_awaited_once()
    backend.messages.insert.assert_not_called()


@pytest.mark.parametrize("case", ["foreign", "role", "read_error"])
def test_bad_history(backend: Backend, case: str) -> None:
    """Чужди редове, непознати роли и грешки при четене спират изпращането към модела."""
    message = row("request", "private-value")
    if case == "foreign":
        message.chat_id = uuid4()
    elif case == "role":
        message = message.model_copy(update={"message_type": "system"})
    else:
        backend.messages.get_last_messages.side_effect = RuntimeError("private-value")
    backend.messages.get_last_messages.return_value = [message]
    response = backend.client.post(URL, json=payload(model=CLOUD))
    assert response.status_code == 503 and "private-value" not in response.text
    backend.assert_no_generation()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_image(backend: Backend, fmt: str) -> None:
    """Проверява декодирането и записването на надписа без двоичните данни на снимката."""
    item = picture(fmt)
    response = backend.client.post(URL, json=payload(image=item))
    assert response.status_code == 200
    image = backend.ollama.generate.await_args.args[0].image
    assert image.mime_type == item["mime_type"]
    assert image.data == base64.b64decode(item["data"])
    saved = backend.messages.insert.call_args_list[0].args[0]
    assert saved.content_type == "image" and saved.content == "Здравей"
    assert saved.file_path is None


def test_image_only(backend: Backend) -> None:
    """При снимка без надпис обозначението остава в базата, а моделът получава само снимката."""
    response = backend.client.post(URL, json=payload(model=CLOUD, image=picture(), content=""))
    assert response.status_code == 200
    assert backend.gemini.generate.await_args.args[0].text == ""
    assert backend.messages.insert.call_args_list[0].args[0].content == "[Image]"


def test_invalid_attachments(backend: Backend) -> None:
    """Отхвърля повече от една снимка, несъответстващ тип, лош Base64 и повредени пиксели."""
    valid = picture()
    truncated = base64.b64encode(base64.b64decode(valid["data"])[:-18]).decode("ascii")
    for image, status in [
        ([valid, valid], 422),
        ({**valid, "mime_type": "application/pdf"}, 415),
        ({**valid, "mime_type": "image/jpeg"}, 415),
        ({**valid, "data": "%%%"}, 422),
        ({**valid, "data": "YWJj"}, 422),
        ({**valid, "data": truncated}, 422),
    ]:
        response = backend.client.post(URL, json=payload(image=image))
        assert response.status_code == status
    backend.assert_no_generation()


def test_size_limits(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверява поотделно размера на файла, цялата заявка и броя разопаковани пиксели."""
    item = picture()
    item["data"] = base64.b64encode(bytes(MAX_IMAGE_BYTES + 1)).decode("ascii")
    assert backend.client.post(URL, json=payload(image=item)).status_code == 413
    assert backend.client.post(URL, json=payload(content="a" * MAX_BODY_BYTES)).status_code == 413
    monkeypatch.setattr("src.ai.images.MAX_PIXELS", 15)
    assert backend.client.post(URL, json=payload(image=picture())).status_code == 413
    backend.assert_no_generation()


@pytest.mark.parametrize(
    "error,status",
    [
        (ProviderError("rate_limit", 429), 429),
        (ProviderError("timeout"), 504),
        (ProviderError("unavailable"), 503),
        (ProviderError("model_not_found", 404), 503),
        (ProviderError("empty_response"), 502),
        (ProviderError("invalid_response"), 502),
        (ProviderError("authentication", 401), 502),
    ],
)
def test_provider_failure(backend: Backend, error: ProviderError, status: int) -> None:
    """При грешка връщаме общ код, без да пазим въпроса или да го препращаме другаде."""
    model = CLOUD if error.code in ("rate_limit", "authentication") else LOCAL
    provider, other = (
        (backend.gemini, backend.ollama) if model == CLOUD else (backend.ollama, backend.gemini)
    )
    provider.generate.side_effect = error
    response = backend.client.post(URL, json=payload(model=model))
    assert response.status_code == status
    assert response.json() == {"detail": f"provider_{error.code}"}
    other.generate.assert_not_awaited()
    backend.messages.insert.assert_not_called()


@pytest.mark.parametrize("partial", [False, True])
def test_retry(backend: Backend, partial: bool) -> None:
    """Повторение след пълен или частичен запис не добавя втори въпрос или нова генерация."""
    body = payload()
    if partial:
        backend.messages.insert.side_effect = [None, HTTPException(400, "private-value")]
    first = backend.client.post(URL, json=body)
    assert first.status_code == (503 if partial else 200)
    assert "private-value" not in first.text
    if partial:
        assert first.json() == {"detail": "persistence_failed"}
    question = backend.messages.insert.call_args_list[0].args[0]
    backend.messages.get_by_id.side_effect = None
    backend.messages.get_by_id.return_value = question
    retry = backend.client.post(URL, json=body)
    assert retry.status_code == 409 and retry.json()["detail"] == "request_already_saved"
    backend.messages.get_by_id.assert_called_with(question.message_id)
    backend.ollama.generate.assert_awaited_once()
    assert backend.messages.insert.call_count == 2


def test_failed_first_insert(backend: Backend) -> None:
    """Без потвърден запис на въпроса не се опитваме да запишем самостоятелен отговор."""
    backend.messages.insert.side_effect = RuntimeError("private-value")
    response = backend.client.post(URL, json=payload())
    assert response.status_code == 503 and response.json() == {"detail": "persistence_failed"}
    backend.messages.insert.assert_called_once()


def test_concurrent_retry(backend: Backend) -> None:
    """Докато първата заявка чака модела, втора със същия номер не харчи нова квота."""
    body = payload()
    started = Event()
    release = Event()

    async def delayed_reply(request: GenerationRequest) -> GenerationResult:
        """Забавя само първия отговор, за да изпратим втория въпрос точно по същото време."""
        if not started.is_set():
            started.set()
            # Изчакваме в отделна нишка, за да може FastAPI да приеме и втория опит.
            assert await asyncio.to_thread(release.wait, 10)
        return GenerationResult(text="Готово", model=LOCAL)

    backend.ollama.generate.side_effect = delayed_reply
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(backend.client.post, URL, json=body)
        try:
            assert started.wait(5)
            retry = backend.client.post(URL, json=body)
            assert retry.status_code == 409
            assert retry.json() == {"detail": "request_in_progress"}
            backend.messages.insert.assert_not_called()
        finally:
            # Освобождаваме първата заявка и ако някоя проверка се провали.
            release.set()
        assert first.result(timeout=5).status_code == 200
    backend.ollama.generate.assert_awaited_once()
    assert backend.messages.insert.call_count == 2


def test_retry_after_timeout(backend: Backend) -> None:
    """След изтекъл срок няма записан въпрос и същият номер може да се използва отново."""
    body = payload()
    backend.ollama.generate.side_effect = [
        ProviderError("timeout"),
        GenerationResult(text="Успех", model=LOCAL),
    ]
    assert backend.client.post(URL, json=body).status_code == 504
    backend.messages.insert.assert_not_called()
    assert backend.client.post(URL, json=body).status_code == 200
    assert backend.messages.insert.call_count == 2


def test_incomplete_png_end(backend: Backend) -> None:
    """Отхвърля PNG без пълна контролна сума на последния блок, дори пикселите да се четат."""
    item = picture()
    raw = base64.b64decode(item["data"])
    for damaged in (raw[:-3], raw[:-1] + b"\x00"):
        item["data"] = base64.b64encode(damaged).decode("ascii")
        response = backend.client.post(URL, json=payload(image=item))
        assert response.status_code == 422 and response.json()["detail"] == "invalid_image"
    backend.assert_no_generation()


def test_webp_before_allocation(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверява лимита за WebP, преди декодерът да задели памет за пикселите."""
    item = picture("WEBP")
    # С малко изображение и намален лимит доказваме реда на проверките без голям разход.
    monkeypatch.setattr("src.ai.images.MAX_PIXELS", 15)
    with patch("src.ai.images.Image.open") as open_image:
        response = backend.client.post(URL, json=payload(image=item))
        open_image.assert_not_called()
    assert response.status_code == 413 and response.json()["detail"] == "image_too_large"
    backend.assert_no_generation()


def test_decompression_bomb(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Симулира защитата на Pillow от прекомерно разширяване при декомпресия на PNG."""
    item = picture()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 7)
    response = backend.client.post(URL, json=payload(image=item))
    assert response.status_code == 413 and response.json()["detail"] == "image_too_large"
    backend.assert_no_generation()


def test_animated_picture(backend: Backend) -> None:
    """Не допуска анимация с два кадъра през полето за единична статична снимка."""
    buffer = BytesIO()
    first = Image.new("RGB", (4, 4), "red")
    second = Image.new("RGB", (4, 4), "blue")
    first.save(buffer, format="PNG", save_all=True, append_images=[second])
    item = {"mime_type": "image/png", "data": base64.b64encode(buffer.getvalue()).decode()}
    response = backend.client.post(URL, json=payload(image=item))
    assert response.status_code == 415 and response.json()["detail"] == "animated_image"
    backend.assert_no_generation()


def test_error_schema(backend: Backend) -> None:
    """Сверява защитените маршрути и типа на detail в OpenAPI с реална грешка при проверка."""
    schema = backend.client.get("/openapi.json").json()
    for path, method in (("/ai/models", "get"), ("/chats/{chat_id}/generate", "post")):
        operation = schema["paths"][path][method]
        assert {"HTTPBearer": []} in operation["security"]
        assert "401" in operation["responses"]

    # По подразбиране FastAPI описва грешка 422 със списък от подробности,
    # а тук умишлено връщаме само код, за да не разкрием подадените данни.
    responses = schema["paths"]["/chats/{chat_id}/generate"]["post"]["responses"]
    ref = responses["422"]["content"]["application/json"]["schema"]["$ref"]
    error = schema["components"]["schemas"][ref.split("/")[-1]]
    assert error["properties"]["detail"]["type"] == "string"
    response = backend.client.post(URL, json={"content": "Здравей"})
    assert response.status_code == 422 and response.json() == {"detail": "invalid_request"}
    backend.assert_no_generation()
