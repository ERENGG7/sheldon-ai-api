"""Проверки на двата доставчика с имитация на мрежовите извиквания, без реални ключове."""

import asyncio
import base64
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from google.genai import errors, models, types
from pydantic import ValidationError

from src.ai.errors import ProviderError
from src.ai.gemini import DEFAULT_MODEL, GeminiProvider
from src.ai.ollama import OllamaProvider
from src.ai.provider import AIProvider, GenerationRequest, ImageInput, Turn
from src.dependencies.ai import get_gemini_provider, get_ollama_provider


@pytest.fixture
def request_data() -> GenerationRequest:
    """Създава еднакъв вход, за да сравним как двата клиента преобразуват данните."""
    return GenerationRequest(
        text="Какъв е цветът?",
        image=ImageInput(data=b"image-data", mime_type="image/png"),
        history=(
            Turn(role="user", content="Ще покажа снимка."),
            Turn(role="assistant", content="Добре."),
        ),
        system_instruction="Отговори с една дума.",
        temperature=0,
        max_output_tokens=32,
    )


def test_gemini_generation(request_data: GenerationRequest) -> None:
    """Проверява ролите, снимката, системните инструкции, отчета и действителната версия."""
    # Използваме истинските типове на библиотеката, но подменяме самото извикване.
    reply = types.GenerateContentResponse(
        model_version=f"{DEFAULT_MODEL}-001",
        candidates=[
            types.Candidate(
                content=types.Content(
                    parts=[
                        types.Part(text="Вътрешен текст", thought=True),
                        types.Part(text="Синьо"),
                    ]
                )
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=2, total_token_count=15
        ),
    )
    provider = GeminiProvider(api_key="unused")
    with patch.object(models.AsyncModels, "generate_content", return_value=reply) as generate:
        result = asyncio.run(provider.generate(request_data))

    generate.assert_awaited_once()
    assert generate.await_args is not None
    args = generate.await_args.kwargs
    assert args["model"] == DEFAULT_MODEL
    config = args["config"]
    assert "Sheldon AI" in config.system_instruction
    assert DEFAULT_MODEL in config.system_instruction
    assert request_data.system_instruction in config.system_instruction
    assert config.temperature == 0 and config.max_output_tokens == 32
    contents = args["contents"]
    assert [turn.role for turn in contents] == ["user", "model", "user"]
    assert [turn.parts[0].text for turn in contents[:-1]] == [
        "Ще покажа снимка.", "Добре."
    ]
    image, question = contents[-1].parts
    assert image.inline_data.data == b"image-data"
    assert image.inline_data.mime_type == "image/png"
    assert question.text == request_data.text
    assert result.text == "Синьо"
    assert result.model == reply.model_version
    # Общият брой може да е по-голям от сбора на видимите токени.
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (10, 2, 15)


@pytest.mark.parametrize("think", [False, True])
def test_ollama_generation(request_data: GenerationRequest, think: bool) -> None:
    """Проверява формата на /api/chat и скриването на размислите и при двата режима."""
    if think:
        request_data = request_data.model_copy(update={"think": True})
    reply = httpx.Response(
        200,
        json={
            "message": {"content": "<think>Анализ</think>Синьо", "thinking": "Скрито"},
            "prompt_eval_count": 8,
            "eval_count": 2,
            "model": "qwen3.5:9b",
        },
    )
    with patch.object(httpx.AsyncClient, "post", return_value=reply) as post:
        result = asyncio.run(OllamaProvider().generate(request_data))

    post.assert_awaited_once()
    assert post.await_args is not None
    assert post.await_args.args == ("/api/chat",)
    body = post.await_args.kwargs["json"]
    assert body["stream"] is False
    assert body["think"] is think
    assert body["model"] == result.model == "qwen3.5:9b"
    assert body["options"] == {"temperature": 0, "num_predict": 32}
    system, user, assistant, question = body["messages"]
    assert system["role"] == "system"
    assert "Sheldon AI" in system["content"] and result.model in system["content"]
    assert request_data.system_instruction in system["content"]
    assert user == {"role": "user", "content": "Ще покажа снимка."}
    assert assistant == {"role": "assistant", "content": "Добре."}
    assert question["role"] == "user" and question["content"] == request_data.text
    assert base64.b64decode(question["images"][0], validate=True) == b"image-data"
    assert result.text == "Синьо"
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (8, 2, 10)


def test_missing_usage() -> None:
    """Липсващите измервания остават None, а реално отчетената нула се запазва."""
    with patch.object(
        models.AsyncModels, "generate_content",
        return_value=types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="OK")]))]
        ),
    ):
        provider = GeminiProvider(api_key="unused")
        result = asyncio.run(provider.generate(GenerationRequest(text="Hi")))
    assert result.input_tokens is result.output_tokens is result.total_tokens is None
    assert result.model == DEFAULT_MODEL

    reply = httpx.Response(200, json={"message": {"content": "OK"}, "eval_count": 0})
    with patch.object(httpx.AsyncClient, "post", return_value=reply) as post:
        result = asyncio.run(OllamaProvider().generate(GenerationRequest(text="Hi")))
    assert result.output_tokens == 0 and result.total_tokens is None
    assert post.await_args is not None
    assert "images" not in post.await_args.kwargs["json"]["messages"][-1]


@pytest.mark.parametrize(
    "failure, expected",
    [
        (
            errors.ClientError(400, {"error": {"details": [{"reason": "API_KEY_INVALID"}]}}),
            "authentication",
        ),
        (errors.ClientError(401, {}), "authentication"),
        (errors.ClientError(403, {}), "authentication"),
        (errors.ClientError(429, {}), "rate_limit"),
        (errors.ServerError(503, {}), "unavailable"),
        (httpx.ConnectError("offline"), "unavailable"),
        (httpx.ReadTimeout("late"), "timeout"),
        (TimeoutError(), "timeout"),
        (types.GenerateContentResponse(candidates=[]), "empty_response"),
    ],
)
def test_gemini_failure(failure: Exception | types.GenerateContentResponse, expected: str) -> None:
    """Проверява отказан достъп, квота, срив, изтекъл срок и липса на отговор без нов опит."""
    generate = AsyncMock()
    if isinstance(failure, Exception):
        generate.side_effect = failure
    else:
        generate.return_value = failure
    with patch.object(models.AsyncModels, "generate_content", generate):
        check_failure(GeminiProvider(api_key="unused"), expected)
    generate.assert_awaited_once()


@pytest.mark.parametrize(
    "failure, expected",
    [
        (httpx.Response(404, json={"error": "missing model"}), "model_not_found"),
        (httpx.Response(429), "rate_limit"),
        (httpx.Response(503), "unavailable"),
        (httpx.ConnectError("offline"), "unavailable"),
        (httpx.ReadTimeout("late"), "timeout"),
        (httpx.Response(200, json={"message": {"thinking": "Скрито"}}), "empty_response"),
        (httpx.Response(200, json={"message": {"content": "  "}}), "empty_response"),
        (httpx.Response(200, text="broken"), "invalid_response"),
        (httpx.Response(200, json={"done": False}), "invalid_response"),
        (
            httpx.Response(200, json={"message": {"content": "OK"}, "eval_count": -1}),
            "invalid_response",
        ),
    ],
)
def test_ollama_failure(failure: Exception | httpx.Response, expected: str) -> None:
    """Различава липсващ модел, мрежова грешка, празен текст и повредени данни."""
    post = AsyncMock()
    if isinstance(failure, Exception):
        post.side_effect = failure
    else:
        post.return_value = failure
    with patch.object(httpx.AsyncClient, "post", post):
        check_failure(OllamaProvider(), expected)
    post.assert_awaited_once()


def check_failure(provider: AIProvider, expected: str) -> None:
    """Проверява общия код на грешката, без да допуска подробности от услугата."""
    with pytest.raises(ProviderError) as error:
        asyncio.run(provider.generate(GenerationRequest(text="Здравей")))
    assert error.value.code == expected
    assert "unused" not in str(error.value)
    assert "API_KEY_INVALID" not in str(error.value)


def test_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверява независимата конфигурация на двете фабрики без четене на реални ключове."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", "test:local")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1234")
    with pytest.raises(ProviderError, match="configuration"):
        get_gemini_provider()
    provider = get_ollama_provider()
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "test:local" and provider.base_url.port == 1234
    monkeypatch.setenv("GEMINI_API_KEY", "unused")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    assert get_gemini_provider().model == "gemini-3.1-flash-lite"
    monkeypatch.setenv("GEMINI_MODEL", "unapproved")
    with pytest.raises(ProviderError, match="configuration"):
        get_gemini_provider()


def test_local_only() -> None:
    """Локалният доставчик отказва външен адрес и модел за облачно изпълнение."""
    with pytest.raises(ProviderError, match="configuration"):
        OllamaProvider(base_url="https://example.org")
    with pytest.raises(ProviderError, match="configuration"):
        OllamaProvider(model="test:cloud")


def test_input_validation() -> None:
    """Разрешава самостоятелна снимка, но отказва празна заявка и невалиден лимит."""
    image = ImageInput(data=b"image-data", mime_type="image/jpeg")
    assert GenerationRequest(image=image).image == image
    with pytest.raises(ValidationError):
        GenerationRequest(text=" ")
    with pytest.raises(ValidationError):
        GenerationRequest(text="Hi", max_output_tokens=0)


def test_gemini_wire_format(request_data: GenerationRequest) -> None:
    """Проверява реалното преобразуване до JSON от библиотеката, без връзка с Google."""
    # Подменяме последната стъпка на HTTP клиента, а не метода за генериране.
    # Забраняваме и търсенето на мрежов адрес, ако библиотеката смени транспорта.
    reply = httpx.Response(
        200, json={"candidates": [{"content": {"parts": [{"text": "Синьо"}]}}]}
    )
    with (
        patch("socket.getaddrinfo", side_effect=AssertionError("Неочаквана мрежова заявка")),
        patch.object(httpx.AsyncClient, "request", return_value=reply) as send,
    ):
        result = asyncio.run(GeminiProvider(api_key="unused").generate(request_data))

    send.assert_awaited_once()
    assert send.await_args is not None
    body = json.loads(send.await_args.kwargs["content"])
    image, question = body["contents"][-1]["parts"]
    # Снимката трябва да е кодирана точно веднъж.
    assert base64.b64decode(image["inlineData"]["data"], validate=True) == b"image-data"
    assert question["text"] == request_data.text
    assert result.text == "Синьо"


def test_gemini_quota_no_retry() -> None:
    """Проверява, че SDK не повтаря изчерпала квотата заявка и не сменя модела."""
    reply = httpx.Response(
        429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}
    )
    with (
        patch("socket.getaddrinfo", side_effect=AssertionError("Неочаквана мрежова заявка")),
        patch.object(httpx.AsyncClient, "request", return_value=reply) as send,
    ):
        check_failure(GeminiProvider(api_key="unused"), "rate_limit")
    send.assert_awaited_once()
