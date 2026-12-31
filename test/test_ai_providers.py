"""Exercise both provider adapters without credentials, network traffic or billable calls."""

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
from src.ai.provider import AIProvider, GenerationRequest, MediaInput, Turn
from src.dependencies.ai import get_gemini_provider, get_ollama_provider


@pytest.fixture
def request_data() -> GenerationRequest:
    """Use identical context, options and sample bytes for both providers."""
    return GenerationRequest(
        text="Какъв е цветът?",
        attachment=MediaInput(data=b"image-data", mime_type="image/png"),
        history=(
            Turn(role="user", content="Ще покажа снимка."),
            Turn(role="assistant", content="Добре."),
        ),
        system_instruction="Отговори с една дума.",
        temperature=0,
        max_output_tokens=32,
    )


def test_gemini_generation(request_data: GenerationRequest) -> None:
    """Check Gemini roles, identity, raw bytes, reasoning exclusion and the provider total."""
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
    assert "Truvera AI" in config.system_instruction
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
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (10, 2, 15)


@pytest.mark.parametrize("think", [False, True])
def test_ollama_generation(request_data: GenerationRequest, think: bool) -> None:
    """Check the Ollama chat body and reasoning removal in both thinking modes."""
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
    assert "Truvera AI" in system["content"] and result.model in system["content"]
    assert request_data.system_instruction in system["content"]
    assert user == {"role": "user", "content": "Ще покажа снимка."}
    assert assistant == {"role": "assistant", "content": "Добре."}
    assert question["role"] == "user" and question["content"] == request_data.text
    assert base64.b64decode(question["images"][0], validate=True) == b"image-data"
    assert result.text == "Синьо"
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (8, 2, 10)


def test_missing_usage() -> None:
    """Keep missing counts distinct from measured zero and omit absent images."""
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
    """Map Google errors and empty completions to stable failure codes."""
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
    """Map local transport, HTTP and malformed response errors to stable failure codes."""
    post = AsyncMock()
    if isinstance(failure, Exception):
        post.side_effect = failure
    else:
        post.return_value = failure
    with patch.object(httpx.AsyncClient, "post", post):
        check_failure(OllamaProvider(), expected)
    post.assert_awaited_once()


def check_failure(provider: AIProvider, expected: str) -> None:
    """Require the expected error without leaking upstream details."""
    with pytest.raises(ProviderError) as error:
        asyncio.run(provider.generate(GenerationRequest(text="Здравей")))
    assert error.value.code == expected
    assert "unused" not in str(error.value)
    assert "API_KEY_INVALID" not in str(error.value)


def test_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read each configuration independently and restrict the Google model selection."""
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
    """Reject remote endpoints and explicit cloud models in the local adapter."""
    with pytest.raises(ProviderError, match="configuration"):
        OllamaProvider(base_url="https://example.org")
    with pytest.raises(ProviderError, match="configuration"):
        OllamaProvider(model="test:cloud")


def test_input_validation() -> None:
    """Allow a captionless image but reject empty turns and invalid output limits."""
    image = MediaInput(data=b"image-data", mime_type="image/jpeg")
    assert GenerationRequest(attachment=image).attachment == image
    with pytest.raises(ValidationError):
        GenerationRequest(text=" ")
    with pytest.raises(ValidationError):
        GenerationRequest(text="Hi", max_output_tokens=0)


def test_gemini_wire_format(request_data: GenerationRequest) -> None:
    """Intercept the actual SDK serialization and verify a single Base64 encoding."""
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
    assert base64.b64decode(image["inlineData"]["data"], validate=True) == b"image-data"
    assert question["text"] == request_data.text
    assert result.text == "Синьо"


def test_gemini_quota_no_retry() -> None:
    """Ensure a quota failure results in exactly one HTTP attempt."""
    reply = httpx.Response(
        429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}
    )
    with (
        patch("socket.getaddrinfo", side_effect=AssertionError("Неочаквана мрежова заявка")),
        patch.object(httpx.AsyncClient, "request", return_value=reply) as send,
    ):
        check_failure(GeminiProvider(api_key="unused"), "rate_limit")
    send.assert_awaited_once()



def test_local_non_image() -> None:
    """The adapter independently blocks PDF bytes even if an endpoint check is skipped."""
    request = GenerationRequest(attachment=MediaInput(data=b"pdf", mime_type="application/pdf"))
    with patch.object(httpx.AsyncClient, "post") as post:
        with pytest.raises(ProviderError, match="unsupported_media"):
            asyncio.run(OllamaProvider().generate(request))
        post.assert_not_awaited()


def test_gemini_mp3_part() -> None:
    """Translate the browser MP3 MIME alias without re-encoding the attachment."""
    request = GenerationRequest(attachment=MediaInput(data=b"audio", mime_type="audio/mpeg"))
    reply = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="OK")]))]
    )
    with patch.object(models.AsyncModels, "generate_content", return_value=reply) as generate:
        asyncio.run(GeminiProvider(api_key="unused").generate(request))
    assert generate.await_args is not None
    parts = generate.await_args.kwargs["contents"][-1].parts
    assert len(parts) == 1
    assert parts[0].inline_data.mime_type == "audio/mp3"
    assert parts[0].inline_data.data == b"audio"
