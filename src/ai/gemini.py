"""Връзка с Gemini Developer API чрез официалния асинхронен клиент на Google."""

import asyncio

import httpx
from google import genai
from google.genai import errors, types
from pydantic import SecretStr

from src.ai.errors import ProviderError, http_error
from src.ai.provider import GenerationRequest, GenerationResult, system_prompt

# Избираме изрично модел с безплатна квота. Типът на проекта в Google AI Studio
# определя таксуването. При грешка не сменяме модела и не повтаряме заявката.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FREE_TIER_MODELS = {DEFAULT_MODEL, "gemini-3.1-flash-lite"}


def _contents(request: GenerationRequest) -> list[types.Content]:
    """Превежда ролите за Gemini и добавя въпроса точно веднъж, след историята."""
    contents = [
        types.Content(
            role="model" if turn.role == "assistant" else "user",
            parts=[types.Part.from_text(text=turn.content)],
        )
        for turn in request.history
    ]
    parts: list[types.Part] = []
    if request.image is not None:
        # Клиентът на Google кодира байтовете при изпращане. Ако ги кодираме
        # предварително, моделът ще получи текст вместо данни за изображение.
        image = request.image
        parts.append(types.Part.from_bytes(data=image.data, mime_type=image.mime_type))
    if request.text.strip():
        parts.append(types.Part.from_text(text=request.text))
    contents.append(types.Content(role="user", parts=parts))
    return contents


class GeminiProvider:
    """Изпраща само подадения контекст към един предварително избран модел на Google."""

    def __init__(
        self, *, api_key: str, model: str = DEFAULT_MODEL, timeout: float = 60
    ) -> None:
        """Проверява ключа, модела и срока в секунди, преди да се свърже с Google."""
        if not api_key.strip() or model not in FREE_TIER_MODELS or timeout <= 0:
            raise ProviderError("configuration")
        # SecretStr прикрива стойността при обичайно извеждане на обекта.
        self._api_key = SecretStr(api_key.strip())
        self.model = model
        self.timeout = timeout

    async def _send(self, request: GenerationRequest) -> types.GenerateContentResponse:
        """Подготвя заявката за Google и затваря връзките дори при прекъсване."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt(self.model, request.system_instruction),
            max_output_tokens=request.max_output_tokens,
            temperature=request.temperature,
        )
        # Избираме изрично httpx, за да обработваме едни и същи мрежови
        # изключения независимо от другите инсталирани библиотеки.
        async with httpx.AsyncClient(trust_env=False) as http:
            options = types.HttpOptions(
                httpx_async_client=http,
                base_url="https://generativelanguage.googleapis.com",
                timeout=int(self.timeout * 1000),  # Google приема милисекунди.
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            # Изключваме корпоративния режим. Използваме само ключа на проекта.
            with genai.Client(
                api_key=self._api_key.get_secret_value(),
                enterprise=False,
                http_options=options,
            ) as client:
                async with client.aio as aio:
                    return await aio.models.generate_content(
                        model=self.model, contents=_contents(request), config=config
                    )

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Изчаква един отговор и преобразува грешките и статистиката в общия формат."""
        try:
            # await позволява на сървъра да обработва и други заявки, докато чака.
            # Ограничаваме общото време, а не само четенето на отделен пакет.
            async with asyncio.timeout(self.timeout):
                response = await self._send(request)
        except errors.APIError as error:
            # При невалиден ключ може да получим общ код 400. Проверяваме причината
            # вътрешно, без да връщаме съобщението на Google или заявката на клиента.
            invalid_key = "API_KEY_INVALID" in str(error.details) or (
                "api key not valid" in (error.message or "").lower()
            )
            raise http_error(error.code, invalid_key=invalid_key) from None
        except (TimeoutError, httpx.TimeoutException):
            raise ProviderError("timeout") from None
        except httpx.RequestError:
            raise ProviderError("unavailable") from None
        except ValueError:
            # Например при повреден JSON от услугата.
            raise ProviderError("invalid_response") from None

        # Свойството text обединява текстовите части без вътрешните разсъждения.
        text = (response.text or "").strip()
        if not text:
            raise ProviderError("empty_response")
        usage = response.usage_metadata
        try:
            return GenerationResult(
                text=text,
                model=response.model_version or self.model,
                input_tokens=usage.prompt_token_count if usage else None,
                output_tokens=usage.candidates_token_count if usage else None,
                total_tokens=usage.total_token_count if usage else None,
            )
        except ValueError:
            # Не записваме невалидни броячи или липсващо име на модела.
            raise ProviderError("invalid_response") from None
