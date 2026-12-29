"""Асинхронен разговор с локалния сървър на Ollama чрез неговия адрес /api/chat."""

import asyncio
import base64
import re
from typing import Any

import httpx

from src.ai.errors import ProviderError, http_error
from src.ai.provider import GenerationRequest, GenerationResult, system_prompt


class OllamaProvider:
    """Изпраща съобщения до вече инсталиран модел. Не изтегля модели автоматично."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen3.5:9b",
        timeout: float = 120,
    ) -> None:
        """Проверява локалния адрес, името и максималното време за чакане в секунди."""
        model = model.strip()
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL:
            raise ProviderError("configuration") from None
        # Разговорите и снимките за локалния модел не трябва да напускат компютъра.
        if (
            url.scheme not in ("http", "https")
            or url.host not in ("localhost", "127.0.0.1", "::1")
            or url.userinfo
            or url.query
            or url.fragment
            or url.path != "/"
            or not model
            or model.lower().endswith((":cloud", "-cloud"))
            or timeout <= 0
        ):
            raise ProviderError("configuration")
        self.base_url = url
        self.model = model
        self.timeout = timeout

    def _payload(self, request: GenerationRequest) -> dict[str, Any]:
        """Подрежда инструкциите, историята и новия въпрос във формата на Ollama."""
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": system_prompt(self.model, request.system_instruction),
            }
        ]
        messages.extend(turn.model_dump() for turn in request.history)
        current: dict[str, Any] = {"role": "user", "content": request.text}
        if request.image is not None:
            # JSON не може да съдържа сурови байтове. Ollama очаква списък с
            # низове в Base64 без префикс за MIME типа, само към текущото съобщение.
            current["images"] = [base64.b64encode(request.image.data).decode("ascii")]
        messages.append(current)

        options: dict[str, int | float] = {"num_predict": request.max_output_tokens}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        return {
            "model": self.model,
            "messages": messages,
            "options": options,
            "think": request.think,
            # Един завършен отговор включва и статистиката за токените.
            "stream": False,
        }

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Изчаква локалния модел без блокиране и връща само крайния отговор."""
        try:
            # Общият срок обхваща и зареждането на модела в паметта.
            # Забраняваме проксита от средата, за да запазим заявката локална.
            async with asyncio.timeout(self.timeout), httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout, trust_env=False
            ) as client:
                response = await client.post("/api/chat", json=self._payload(request))
        except (TimeoutError, httpx.TimeoutException):
            # Прекъсваме бавна заявка, вместо да чакаме неограничено.
            raise ProviderError("timeout") from None
        except httpx.RequestError:
            # Например потребителят е спрял локалния сървър.
            raise ProviderError("unavailable") from None

        if not response.is_success:
            raise http_error(response.status_code)
        try:
            body = response.json()
            if not isinstance(body, dict) or body.get("error") or body.get("done") is False:
                raise ProviderError("invalid_response")
            message = body.get("message")
            if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
                raise ProviderError("invalid_response")
            # Не използваме message.thinking дори ако няма видим отговор.
            # Някои модели вграждат размислите в самия текст с тагове <think>.
            text = message.get("content", "")
            if not isinstance(text, str):
                raise ProviderError("invalid_response")
            text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL | re.I).strip()
            if not text:
                raise ProviderError("empty_response")
            # Ollama брои подадените и генерираните токени поотделно.
            # Общият модел пресмята сбора само ако има и двете стойности.
            return GenerationResult(
                text=text,
                model=body.get("model") or self.model,
                input_tokens=body.get("prompt_eval_count"),
                output_tokens=body.get("eval_count"),
            )
        except ValueError:
            # Невалиден JSON или неочаквани типове данни от сървъра.
            raise ProviderError("invalid_response") from None
