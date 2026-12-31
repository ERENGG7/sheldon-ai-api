"""Call a preinstalled Ollama model through its loopback chat API."""

import asyncio
import base64
import re
from typing import Any

import httpx

from src.ai.errors import ProviderError, http_error
from src.ai.provider import GenerationRequest, GenerationResult, system_prompt


class OllamaProvider:
    """Send local conversations without downloading models or falling back to a cloud API."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen3.5:9b",
        timeout: float = 120,
    ) -> None:
        """Require a loopback host, a local model and a positive timeout in seconds."""
        model = model.strip()
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL:
            raise ProviderError("configuration") from None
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
        """Append the current user turn once after system instructions and prior messages."""
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": system_prompt(self.model, request.system_instruction),
            }
        ]
        messages.extend(turn.model_dump() for turn in request.history)
        current: dict[str, Any] = {"role": "user", "content": request.text}
        if request.attachment is not None:
            if not request.attachment.mime_type.startswith("image/"):
                raise ProviderError("unsupported_media")
            # Only the internal Ollama JSON API needs Base64, never the browser.
            current["images"] = [base64.b64encode(request.attachment.data).decode("ascii")]
        messages.append(current)

        options: dict[str, int | float] = {"num_predict": request.max_output_tokens}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        return {
            "model": self.model,
            "messages": messages,
            "options": options,
            "think": request.think,
            "stream": False,
        }

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Await one complete response and expose only the final visible text and usage."""
        try:
            # Ignore environment proxies and include model loading in the timeout.
            async with asyncio.timeout(self.timeout), httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout, trust_env=False
            ) as client:
                response = await client.post("/api/chat", json=self._payload(request))
        except (TimeoutError, httpx.TimeoutException):
            raise ProviderError("timeout") from None
        except httpx.RequestError:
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
            text = message.get("content", "")
            if not isinstance(text, str):
                raise ProviderError("invalid_response")
            # Some models embed reasoning in the reply instead of a separate field.
            text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL | re.I).strip()
            if not text:
                raise ProviderError("empty_response")
            return GenerationResult(
                text=text,
                model=body.get("model") or self.model,
                input_tokens=body.get("prompt_eval_count"),
                output_tokens=body.get("eval_count"),
            )
        except ValueError:
            raise ProviderError("invalid_response") from None
