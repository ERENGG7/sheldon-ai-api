"""Use the asynchronous Google Gen AI SDK for inline multimodal generation."""

import asyncio

import httpx
from google import genai
from google.genai import errors, types
from pydantic import SecretStr

from src.ai.errors import ProviderError, http_error
from src.ai.provider import GenerationRequest, GenerationResult, system_prompt

# Free-tier eligibility depends on the Google project. Never switch models on error.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FREE_TIER_MODELS = {DEFAULT_MODEL, "gemini-3.1-flash-lite"}


def _contents(request: GenerationRequest) -> list[types.Content]:
    """Translate roles and append the current attachment and optional caption exactly once."""
    contents = [
        types.Content(
            role="model" if turn.role == "assistant" else "user",
            parts=[types.Part.from_text(text=turn.content)],
        )
        for turn in request.history
    ]
    parts: list[types.Part] = []
    if request.attachment is not None:
        media = request.attachment
        # Browsers and Storage use audio/mpeg. Gemini documents the audio/mp3 alias.
        mime = "audio/mp3" if media.mime_type == "audio/mpeg" else media.mime_type
        parts.append(types.Part.from_bytes(data=media.data, mime_type=mime))
    if request.text.strip():
        parts.append(types.Part.from_text(text=request.text))
    contents.append(types.Content(role="user", parts=parts))
    return contents


class GeminiProvider:
    """Connect to a single configured Gemini Developer API model."""

    def __init__(
        self, *, api_key: str, model: str = DEFAULT_MODEL, timeout: float = 60
    ) -> None:
        """Check the API key, model allowlist and timeout in seconds before connecting."""
        if not api_key.strip() or model not in FREE_TIER_MODELS or timeout <= 0:
            raise ProviderError("configuration")
        self._api_key = SecretStr(api_key.strip())
        self.model = model
        self.timeout = timeout

    async def _send(self, request: GenerationRequest) -> types.GenerateContentResponse:
        """Close both clients on cancellation and let the SDK encode raw media exactly once."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt(self.model, request.system_instruction),
            max_output_tokens=request.max_output_tokens,
            temperature=request.temperature,
        )
        async with httpx.AsyncClient(trust_env=False) as http:
            options = types.HttpOptions(
                httpx_async_client=http,
                base_url="https://generativelanguage.googleapis.com",
                timeout=int(self.timeout * 1000),  # SDK timeout in milliseconds.
                # A hidden retry could spend extra quota.
                retry_options=types.HttpRetryOptions(attempts=1),
            )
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
        """Bound total latency and normalize SDK errors, visible text and reported token counts."""
        try:
            async with asyncio.timeout(self.timeout):
                response = await self._send(request)
        except errors.APIError as error:
            # Inspect the reason privately because an invalid key can produce HTTP 400.
            invalid_key = "API_KEY_INVALID" in str(error.details) or (
                "api key not valid" in (error.message or "").lower()
            )
            raise http_error(error.code, invalid_key=invalid_key) from None
        except (TimeoutError, httpx.TimeoutException):
            raise ProviderError("timeout") from None
        except httpx.RequestError:
            raise ProviderError("unavailable") from None
        except ValueError:
            raise ProviderError("invalid_response") from None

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
            raise ProviderError("invalid_response") from None
