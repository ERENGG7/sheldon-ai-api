"""Map provider failures to safe, stable codes without exposing credentials or prompts."""

from typing import Literal

ErrorCode = Literal[
    "configuration", "authentication", "rate_limit", "model_not_found",
    "timeout", "unavailable", "invalid_request", "invalid_response", "empty_response",
    "unsupported_media",
]


class ProviderError(Exception):
    """Carry a short reason and an optional upstream status across provider boundaries."""

    def __init__(self, code: ErrorCode, status: int | None = None) -> None:
        """Discard the upstream body because it can contain sensitive data."""
        self.code = code
        self.status = status
        super().__init__(code if status is None else f"{code} (HTTP {status})")


def http_error(status: int, *, invalid_key: bool = False) -> ProviderError:
    """Separate authentication, quota, timeout and availability failures."""
    # Google may report an invalid API key as HTTP 400.
    if invalid_key or status in (401, 403):
        return ProviderError("authentication", status)
    if status == 429:
        return ProviderError("rate_limit", status)
    if status == 404:
        return ProviderError("model_not_found", status)
    if status in (408, 504):
        return ProviderError("timeout", status)
    if 400 <= status < 500:
        return ProviderError("invalid_request", status)
    return ProviderError("unavailable", status)
