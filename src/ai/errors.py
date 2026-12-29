"""Превежда различните грешки на двата доставчика в общи, безопасни за показване причини."""

from typing import Literal

ErrorCode = Literal[
    "configuration", "authentication", "rate_limit", "model_not_found",
    "timeout", "unavailable", "invalid_request", "invalid_response", "empty_response",
]


class ProviderError(Exception):
    """Грешка с постоянен код за приложението и незадължителен HTTP статус на доставчика."""

    def __init__(self, code: ErrorCode, status: int | None = None) -> None:
        """Записва само причината и статуса, защото суровият отговор може да съдържа тайни."""
        self.code = code
        self.status = status
        super().__init__(code if status is None else f"{code} (HTTP {status})")


def http_error(status: int, *, invalid_key: bool = False) -> ProviderError:
    """Различава проблем с достъпа, изчерпана квота и временно недостъпна услуга."""
    # Google понякога връща 400 за невалиден ключ вместо обичайните 401 или 403.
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
