"""Фабрики за подаване на AI доставчик чрез Depends, без да регистрираме маршрути."""

import os

from src.ai.gemini import DEFAULT_MODEL, GeminiProvider
from src.ai.ollama import OllamaProvider
from src.ai.provider import AIProvider


def get_gemini_provider() -> AIProvider:
    """Създава Gemini само при поискване, за да работи Ollama и без ключ на Google."""
    # main.py зарежда .env при стартиране. Четем ключа тук, а не при импортиране.
    # Така FastAPI може да подаде реализацията на маршрута или да я замени в тест.
    return GeminiProvider(
        api_key=os.getenv("GEMINI_API_KEY", ""),
        model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
    )


def get_ollama_provider() -> AIProvider:
    """Връща доставчик за локалния адрес и модел от средата, без връзка при създаване."""
    # Адресът е на сървъра без /api/chat. Името включва и размера на модела.
    return OllamaProvider(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
    )
