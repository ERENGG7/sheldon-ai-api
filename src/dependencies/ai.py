"""Build providers on demand after the application has loaded its environment."""

import os

from src.ai.gemini import DEFAULT_MODEL, GeminiProvider
from src.ai.ollama import OllamaProvider
from src.ai.provider import AIProvider


def get_gemini_provider() -> AIProvider:
    """Read the Gemini key only for cloud requests so local chat can run without it."""
    return GeminiProvider(
        api_key=os.getenv("GEMINI_API_KEY", ""),
        model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
    )


def get_ollama_provider() -> AIProvider:
    """Resolve the server root and model tag without connecting or installing anything."""
    return OllamaProvider(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
    )
