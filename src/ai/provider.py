"""Represent one generation independently of HTTP, Supabase and SDK conventions."""

from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Turn(BaseModel):
    """Represent one historical message. Only the server can set the system role."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class MediaInput(BaseModel):
    """Hold validated bytes for a single upload without paths or external URLs."""

    data: bytes = Field(min_length=1, repr=False)
    mime_type: Literal[
        "image/png", "image/jpeg", "image/webp", "audio/wav", "audio/mpeg",
        "video/mp4", "application/pdf",
    ]


class GenerationRequest(BaseModel):
    """Supply chronological history, the current question and server-controlled options."""

    model_config = ConfigDict(extra="forbid")

    text: str = ""
    attachment: MediaInput | None = None
    # Oldest first, excluding the question supplied in text and attachment.
    history: tuple[Turn, ...] = ()
    system_instruction: str = ""
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int = Field(default=1024, gt=0)
    # Disable optional Ollama reasoning by default to limit local latency.
    think: bool = False

    @model_validator(mode="after")
    def check_content(self) -> Self:
        """Allow an attachment without a caption but reject a completely empty turn."""
        if not self.text.strip() and self.attachment is None:
            raise ValueError("Text or an attachment is required.")
        return self


class GenerationResult(BaseModel):
    """Return visible output and measured usage. None means unavailable, zero is valid."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1)
    model: str = Field(min_length=1)
    input_tokens: int | None = Field(default=None, ge=0, strict=True)
    output_tokens: int | None = Field(default=None, ge=0, strict=True)
    total_tokens: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def complete_total(self) -> Self:
        """Only add known counts when the provider omits its total, which may include reasoning."""
        if (
            self.total_tokens is None
            and self.input_tokens is not None
            and self.output_tokens is not None
        ):
            self.total_tokens = self.input_tokens + self.output_tokens
        return self


class AIProvider(Protocol):
    """Define the asynchronous interface shared by the cloud and local adapters."""

    model: str

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Await one completion or raise ProviderError with a sanitized cause."""
        ...


def system_prompt(model: str, instruction: str) -> str:
    """Keep server instructions separate from the conversation and name the selected model."""
    prompt = (
        "Ти си Truvera AI, асистент с изкуствен интелект, разработен като университетски проект. "
        f"Използваш модела {model}. При въпрос за модела посочи точно това име. "
        "Отговаряй на езика на потребителя, включително на български и английски. "
        "На български пиши естествено, граматически правилно и на кирилица. "
        "Бъди полезен, точен и кратък. Когато не си сигурен, кажи какво не знаеш. "
        "Не твърди, че имаш функции, достъп до външни инструменти или услуги, "
        "които не са ти предоставени."
    )
    return f"{prompt}\n{instruction.strip()}" if instruction.strip() else prompt
