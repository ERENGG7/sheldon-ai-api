"""Общи данни и правила за работа с моделите, независими от HTTP и от базата данни."""

from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Turn(BaseModel):
    """Едно предишно съобщение. Само сървърът може да задава системни инструкции."""

    # При четене от базата request става user, а response става assistant.
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ImageInput(BaseModel):
    """Съдържание и формат на една снимка, без път до файл или външен адрес."""

    # Подаваме оригиналните байтове. Всеки доставчик ги кодира по свой начин.
    # Форматът описва данните, но не замества проверката на файла при качване.
    data: bytes = Field(min_length=1, repr=False)
    mime_type: Literal["image/png", "image/jpeg", "image/webp"]


class GenerationRequest(BaseModel):
    """Въпрос, контекст и настройки за един отговор. Не пази състояние между заявки."""

    # При сгрешено име на настройка искаме ясна грешка, вместо тя да се пренебрегне.
    model_config = ConfigDict(extra="forbid")

    text: str = ""
    image: ImageInput | None = None
    # Историята е от най-старото към най-новото съобщение, без текущия въпрос.
    # Резултатът от get_last_messages() е в обратен ред и се обръща преди подаване.
    history: tuple[Turn, ...] = ()
    # Допълнителните указания са за сървъра. Не ги приемаме от формата за чат.
    system_instruction: str = ""
    # Без зададена температура моделът използва собствената си настройка.
    # По-ниска температура обикновено означава по-малко вариации в отговора.
    temperature: float | None = Field(default=None, ge=0, le=2)
    # Ограничаваме дължината в токени, които могат да са и части от думи.
    max_output_tokens: int = Field(default=1024, gt=0)
    # При Ollama изключваме размисъла по подразбиране за по-бърз разговор.
    think: bool = False

    @model_validator(mode="after")
    def check_content(self) -> Self:
        """Допуска снимка без надпис, но спира празна заявка преди мрежовото извикване."""
        if not self.text.strip() and self.image is None:
            raise ValueError("Необходим е текст или изображение.")
        return self


class GenerationResult(BaseModel):
    """Видимият отговор, използваният модел и отчетените токени за един ход."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1)
    model: str = Field(min_length=1)
    # Входът включва инструкциите и подадената история. Изходът е броят
    # генерирани токени според доставчика, а не броят думи в текста.
    # None означава липса на измерване. Нула е валидна отчетена стойност.
    input_tokens: int | None = Field(default=None, ge=0, strict=True)
    output_tokens: int | None = Field(default=None, ge=0, strict=True)
    total_tokens: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def complete_total(self) -> Self:
        """Запазва официалния сбор, защото може да включва и токени за размисъл."""
        if (
            self.total_tokens is None
            and self.input_tokens is not None
            and self.output_tokens is not None
        ):
            self.total_tokens = self.input_tokens + self.output_tokens
        return self


class AIProvider(Protocol):
    """Договор за взаимозаменяеми доставчици. Не изисква наследяване на общ клас."""

    model: str

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Обработва request и връща текста, модела и статистиката за токените.

        Извикващият код използва await, за да изчака отговора, без да блокира
        останалите задачи. При неуспех получава изключение ProviderError.
        """
        ...


def system_prompt(model: str, instruction: str) -> str:
    """Включва името на модела и указанията от сървъра в общата системна инструкция."""
    # Историята и въпросът се предават отделно, за да останат с правилните роли.
    prompt = (
        "Ти си Sheldon AI, асистент с изкуствен интелект, разработен като университетски проект. "
        f"Използваш модела {model}. При въпрос за модела посочи точно това име. "
        "Отговаряй на езика на потребителя, включително на български и английски. "
        "На български пиши естествено, граматически правилно и на кирилица. "
        "Бъди полезен, точен и кратък. Когато не си сигурен, кажи какво не знаеш. "
        "Не твърди, че имаш функции, достъп до външни инструменти или услуги, "
        "които не са ти предоставени."
    )
    return f"{prompt}\n{instruction.strip()}" if instruction.strip() else prompt
