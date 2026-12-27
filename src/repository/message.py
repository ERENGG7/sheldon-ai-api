from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class Message(BaseModel):
    message_id: UUID
    chat_id: UUID
    content: str | None
    file_path: str | None
    content_type: Literal["text", "image", "audio", "video", "pdf"] = Field(
        default="text"
    )
    message_type: Literal[
        "request", "response"
    ]  # Literal is a type hint from Python's typing module that says a value must be one of these exact values, not just any value of that type.
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    created_at: datetime
