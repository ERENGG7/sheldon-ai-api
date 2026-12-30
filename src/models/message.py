from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class Message(BaseModel):
    message_id: UUID | None = None
    chat_id: UUID
    content: str | None
    file_path: str | None   #only for insert
    file_url: str | None = None  # response only
    content_type: Literal["text", "image", "audio", "video", "pdf"] = Field(
        default="text"
    )
    message_type: Literal["request", "response"]
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    created_at: datetime | None = None
