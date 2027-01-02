from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class Chat(BaseModel):
    chat_id: UUID | None = None
    user_id: UUID | None = None
    title: str = Field(min_length=3)
    created_at: datetime | None = None
    total_tokens: int = 0
    pinned: bool = False
