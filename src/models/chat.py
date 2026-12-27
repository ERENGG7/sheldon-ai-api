from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class Chat(BaseModel):
    
    chat_id: UUID
    user_id: UUID
    title: str
    created_at: datetime
    total_tokens: int = 0

