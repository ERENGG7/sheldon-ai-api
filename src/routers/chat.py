from typing import Annotated

from fastapi import APIRouter, Depends

from src.dependencies.dependencies import get_chats_repo
from src.models.chat import Chat
from src.repository.chats import Chats

router = APIRouter(prefix="/chats", tags=["Chats"])


@router.post("/create")
def create_chat(chat: Chat, chat_repo: Annotated[Chats, Depends(get_chats_repo)]):
    response = chat_repo.insert(chat)
    return response

