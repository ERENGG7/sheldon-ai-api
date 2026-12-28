from typing import Annotated

from fastapi import APIRouter, Depends
from supabase_auth.types import User

from src.dependencies.dependencies import get_chats_repo, get_current_user
from src.models.chat import Chat
from src.repository.chats import Chats

router = APIRouter(prefix="/chats", tags=["Chats"])


@router.post("/create")
def create_chat(
    chat: Chat,
    chat_repo: Annotated[Chats, Depends(get_chats_repo)],
    user: Annotated[User, Depends(get_current_user)],
):
    chat.user_id = user.id
    response = chat_repo.insert(chat)
    return response
