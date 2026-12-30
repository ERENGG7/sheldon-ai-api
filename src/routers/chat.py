from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends
from supabase_auth.types import User

from src.dependencies.dependencies import get_chats_repo, get_current_user
from src.models.chat import Chat
from src.repository.chats import ChatRepository

router = APIRouter(prefix="/chats", tags=["Chats"])


@router.post("/create")
def create_chat(
    chat: Chat,
    chat_repo: Annotated[ChatRepository, Depends(get_chats_repo)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    chat.user_id = UUID(user.id)
    response = chat_repo.insert(chat)
    return {"data": response}


@router.get("/all")
def get_all(
    chat_repo: Annotated[ChatRepository, Depends(get_chats_repo)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    user_id: UUID = UUID(user.id)
    response = chat_repo.get_all(user_id)
    return {"data": response}


@router.delete("/{chat_id}")
def delete_chat(
    chat_id: UUID,
    chat_repo: Annotated[ChatRepository, Depends(get_chats_repo)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    user_id: UUID = UUID(user.id)
    response = chat_repo.delete(chat_id, user_id)
    return {"data": response}


@router.get("/{chat_id}")
def get_by_id(
    chat_id: UUID,
    chat_repo: Annotated[ChatRepository, Depends(get_chats_repo)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    response = chat_repo.get_by_id(chat_id)
    return {"data": response}
