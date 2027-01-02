from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends
from supabase_auth.types import User

from src.dependencies.dependencies import get_chat_service, get_current_user
from src.models.chat import Chat
from src.repository.chats import ChatRepository

router = APIRouter(prefix="/chats", tags=["Chats"])


@router.post("/create")
def create_chat(
    chat: Chat,
    chat_service: Annotated[ChatRepository, Depends(get_chat_service)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    chat.user_id = UUID(user.id)
    response = chat_service.insert(chat)
    return {"data": response}


@router.get("/all")
def get_all(
    chat_service: Annotated[ChatRepository, Depends(get_chat_service)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    user_id: UUID = UUID(user.id)
    response = chat_service.get_all(user_id)
    return {"data": response}


@router.delete("/{chat_id}")
def delete_chat(
    chat_id: UUID,
    chat_service: Annotated[ChatRepository, Depends(get_chat_service)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    user_id: UUID = UUID(user.id)
    response = chat_service.delete(chat_id, user_id)
    return {"data": response}


@router.get("/{chat_id}")
def get_by_id(
    chat_id: UUID,
    chat_service: Annotated[ChatRepository, Depends(get_chat_service)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    response = chat_service.get_by_id(chat_id)
    return {"data": response}


@router.patch("/pin/{chat_id}")
def pin_chat(
    chat_id: UUID,
    chat_service: Annotated[ChatRepository, Depends(get_chat_service)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    response = chat_service.pin(chat_id)
    return {"data": response}
