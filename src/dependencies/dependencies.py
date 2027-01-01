import logging
import os
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from supabase import AuthError, Client, ClientOptions, create_client
from supabase_auth.types import User

from src.auth.supabase import SupabaseAuth
from src.exceptions.supabase_exceptions import (
    MissingSupabaseKeyException,
    MissingSupabaseUrlException,
)
from src.models.supabase_config import Config
from src.repository.chats import ChatRepository
from src.repository.messages import MessagesRepository
from src.repository.repository import Repository
from src.services.chats import ChatService
from src.services.message import MessageService
from src.storage.supabase_storage import SupabaseFilesStorage

logger = logging.getLogger(__name__)
bearer = HTTPBearer()


def get_supabase_key_url() -> Config:
    supabase_key: str | None = os.getenv("SUPABASE_KEY")
    supabase_url: str | None = os.getenv("SUPABASE_URL")

    if not supabase_url:
        raise MissingSupabaseUrlException("Missing SUPABASE_URL in env")
    if not supabase_key:
        raise MissingSupabaseKeyException("Missing SUPABASE_KEY in env. Secret key")

    return Config(supabase_key=supabase_key, supabase_url=supabase_url)


def get_supabase_client(
    config: Annotated[Config, Depends(get_supabase_key_url)],
) -> Client:
    """Created new cient per request for both database operations and auth.
    Auth calls can change a client's header and session, so give each one a fresh client.
    Also can replace the secret key with the user's token if we use shared client for every auth operation.

    """
    supabase_key: str = config.supabase_key
    supabase_url: str = config.supabase_url

    return create_client(
        supabase_url=supabase_url,
        supabase_key=supabase_key,
        options=ClientOptions(auto_refresh_token=False, persist_session=False),
    )


@lru_cache
def get_auth(client: Annotated[Client, Depends(get_supabase_client)]) -> SupabaseAuth:
    return SupabaseAuth(client)


@lru_cache
def get_chats_repo(
    client: Annotated[Client, Depends(get_supabase_client)],
) -> Repository:
    return ChatRepository(client=client)


def get_access_token(
    creds: Annotated[HTTPAuthorizationCredentials, Depends(bearer)],
) -> str:
    return creds.credentials


def get_current_user(
    token: Annotated[str, Depends(get_access_token)],
    client: Annotated[Client, Depends(get_supabase_client)],
) -> User:
    try:
        response = client.auth.get_user(token)
    except AuthError as error:
        expired = "expired" in error.message.lower()
        raise HTTPException(
            status_code=401,
            detail="Token expired" if expired else "Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    if not response or not response.user:
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return response.user


@lru_cache
def get_supabase_storage(
    client: Annotated[Client, Depends(get_supabase_client)],
) -> SupabaseFilesStorage:
    return SupabaseFilesStorage(client)


@lru_cache
def get_messages_repo(
    client: Annotated[Client, Depends(get_supabase_client)],
) -> MessagesRepository:
    return MessagesRepository(client=client)


@lru_cache
def get_chat_service(
    storage: Annotated[SupabaseFilesStorage, Depends(get_supabase_storage)],
    chats: Annotated[ChatRepository, Depends(get_chats_repo)],
) -> ChatService:
    return ChatService(chats=chats, file_storage=storage)


@lru_cache
def get_message_service(
    storage: Annotated[SupabaseFilesStorage, Depends(get_supabase_storage)],
    messages: Annotated[ChatRepository, Depends(get_messages_repo)],
) -> MessageService:
    return MessageService(messages=messages, file_storage=storage)
