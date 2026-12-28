import os
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from supabase import AuthError, Client

from src.auth.supabase import SupabaseAuth
from src.exceptions.supabase_exceptions import (
    MissingSupabaseKeyException,
    MissingSupabaseUrlException,
)
from src.models.supabase_config import Config
from src.repository.chats import Chats
from src.repository.repository import Repository

bearer = HTTPBearer()


@lru_cache
def get_supabase_key_url() -> Config:
    supabase_key: str | None = os.getenv("SUPABASE_KEY")
    supabase_url: str | None = os.getenv("SUPABASE_URL")

    if not supabase_url:
        raise MissingSupabaseUrlException("Missing SUPABASE_URL in env")
    if not supabase_key:
        raise MissingSupabaseKeyException("Missing SUPABASE_KEY in env. Secret key")

    return Config(supabase_key=supabase_key, supabase_url=supabase_url)


@lru_cache
def get_supabase_client(
    config: Annotated[Config, Depends(get_supabase_key_url)],
) -> Client:
    supabase_key: str = config.supabase_key
    supabase_url: str = config.supabase_url

    return Client(supabase_url=supabase_url, supabase_key=supabase_key)


@lru_cache
def get_auth(client: Annotated[Client, Depends(get_supabase_client)]) -> SupabaseAuth:
    return SupabaseAuth(client)


@lru_cache
def get_chats_repo(
    client: Annotated[Client, Depends(get_supabase_client)],
) -> Repository:
    return Chats(client=client)


def get_access_token(
    creds: Annotated[HTTPAuthorizationCredentials, Depends(bearer)],
) -> str:
    return creds.credentials


def verify_access_token(
    token: Annotated[str, Depends(get_access_token)],
    client: Annotated[Client, Depends(get_supabase_client)],
) -> None:
    try:
        response = client.auth.get_user(token)
    except AuthError as error:
        if "expired" in error.message.lower():
            raise HTTPException(
                status_code=401,
                detail="Token expired",
                headers={"WWW-Authenticate": "Bearer"},
            ) from error
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    if not response or not response.user:
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
