import os
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from supabase import Client

from src.auth.supabase import SupabaseAuth
from src.exceptions.supabase_exceptions import (
    MissingSupabaseKeyException,
    MissingSupabaseUrlException,
)
from src.models.supabase_config import Config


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
