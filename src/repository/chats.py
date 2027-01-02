import logging
from uuid import UUID

from fastapi import HTTPException
from postgrest import APIResponse
from postgrest.exceptions import APIError
from postgrest.types import JSON
from supabase import Client

from src.models.chat import Chat
from src.repository.repository import Repository

if __name__ == "__main__":
    from dotenv import load_dotenv

    from src.dependencies.dependencies import get_supabase_key_url
    from src.models.supabase_config import Config

    load_dotenv()

logger = logging.getLogger(__name__)


# TODO: Replace the HTTPExceptions with custom ones
class ChatRepository:
    def __init__(self, *, client: Client):
        self.client = client

    def get_all(self, uid: UUID) -> list[Chat]:
        """Return all of the user's conversations. uid: user_id"""
        try:
            response: APIResponse = (
                self.client.table("chats")
                .select("*")
                .eq("user_id", uid)
                .order("created_at", desc=True)
                .execute()
            )

            rows: list[JSON] = response.data or []
            return [Chat.model_validate(row) for row in rows]
        except APIError as error:
            logger.error(error)
            raise HTTPException(status_code=400, detail="fail") from error

    def get_by_id(self, uid: UUID) -> Chat:
        try:
            response: APIResponse = (
                self.client.table("chats").select("*").eq("chat_id", uid).execute()
            )

            rows: list[JSON] = response.data or []
            return Chat.model_validate(rows[0])
        except APIError as error:
            logger.error(error)
            raise HTTPException(status_code=400, detail="fail") from error

    def delete(self, uid: UUID, user_uid: UUID) -> Chat:
        """uid: chat_id. Only the user can delete his own chats"""
        try:
            response: APIResponse = (
                self.client.table("chats")
                .delete()
                .eq("chat_id", uid)
                .eq("user_id", user_uid)
                .execute()
            )

            rows: list[JSON] = response.data
            if not rows:
                raise HTTPException(
                    status_code=500,
                    detail="Insert succeeded but returned no row; check RLS SELECT policy or client key.",
                )
            return Chat.model_validate(rows[0])
        except APIError as error:
            logger.error(error)
            raise HTTPException(status_code=400, detail="fail") from error

    def insert(self, item: Chat) -> Chat:
        try:
            payload = item.model_dump(mode="json", exclude_none=True)
            response: APIResponse = self.client.table("chats").insert(payload).execute()

            rows: list[JSON] = response.data
            if not rows:
                raise HTTPException(
                    status_code=500,
                    detail="Insert succeeded but returned no row; check RLS SELECT policy or client key.",
                )
            return Chat.model_validate(rows[0])
        except APIError as error:
            logger.error(error)
            raise HTTPException(status_code=400, detail="fail") from error

    def update_tokens(self, chat_id: UUID, token_count) -> Chat:
        try:
            current_token_count = APIResponse = (
                self.client.table("chats")
                .select("total_tokens")
                .eq("chat_id", chat_id)
                .single()
                .execute()
            )
            new_token_count = (
                current_token_count.data["total_tokens"] or 0
            ) + token_count
            response: APIResponse = (
                self.client.table("chats")
                .update({"total_tokens": new_token_count})
                .eq("chat_id", chat_id)
                .execute()
            )

            rows: list[JSON] = response.data or []
            if not rows:
                raise HTTPException(
                    status_code=500,
                    detail="Update succeeded but returned no row; check RLS SELECT policy or client key.",
                )
            return Chat.model_validate(rows[0])
        except APIError as error:
            logger.error(error)
            raise HTTPException(status_code=400, detail="Update failed") from error

    def set_pinned(self, chat_id: UUID, pinned: bool) -> Chat:
        try:
            payload = {"pinned": pinned}
            response: APIResponse = (
                self.client.table("chats")
                .update(payload)
                .eq("chat_id", chat_id)
                .single()
                .execute()
            )

            rows: list[JSON] = response.data or []
            if not rows:
                raise HTTPException(
                    status_code=500,
                    detail="Insert succeeded but returned no row; check RLS SELECT policy or client key.",
                )
            return Chat.model_validate(rows[0])
        except APIError as error:
            logger.error(error)
            raise HTTPException(status_code=400, detail="fail") from error


if __name__ == "__main__":
    config: Config = get_supabase_key_url()

    repo: Repository = ChatRepository(
        client=Client(
            supabase_key=config.supabase_key,
            supabase_url=config.supabase_url,
        )
    )
    logger.debug(isinstance(repo, Repository))
