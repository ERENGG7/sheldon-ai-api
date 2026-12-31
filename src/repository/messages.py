import logging
from uuid import UUID

from fastapi import HTTPException
from postgrest import APIResponse
from postgrest.exceptions import APIError
from postgrest.types import JSON
from supabase import Client

from src.models.message import Message
from src.repository.repository import Repository

if __name__ == "__main__":
    from dotenv import load_dotenv

    from src.dependencies.dependencies import get_supabase_key_url
    from src.models.supabase_config import Config

    load_dotenv()


#TODO: Replace the HTTPExceptions with custom ones
logger = logging.getLogger(__name__)
class MessagesRepository:
    def __init__(self, *, client: Client):
        self.client = client

    def get_all(self, uid: UUID) -> list[Message]:
        try:
            response: APIResponse = (
                self.client.table("messages")
                .select("*")
                .eq("chat_id", uid)
                .order("created_at", desc=True)
                .execute()
            )
            rows: list[JSON] = response.data or []
            return [Message.model_validate(row) for row in rows]
        except APIError as error:
            logger.error(error) 
            raise HTTPException(status_code=400, detail="fail") from error

    def get_by_id(self, uid: UUID) -> Message:
        try:
            response: APIResponse = (
                self.client.table("messages")
                .select("*")
                .eq("message_id", uid)
                .execute()
            )
            rows: list[JSON] = response.data or []
            if not rows:
                raise HTTPException(status_code=404, detail="Message not found")
            return Message.model_validate(rows[0])
        except APIError as error:
            logger.error(error) 
            raise HTTPException(status_code=400, detail="fail") from error

    def delete(self, uid: UUID) -> Message:
        try:
            try:
                response: APIResponse = (
                    self.client.table("messages")
                    .delete()
                    .eq("message_id", uid)
                    .execute()
                )

                rows: list[JSON] = response.data
                if not rows:
                    raise HTTPException(
                        status_code=500,
                        detail="Insert succeeded but returned no row; check RLS SELECT policy or client key.",
                    )
                return Message.model_validate(rows[0])
            except APIError as error:
                logger.error(error) 
                raise HTTPException(status_code=400, detail="fail") from error
        except APIError as error:
            raise HTTPException(status_code=400, detail="fail") from error

    def insert(self, item: Message) -> Message:
        try:
            payload = item.model_dump(
                mode="json", exclude_none=True, exclude={"file_url"}
            )
            response: APIResponse = (
                self.client.table("messages").insert(payload).execute()
            )

            rows: list[JSON] = response.data
            if not rows:
                raise HTTPException(
                    status_code=500,
                    detail="Insert succeeded but returned no row; check RLS SELECT policy or client key.",
                )
            return Message.model_validate(rows[0])
        except APIError as error:
            logger.error(error) 
            raise HTTPException(status_code=400, detail="fail") from error

    def get_last_messages(self, uid: UUID) -> list[Message]:
        """Returns the last 20 requests and responses from the conversation. The list is given to the model, uid: chat_id"""

        try:
            response: APIResponse = (
                self.client.table("messages")
                .select("*")
                .eq("chat_id", uid)
                .order("created_at", desc=True)
                .limit(20)
                .execute()
            )
            rows: list[JSON] = response.data or []
            return [Message.model_validate(row) for row in rows]
        except APIError as error:
            raise HTTPException(status_code=400, detail="fail") from error


if __name__ == "__main__":
    config: Config = get_supabase_key_url()

    repo: Repository = MessagesRepository(
        client=Client(
            supabase_key=config.supabase_key,
            supabase_url=config.supabase_url,
        )
    )
    logger.debug(isinstance(repo, Repository))
