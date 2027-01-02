import logging
from uuid import UUID

from src.exceptions.storage import DeleteFileException
from src.models.chat import Chat
from src.repository.chats import ChatRepository
from src.storage.supabase_storage import SupabaseFilesStorage

logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, *, chats: ChatRepository, file_storage: SupabaseFilesStorage):
        self.chats = chats
        self.file_storage = file_storage

    def get_all(self, uid: UUID) -> list[Chat]:
        return self.chats.get_all(uid)

    def get_by_id(self, uid: UUID) -> Chat:
        return self.chats.get_by_id(uid)

    def insert(self, chat: Chat) -> Chat:
        return self.chats.insert(chat)

    def delete(self, uid: UUID, user_uid: UUID) -> Chat:
        deleted_chat = self.chats.delete(uid, user_uid)

        try:
            self.file_storage.delete_chat_files(str(uid))
        except DeleteFileException:
            logger.warning(
                "Error happened. Maybe there are no files in this chat %s", str(uid)
            )
        return deleted_chat

    def update_tokens(self, uid: UUID, token_count: int) -> Chat:
        return self.chats.update_tokens(uid, token_count)

    def set_pinned(self, uid: UUID, pinned: bool) -> Chat:
        return self.chats.set_pinned(uid, pinned)
