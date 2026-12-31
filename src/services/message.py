import logging
from uuid import UUID, uuid4

from fastapi import UploadFile

from src.exceptions.storage import FileNotFoundException, UnsupportedFileException
from src.models.message import Message
from src.repository.messages import MessagesRepository
from src.storage.supabase_storage import SupabaseFilesStorage

logger = logging.getLogger(__name__)


def get_content_type(mime_type: str ) -> str:
    if mime_type == "application/pdf":
        return "pdf"
    category = mime_type.split("/")[0]
    if category in ("image", "audio", "video"):
        return category
    raise UnsupportedFileException(f"Unsupported file type: {mime_type}")


class MessageService:
    def __init__(
        self, messages: MessagesRepository, file_storage: SupabaseFilesStorage
    ):
        self.messages = messages
        self.file_storage = file_storage

    def _add_url(self, message: Message) -> Message:
        if message.file_path:  # only messages with a file
            try:
                message.file_url = self.file_storage.get_url(message.file_path)
            except FileNotFoundException:
                logger.warning("Missing file: %s", message.file_path)

        return message

    def get_all(self, chat_id: UUID) -> list[Message]:

        messages = self.messages.get_all(chat_id)
        for message in messages:
            message = self._add_url(message)

        return messages

    def get_by_id(self, uid: UUID) -> Message:
        message = self.messages.get_by_id(uid)
        message = self._add_url(message)
        return message

    def insert(self, message: Message, file: UploadFile | None = None) -> Message:
        message.message_id = uuid4()

        if file:
            message.content_type = get_content_type(file.content_type)
            message.file_path = self.file_storage.upload_file(
                file_bytes=file.file.read(),
                filename=file.filename,
                mime_type=file.content_type,
                chat_id=message.chat_id,
                message_id=message.message_id,
            )

        try:
            saved = self.messages.insert(message)
        except Exception as error:
            logger.error(error)
            if message.file_path:
                self.file_storage.delete(message.file_path)
            raise

        if saved.file_path:
            saved.file_url = self.file_storage.get_url(saved.file_path)
        return saved

    def get_last_messages(self, chat_id: UUID) -> list[Message]:
        messages = self.messages.get_last_messages(chat_id)
        for message in messages:
            message = self._add_url(message)
        return messages
