from typing import Protocol
from uuid import UUID


class SupabaseFilesStorage(Protocol):
    def upload_file(
        self,
        *,
        file_bytes: bytes,
        filename: str,
        mime_type: str,
        message_id: UUID,
        chat_id: UUID,
    ) -> str: ...
    def get_file(self, path: str) -> bytes: ...
    def delete(self, path: str) -> str: ...
    def delete_chat_files(self, folder_name: str) -> None: ...
