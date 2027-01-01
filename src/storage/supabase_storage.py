import logging
from pathlib import Path
from uuid import UUID

from storage3.exceptions import StorageApiError
from supabase import Client

from src.exceptions.storage import (
    DeleteFileException,
    FileNotFoundException,
    StorageException,
    UnsupportedFileException,
)

logger = logging.getLogger(__name__)


class SupabaseFilesStorage:
    def __init__(self, client: Client):
        self.client = client

    def upload_file(
        self,
        *,
        file_bytes: bytes,
        filename: str,
        mime_type: str,
        message_id: UUID,
        chat_id: UUID,
    ) -> str:
        path = f"{chat_id}/{message_id}{Path(filename).suffix.lower()}"
        try:
            self.client.storage.from_("files").upload(
                path=path,
                file=file_bytes,
                file_options={"content-type": mime_type},
            )
        except StorageApiError as error:
            logger.error("status: %s detail: %s", error.status, error.message)
            if str(error.status) == "415":
                raise UnsupportedFileException(
                    "Unsupported file type: {mime_type}"
                ) from error

            raise StorageException("Could not upload file") from error
        return path

    def get_url(self, path: str, expires_in: int = 3600) -> str | None:
        """
        Parameters
               path
                   file path to be downloaded, including the current file name.
               expires_in
                   number of seconds until the signed URL expires.
        """
        try:
            response = self.client.storage.from_("files").create_signed_url(
                path, expires_in
            )
        except StorageApiError as error:
            raise FileNotFoundException("File not found") from error
        return response["signedURL"]

    def delete(self, path: str) -> str:
        """
        Deletes files within the same bucket

               Parameters for client.storage.remove
               paths
                   An array or list of files to be deletes, including the path and file name. For example [`folder/image.png`].
        """
        try:
            removed = self.client.storage.from_("files").remove([path])
        except StorageApiError as error:
            raise DeleteFileException("Could not delete file") from error

        if not removed:
            raise FileNotFoundException("File not found")
        return path

    def delete_chat_files(self, folder_name: str) -> None:
        """Deletes every file stored under the chat_id folder. folder name: str(chat_id)"""
        bucket = self.client.storage.from_("files")
        try:
            while items := bucket.list(folder_name, {"limit": 100}):
                paths = [f"{folder_name}/{item['name']}" for item in items]
                if not bucket.remove(paths):
                    raise DeleteFileException(
                        f"Could not delete files of chat {folder_name}"
                    )
        except StorageApiError as error:
            raise DeleteFileException(
                f"Could not delete files of chat {folder_name}"
            ) from error
