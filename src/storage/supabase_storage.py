from pathlib import Path
from uuid import UUID

from fastapi import HTTPException
from storage3.exceptions import StorageApiError
from supabase import Client


def get_folder(content_type: str) -> str:
    if content_type == "application/pdf":
        return "pdf"
    category = content_type.split("/")[0]  # "image/png" -> "image"
    if category in ("image", "audio", "video", "pdf"):
        return category
    raise HTTPException(status_code=415, detail="Unsupported file type")


# TODO: Create custom exceptions for bucket errors.


class SupabaseStorage:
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
            self.client.storage.from_("files").upload(  # TODO: Change to files
                path=path,
                file=file_bytes,
                file_options={"content-type": mime_type},
            )
        except StorageApiError as error:
            raise HTTPException(
                status_code=502, detail="Could not upload file"
            ) from error
        return path

    def get_file(self, path: str) -> bytes:
        try:
            return self.client.storage.from_("files").download(path)
        except StorageApiError as error:
            raise HTTPException(status_code=404, detail="File not found") from error

    def delete(self, path: str) -> str:
        try:
            removed = self.client.storage.from_("files").remove(
                [path]
            )  # TODO: Change to files
        except StorageApiError as error:
            raise HTTPException(
                status_code=502, detail="Could not delete file"
            ) from error

        if not removed:  # nothing matched the path
            raise HTTPException(status_code=404, detail="File not found")
        return path

    def delete_chat_files(self, folder_name: str) -> None:
        """Deletes every file stored under the chat_id folder. folder name: str(chat_id)"""
        bucket = self.client.storage.from_("files")  # TODO: Change to files

        while items := bucket.list(folder_name, {"limit": 100}):
            paths = [f"{folder_name}/{item['name']}" for item in items]
            if not bucket.remove(paths):
                raise RuntimeError(f"Could not delete files of chat {folder_name}")
