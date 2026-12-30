class UnsupportedFileException(Exception):
    """Raised when the given file type is not supported"""


class DeleteFileException(Exception):
    """Raised when the delete operation of given file in supabase bucket fails"""


class FileNotFoundException(Exception):
    """Raised when the searched file doesn't exist in supabase bucket"""


class StorageException(Exception):
    """Raied then the supabase bucket returns errr such as file upload fail"""
