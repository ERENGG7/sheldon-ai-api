class UnsupportedFileException(Exception):
    """Raised when the given file type is not supported"""


class DeleteFileException(Exception):
    """Raised when the delete operation of given file in supabase bucket fails or the bucket doesn't have folder with the given name"""


class FileNotFoundException(Exception):
    """Raised when the searched file doesn't exist in supabase bucket"""


class StorageException(Exception):
    """Raied then the supabase bucket returns errr such as file upload fail"""


class MissingMimeType(Exception):
    """Raised when the file's mime type is missing"""


class InvalidUrlException(Exception):
    """Raised when storage function for signed url returns invalid url type None"""


class FileSizeLimitException(Exception):
    """Raised when the given file's size exceeds the limit"""
