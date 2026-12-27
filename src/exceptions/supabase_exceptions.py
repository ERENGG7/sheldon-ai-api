class MissingSupabaseKeyException(Exception):
    """Raised when the secret key SUPABASE_KEY is missing in env"""


class MissingSupabaseUrlException(Exception):
    """Raised when the project url SUPABASE_URL is missing in env"""
