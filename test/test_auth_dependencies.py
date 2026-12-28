from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from supabase_auth.errors import AuthApiError, AuthError

from src.dependencies.dependencies import get_access_token, get_current_user


def test_returns_user_for_valid_token():
    client = MagicMock()

    user = get_current_user("good-token", client)

    assert user == client.auth.get_user.return_value.user
    client.auth.get_user.assert_called_once_with("good-token")


@pytest.mark.parametrize(
    "message, detail",
    [("token is expired", "Token expired"), ("bad signature", "Invalid token")],
)
def test_auth_error_returns_401(message, detail):
    client = MagicMock()
    client.auth.get_user.side_effect = AuthError(message, None)

    with pytest.raises(HTTPException) as error:
        get_current_user("bad-token", client)

    assert error.value.status_code == 401
    assert error.value.detail == detail


def test_missing_user_returns_401():
    client = MagicMock()
    client.auth.get_user.return_value = None

    with pytest.raises(HTTPException) as error:
        get_current_user("token", client)

    assert error.value.status_code == 401