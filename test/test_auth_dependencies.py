from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from supabase_auth.errors import AuthApiError

from src.dependencies.dependencies import get_access_token, verify_access_token


def test_get_access_token_returns_token():
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="abc123")

    assert get_access_token(creds) == "abc123"


def test_valid_token_passes():
    client = MagicMock()
    client.auth.get_user.return_value = MagicMock(user=MagicMock())

    assert verify_access_token("good-token", client) is None
    client.auth.get_user.assert_called_once_with("good-token")


@pytest.mark.parametrize(
    ("message", "detail"),
    [
        ("invalid JWT: token is expired", "Token expired"),
        ("invalid JWT: signature is invalid", "Invalid token"),
    ],
)
def test_auth_error_returns_401(message, detail):
    client = MagicMock()
    client.auth.get_user.side_effect = AuthApiError(message, 403, "bad_jwt")

    with pytest.raises(HTTPException) as exc:
        verify_access_token("bad-token", client)

    assert exc.value.status_code == 401
    assert exc.value.detail == detail
    assert exc.value.headers == {"WWW-Authenticate": "Bearer"}


@pytest.mark.parametrize("response", [None, MagicMock(user=None)])
def test_no_user_returns_401(response):
    client = MagicMock()
    client.auth.get_user.return_value = response

    with pytest.raises(HTTPException) as exc:
        verify_access_token("token", client)

    assert exc.value.status_code == 401
    assert exc.value.detail == "Invalid token"
