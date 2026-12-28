from fastapi import HTTPException
from supabase import Client
from supabase_auth.errors import AuthApiError, AuthError

from src.models.authenticate import Authenticate
from src.models.refresh_token import RefreshToken
from src.models.tokens import Tokens


class SupabaseAuth:
    def __init__(self, client: Client):
        self.client = client

    def login(self, authenticate: Authenticate) -> Tokens:
        try:
            response = self.client.auth.sign_in_with_password(
                {
                    "email": authenticate.email,
                    "password": authenticate.password,
                }
            )
        except AuthApiError as error:
            raise HTTPException(status_code=401, detail="Login failed") from error

        session = response.session
        if session is None:
            raise HTTPException(status_code=401, detail="Login failed")

        return Tokens(
            access_token=session.access_token,
            refresh_token=session.refresh_token,
        )

    def sign_up(self, authenticate: Authenticate) -> dict[str, str]:
        try:
            response = self.client.auth.sign_up(
                {
                    "email": authenticate.email,
                    "password": authenticate.password,
                    "options": {"email_redirect_to": "https://sheldonai.netlify.app/"},
                }
            )
            if response.user and not response.user.identities:
                raise HTTPException(status_code=409, detail="Email already registered")
        except AuthError as error:
            raise HTTPException(
                status_code=400, detail="Registration failed"
            ) from error

        return {"message": "Check your email to confirm your account"}

    def sign_out(self) -> dict[str, str]:
        try:
            self.client.auth.sign_out()
        except AuthError as error:
            raise HTTPException(status_code=400, detail="Sign out failed") from error

        return {"message": "Signed out successfully"}

    def refresh_tokens(self, refresh_token: RefreshToken) -> Tokens:
        try:
            response = self.client.auth.refresh_session(refresh_token.refresh_token)
        except AuthError as error:
            raise HTTPException(
                status_code=401, detail="Please log in again"
            ) from error

        if not response.session:
            raise HTTPException(status_code=401, detail="Please log in again")

        return Tokens(
            access_token=response.session.access_token,
            refresh_token=response.session.refresh_token,
        )
