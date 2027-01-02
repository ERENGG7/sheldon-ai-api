import logging

from fastapi import HTTPException
from supabase import Client
from supabase_auth.errors import AuthApiError, AuthError

from src.models.authenticate import Authenticate
from src.models.refresh_token import RefreshToken
from src.models.tokens import Tokens

logger = logging.getLogger(__name__)


class SupabaseAuth:
    def __init__(self, client: Client):
        self.client = client

    def login(self, authenticate: Authenticate) -> Tokens:
        try:
            response = self.client.auth.sign_in_with_password(
                {
                    "email": authenticate.email,
                    "password": authenticate.password,
                    "options": {"captcha_token": authenticate.captcha_token},
                }
            )
        except AuthApiError as error:
            logger.error("Auth: %s", error)
            if error.code == "captcha_failed":
                raise HTTPException(
                    status_code=400, detail="CAPTCHA failed, please try again"
                ) from error
            raise HTTPException(status_code=401, detail="Login failed") from error

        session = response.session
        if session is None:
            logger.error("Missing session")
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
                    "options": {
                        "email_redirect_to": "https://sheldonai.netlify.app/",
                        "captcha_token": authenticate.captcha_token,
                    },
                }
            )
            if response.user and not response.user.identities:
                logger.error("User with email %s already exists", authenticate.email)
                raise HTTPException(status_code=409, detail="Email already registered")
        except AuthError as error:
            if error.code == "captcha_failed":
                raise HTTPException(
                    status_code=400, detail="CAPTCHA failed, please try again"
                ) from error
            raise HTTPException(
                status_code=400, detail="Registration failed"
            ) from error

        return {"message": "Check your email to confirm your account"}

    def sign_out(self, access_token: str) -> dict[str, str]:
        try:
            self.client.auth.admin.sign_out(access_token, "local")
        except AuthError as error:
            logger.error("Sign out failed : %s", error)
            raise HTTPException(status_code=400, detail="Sign out failed") from error

        logger.info("")
        return {"message": "Signed out successfully"}

    def refresh_tokens(self, refresh_token: RefreshToken) -> Tokens:
        try:
            response = self.client.auth.refresh_session(refresh_token.refresh_token)
        except AuthError as error:
            logger.error("The current session'srefresh token is invalid: %s", error)
            raise HTTPException(
                status_code=401, detail="Please log in again"
            ) from error

        if not response.session:
            logger.error("The Auth didn't return new session")
            raise HTTPException(status_code=401, detail="Please log in again")

        logger.info("Jwt tokens were refreshed successfully")
        return Tokens(
            access_token=response.session.access_token,
            refresh_token=response.session.refresh_token,
        )
