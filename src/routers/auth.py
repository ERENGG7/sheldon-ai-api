from typing import Annotated

from fastapi import APIRouter, Depends
from supabase_auth.types import User

from src.auth.supabase import SupabaseAuth
from src.dependencies.dependencies import get_access_token, get_auth, get_current_user
from src.models.authenticate import Authenticate
from src.models.refresh_token import RefreshToken
from src.models.tokens import Tokens

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.get("/me")
def me(user: Annotated[User, Depends(get_current_user)]):
    return {"email": user.email}


@router.post("/refresh")
def refresh(
    refresh_token: RefreshToken, auth: Annotated[SupabaseAuth, Depends(get_auth)]
) -> Tokens:
    return auth.refresh_tokens(refresh_token=refresh_token)


@router.post("/signup")
def sign_up(
    authenticate: Authenticate, auth: Annotated[SupabaseAuth, Depends(get_auth)]
) -> dict[str, str]:
    return auth.sign_up(authenticate=authenticate)


@router.post("/login")
def login(
    authenticate: Authenticate, auth: Annotated[SupabaseAuth, Depends(get_auth)]
) -> Tokens:
    return auth.login(authenticate=authenticate)


@router.post("/signout")
def sign_out(
    user: Annotated[User, Depends(get_current_user)],
    token: Annotated[str, Depends(get_access_token)],
    auth: Annotated[SupabaseAuth, Depends(get_auth)],
) -> dict[str, str]:
    return auth.sign_out(token)
