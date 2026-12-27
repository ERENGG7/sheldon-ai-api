from pydantic import BaseModel, EmailStr, Field


class Authenticate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6)
