from pydantic import BaseModel, Field, FieldEmailStr


class Authenticate(BaseModel):
    email: FieldEmailStr
    password: str = Field(min_length=6)
