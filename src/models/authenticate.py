from pydantic import BaseModel, ConfigDict, EmailStr, Field


class Authenticate(BaseModel):
    model_config = ConfigDict(regex_engine="python-re")
    email: EmailStr
    password: str = Field(
        min_length=8,
        max_length=40,
        pattern=r"(?=.*[A-Z])(?=.*[a-z])(?=.*[0-9])(?=.*[^A-Za-z0-9 ]).{8,72}",
    )
