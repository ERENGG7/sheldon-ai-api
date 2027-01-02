from pydantic import BaseModel, ConfigDict, EmailStr, Field

PASSWORD_REGEX = r"(?=.*[A-Z])(?=.*[a-z])(?=.*[0-9])(?=.*[^A-Za-z0-9 ]).{8,72}"


class Authenticate(BaseModel):
    model_config = ConfigDict(regex_engine="python-re")
    email: EmailStr
    password: str = Field(
        min_length=8,
        max_length=40,
        pattern=PASSWORD_REGEX,
    )
    captcha_token: str
