from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

WorkspaceKind = Literal["individual", "team"]
WorkspaceRole = Literal["annotator", "trainer", "manager", "admin"]
PUBLIC_PASSWORD_MIN_BYTES = 12
PUBLIC_PASSWORD_MAX_BYTES = 72


def validate_password_encoding(password: str) -> str:
    if "\x00" in password:
        raise ValueError("Password must not contain NUL bytes")
    try:
        byte_length = len(password.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ValueError("Password must be valid UTF-8") from exc
    if byte_length > PUBLIC_PASSWORD_MAX_BYTES:
        raise ValueError(f"Password must be at most {PUBLIC_PASSWORD_MAX_BYTES} UTF-8 bytes")
    return password


def validate_public_password(password: str) -> str:
    validate_password_encoding(password)
    byte_length = len(password.encode("utf-8"))
    if byte_length < PUBLIC_PASSWORD_MIN_BYTES:
        raise ValueError(f"Password must be at least {PUBLIC_PASSWORD_MIN_BYTES} UTF-8 bytes")
    return password


PublicPassword = Annotated[str, AfterValidator(validate_public_password)]
EncodedPassword = Annotated[str, Field(min_length=1), AfterValidator(validate_password_encoding)]


class UserCreate(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: EncodedPassword
    display_name: str = Field(default="", max_length=120)
    email: str | None = Field(default=None, max_length=255)


class RegistrationRequest(UserCreate):
    password: PublicPassword
    workspace_kind: WorkspaceKind = "individual"
    workspace_name: str | None = Field(default=None, max_length=255)


class LoginRequest(BaseModel):
    username: str = Field(max_length=255)
    password: str = Field(max_length=256)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    display_name: str
    email: str | None
    is_active: bool
    is_superuser: bool


class SessionResponse(BaseModel):
    authenticated: bool = True


class AuthPolicyResponse(BaseModel):
    allow_self_registration: bool


class ActionTokenRequest(BaseModel):
    token: str = Field(min_length=1, max_length=512)


class WorkspaceMembershipRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    workspace_id: int
    role: str


class MembershipRead(WorkspaceMembershipRead):
    workspace_name: str
    workspace_kind: str


class MeResponse(BaseModel):
    user: UserRead
    memberships: list[MembershipRead]


# Backward-compatible names used by the existing router/frontend code.
UserLogin = LoginRequest
TokenResponse = SessionResponse
TokenRead = SessionResponse
