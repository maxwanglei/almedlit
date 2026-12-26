from datetime import datetime
from typing import Self

from pydantic import BaseModel, Field, model_validator

from al_medlit.auth.schemas import ActionTokenRequest, SessionResponse, validate_public_password
from al_medlit.core import capabilities as cap


class InviteAcceptanceResponse(SessionResponse):
    workspace_id: int


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class WorkspaceRead(BaseModel):
    id: int
    name: str
    kind: str
    join_code: str | None = None
    created_by: int | None = None
    capability_preset: str
    capability_overrides: list[str]

    model_config = {"from_attributes": True}


class WorkspaceMemberRead(BaseModel):
    id: int
    workspace_id: int
    user_id: int
    username: str
    display_name: str
    email: str | None
    is_active: bool
    role: str

    model_config = {"from_attributes": True}


class WorkspaceMemberUpdate(BaseModel):
    role: str


class MemberRead(BaseModel):
    user_id: int
    role: str

    model_config = {"from_attributes": True}


class RoleUpdate(BaseModel):
    role: str


class InviteCreate(BaseModel):
    role: str = "annotator"
    expires_minutes: int | None = Field(default=None, ge=60, le=43_200)


class InviteRead(BaseModel):
    id: int
    token: str
    role: str
    workspace_id: int
    expires_at: datetime | None

    model_config = {"from_attributes": True}


class InviteSummaryRead(BaseModel):
    id: int
    workspace_id: int
    role: str
    created_by: int
    created_by_username: str
    expires_at: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}


class InvitePreview(BaseModel):
    """Unauthenticated view of an open invite, for the acceptance page.

    Deliberately narrow: a token holder learns which workspace they were
    invited to and at what role, and nothing else. No workspace id, member
    list, or join code.
    """

    workspace_name: str
    workspace_kind: str
    role: str
    expires_at: datetime | None = None


class InviteAccept(BaseModel):
    username: str | None = Field(default=None, min_length=1, max_length=120)
    password: str | None = Field(default=None, min_length=1, max_length=256)
    display_name: str = Field(default="", max_length=120)
    create_account: bool = True

    @model_validator(mode="after")
    def validate_new_account_password(self) -> Self:
        if self.create_account and self.password is not None:
            validate_public_password(self.password)
        return self


class JoinRequestCreate(BaseModel):
    message: str | None = Field(default=None, max_length=2_000)


class InviteTokenAccept(InviteAccept, ActionTokenRequest):
    pass


class JoinRequestRead(BaseModel):
    id: int
    workspace_id: int
    user_id: int
    username: str
    display_name: str
    email: str | None
    status: str
    message: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class WorkspaceGovernanceRead(BaseModel):
    workspace_id: int
    workspace_kind: str
    join_code: str | None
    default_invite_expiry_minutes: int


class CapabilitiesRead(BaseModel):
    preset: str
    overrides: list[str]
    effective: list[str]
    blocked: dict[str, str]


class CapabilityUpdate(BaseModel):
    preset: str
    overrides: list[str] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def validate_preset_and_overrides(self) -> Self:
        self.overrides = cap.validate_capability_selection(self.preset, self.overrides)
        return self
