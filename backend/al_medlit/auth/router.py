from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from al_medlit.administration.events import record_admin_event
from al_medlit.administration.policy import get_effective_policy
from al_medlit.auth import service
from al_medlit.auth.cookies import (
    CSRF_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    clear_session_cookies,
    set_session_cookies,
    validate_cookie_csrf,
)
from al_medlit.auth.dependencies import get_current_user
from al_medlit.auth.models import User
from al_medlit.auth.schemas import (
    AuthPolicyResponse,
    LoginRequest,
    MeResponse,
    RegistrationRequest,
    SessionResponse,
)
from al_medlit.core.database import get_db
from al_medlit.core.exceptions import ConflictError, ForbiddenError, UnauthorizedError
from al_medlit.workspace import service as workspace_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/policy", response_model=AuthPolicyResponse)
def auth_policy(db: Session = Depends(get_db)):
    return AuthPolicyResponse(
        allow_self_registration=get_effective_policy(db).allow_self_registration,
    )


@router.post("/register", response_model=SessionResponse)
def register(
    payload: RegistrationRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    if not get_effective_policy(db).allow_self_registration:
        raise ForbiddenError("Self-registration is disabled on this deployment")
    try:
        user = service.register_user(db, payload)
        if payload.workspace_kind == "team":
            workspace = workspace_service.create_team_workspace(
                db,
                user,
                payload.workspace_name or "",
            )
        else:
            workspace = workspace_service.create_personal_workspace(db, user)
        record_admin_event(
            db,
            event_type="account.self_registered",
            actor_user_id=user.id,
            target_user_id=user.id,
            workspace_id=workspace.id,
            details={
                "username": user.username[:120],
                "workspace_kind": payload.workspace_kind,
            },
        )
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "Registration conflicted with an existing account or workspace"
        ) from exc
    except Exception:
        # User + initial workspace are one registration unit. This explicit
        # rollback is important for public web deployments and for SQLite local
        # mode, where request-session close should not be the atomicity boundary.
        db.rollback()
        raise
    db.refresh(user)
    set_session_cookies(
        response,
        user_id=user.id,
        session_version=user.session_version,
    )
    return SessionResponse()


@router.post("/login", response_model=SessionResponse)
def login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    user = service.authenticate_login(db, payload.username, payload.password)
    db.commit()
    set_session_cookies(
        response,
        user_id=user.id,
        session_version=user.session_version,
    )
    return SessionResponse()


@router.post("/logout", response_model=SessionResponse)
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    clear_session_cookies(response)
    authorization = request.headers.get("authorization")
    # A bearer token takes precedence over the cookie, and another site cannot
    # attach one, so the cookie CSRF check does not apply to it.
    bearer = (authorization or "").lower().startswith("bearer ")
    if not bearer and request.cookies.get(SESSION_COOKIE_NAME):
        if not request.cookies.get(CSRF_COOKIE_NAME):
            # The browser dropped the readable half of the pair. Script cannot
            # delete the HttpOnly half, so an error here would leave the user
            # signed in for good. Forget the cookie, but do not revoke other
            # sessions on an unverified request.
            return SessionResponse(authenticated=False)
        validate_cookie_csrf(request)
    try:
        user = get_current_user(request=request, authorization=authorization, db=db)
    except UnauthorizedError:
        user = None
    if user is not None:
        user = (
            db.query(User)
            .filter(User.id == user.id)
            .populate_existing()
            .with_for_update()
            .one()
        )
        user.session_version += 1
        db.commit()
    return SessionResponse(authenticated=False)


@router.get("/me", response_model=MeResponse)
def me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return workspace_service.me_response(db, current_user)
