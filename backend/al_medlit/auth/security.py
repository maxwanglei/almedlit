from datetime import UTC, datetime, timedelta

import jwt
from passlib.context import CryptContext
from passlib.exc import PasswordSizeError, UnknownHashError

from al_medlit.core.config import settings
from al_medlit.core.exceptions import ValidationError

_pwd_context = CryptContext(schemes=["bcrypt", "pbkdf2_sha256"], deprecated="auto")
MAX_BCRYPT_PASSWORD_BYTES = 72


def _validate_password_for_hashing(password: str) -> None:
    if not isinstance(password, str):
        raise ValidationError("Password must be a string")
    if "\x00" in password:
        raise ValidationError("Password must not contain NUL bytes")
    try:
        encoded = password.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValidationError("Password must be valid UTF-8") from exc
    if len(encoded) > MAX_BCRYPT_PASSWORD_BYTES:
        raise ValidationError(
            f"Password must be at most {MAX_BCRYPT_PASSWORD_BYTES} UTF-8 bytes"
        )


def _is_verifiable_password_pair(password: str, password_hash: str) -> bool:
    if (
        not isinstance(password, str)
        or not isinstance(password_hash, str)
        or not password_hash
        or "\x00" in password
        or "\x00" in password_hash
    ):
        return False
    try:
        password.encode("utf-8")
        password_hash.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def hash_password(password: str) -> str:
    _validate_password_for_hashing(password)
    return _pwd_context.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    if not _is_verifiable_password_pair(password, password_hash):
        return False
    try:
        return _pwd_context.verify(password, password_hash)
    except (PasswordSizeError, UnknownHashError, ValueError, TypeError):
        return False


def verify_password_and_update(password: str, password_hash: str) -> tuple[bool, str | None]:
    if not _is_verifiable_password_pair(password, password_hash):
        return False, None
    try:
        return _pwd_context.verify_and_update(password, password_hash)
    except (PasswordSizeError, UnknownHashError, ValueError, TypeError):
        return False, None


def create_access_token(
    subject: int | str,
    expires_minutes: int | None = None,
    *,
    session_version: int = 0,
) -> str:
    minutes = expires_minutes if expires_minutes is not None else settings.jwt_expire_minutes
    expire = datetime.now(UTC) + timedelta(minutes=minutes)
    payload = {"sub": str(subject), "exp": expire, "sv": session_version}
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token_claims(token: str) -> dict:
    """Decode validated claims, preserving legacy tokens without ``sv``."""

    payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    if "sub" not in payload:
        raise jwt.MissingRequiredClaimError("sub")
    return payload


def decode_access_token(token: str) -> str:
    """Return the token subject, or raise jwt.PyJWTError on any failure."""

    payload = decode_access_token_claims(token)
    return str(payload["sub"])


def verify_access_token(token: str) -> str:
    """Backward-compatible alias for older internal call sites."""

    return decode_access_token(token)
