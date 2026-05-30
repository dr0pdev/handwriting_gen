"""Authentication helpers: password hashing and the current-user dependency."""

import bcrypt
from fastapi import Depends, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import User

SESSION_USER_KEY = "user_id"

# bcrypt operates on at most 72 bytes; longer passwords are truncated.
_BCRYPT_MAX_BYTES = 72


class AuthRedirect(Exception):
    """Raised by get_current_user when no authenticated user is present."""

    def __init__(self, location: str = "/login"):
        self.location = location


def hash_password(password: str) -> str:
    pw = password.encode("utf-8")[:_BCRYPT_MAX_BYTES]
    return bcrypt.hashpw(pw, bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    pw = password.encode("utf-8")[:_BCRYPT_MAX_BYTES]
    try:
        return bcrypt.checkpw(pw, password_hash.encode("utf-8"))
    except ValueError:
        return False


def login_user(request: Request, user: User) -> None:
    request.session[SESSION_USER_KEY] = user.id


def logout_user(request: Request) -> None:
    request.session.pop(SESSION_USER_KEY, None)


def get_current_user(
    request: Request, db: Session = Depends(get_db)
) -> User:
    """Return the logged-in user, or raise AuthRedirect (handled app-wide)."""
    user_id = request.session.get(SESSION_USER_KEY)
    if user_id is None:
        raise AuthRedirect()
    user = db.get(User, user_id)
    if user is None:
        request.session.pop(SESSION_USER_KEY, None)
        raise AuthRedirect()
    return user


def optional_user(
    request: Request, db: Session = Depends(get_db)
) -> User | None:
    """Like get_current_user but returns None instead of redirecting."""
    user_id = request.session.get(SESSION_USER_KEY)
    if user_id is None:
        return None
    return db.get(User, user_id)


def redirect_to_login() -> RedirectResponse:
    return RedirectResponse("/login", status_code=303)
