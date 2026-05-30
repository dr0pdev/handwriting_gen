"""Signup, login, and logout routes."""

from email_validator import EmailNotValidError, validate_email
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import (
    hash_password,
    login_user,
    logout_user,
    verify_password,
)
from app.db import get_db
from app.models import User
from app.templating import templates

router = APIRouter()

MIN_PASSWORD_LEN = 8


@router.get("/login")
def login_form(request: Request):
    return templates.TemplateResponse(request, "login.html", {})


@router.post("/login")
def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    email = email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(password, user.password_hash):
        return templates.TemplateResponse(
            request, "login.html",
            {"error": "Invalid email or password.", "email": email},
            status_code=401,
        )
    login_user(request, user)
    return RedirectResponse("/", status_code=303)


@router.get("/signup")
def signup_form(request: Request):
    return templates.TemplateResponse(request, "signup.html", {})


@router.post("/signup")
def signup_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    email = email.strip().lower()

    def _error(msg: str):
        return templates.TemplateResponse(
            request, "signup.html", {"error": msg, "email": email}, status_code=400
        )

    try:
        email = validate_email(email, check_deliverability=False).normalized.lower()
    except EmailNotValidError:
        return _error("Please enter a valid email address.")
    if len(password) < MIN_PASSWORD_LEN:
        return _error(f"Password must be at least {MIN_PASSWORD_LEN} characters.")
    if db.scalar(select(User).where(User.email == email)) is not None:
        return _error("An account with that email already exists.")

    user = User(email=email, password_hash=hash_password(password))
    db.add(user)
    db.commit()
    login_user(request, user)
    return RedirectResponse("/", status_code=303)


@router.post("/logout")
def logout(request: Request):
    logout_user(request)
    return RedirectResponse("/login", status_code=303)
