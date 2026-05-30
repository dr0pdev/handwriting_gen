"""FastAPI application entry point: middleware, routes, and the dashboard."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware

from app.auth import AuthRedirect, get_current_user
from app.config import get_settings
from app.db import get_db, init_db
from app.inference import get_engine
from app.models import Generation, StyleSample, User
from app.routes import auth as auth_routes
from app.routes import generate as generate_routes
from app.routes import samples as samples_routes
from app.templating import TEMPLATE_DIR, templates

logging.basicConfig(level=logging.INFO)

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="Handwriting Studio", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=settings.SECRET_KEY)

# Static assets (CSS/JS).
app.mount(
    "/static",
    StaticFiles(directory=str(TEMPLATE_DIR.parent / "static")),
    name="static",
)

app.include_router(auth_routes.router)
app.include_router(samples_routes.router)
app.include_router(generate_routes.router)


@app.exception_handler(AuthRedirect)
def _auth_redirect_handler(request: Request, exc: AuthRedirect):
    return RedirectResponse(exc.location, status_code=303)


@app.get("/")
def dashboard(
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    samples = list(
        db.scalars(
            select(StyleSample)
            .where(StyleSample.user_id == user.id)
            .order_by(StyleSample.created_at.desc())
        )
    )
    history = list(
        db.scalars(
            select(Generation)
            .where(Generation.user_id == user.id)
            .order_by(Generation.created_at.desc())
        )
    )[:10]
    engine = get_engine(settings)
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "user": user,
            "samples": samples,
            "history": history,
            "error": request.query_params.get("error"),
            "engine_ready": engine.available,
            "missing_assets": engine.missing_assets(),
        },
    )


@app.get("/files/{path:path}")
def serve_file(
    path: str,
    user: User = Depends(get_current_user),
):
    """Serve an uploaded sample or generated page, scoped to the owner."""
    # Ownership check: every stored path is rooted at "{user_id}/...".
    if not path.startswith(f"{user.id}/"):
        return Response(status_code=403)
    full = (settings.upload_path / path).resolve()
    # Prevent path traversal outside the user's directory.
    user_root = (settings.upload_path / str(user.id)).resolve()
    if not str(full).startswith(str(user_root)) or not full.is_file():
        return Response(status_code=404)
    return FileResponse(full)
