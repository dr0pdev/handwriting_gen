"""Generate pages of handwriting from a prompt + a selected style sample."""

import logging

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import get_settings
from app.db import get_db
from app.inference import EngineUnavailable, get_engine
from app.models import Generation, StyleSample, User
from app.templating import templates

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/generate")
def generate(
    request: Request,
    prompt: str = Form(...),
    sample_ids: list[int] = Form(default=[]),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    prompt = prompt.strip()

    # Resolve every selected sample; all must exist and belong to this user.
    samples = [db.get(StyleSample, sid) for sid in sample_ids]
    if not samples or any(s is None or s.user_id != user.id for s in samples):
        return RedirectResponse("/?error=invalid_sample", status_code=303)
    if not prompt:
        return RedirectResponse("/?error=empty_prompt", status_code=303)

    # Create the record first so we have an id for the output directory.
    # (sample_id keeps the first selection for history/back-compat.)
    gen = Generation(
        user_id=user.id, sample_id=samples[0].id, prompt=prompt, status="running"
    )
    db.add(gen)
    db.commit()

    style_paths = [settings.upload_path / s.filename for s in samples]
    out_rel = f"{user.id}/generations/{gen.id}"
    out_dir = settings.upload_path / out_rel

    engine = get_engine(settings)
    try:
        page_paths = engine.generate_page(prompt, style_paths, out_dir)
    except EngineUnavailable as exc:
        gen.status = "unavailable"
        db.commit()
        return templates.TemplateResponse(
            request, "error.html",
            {"user": user, "message": str(exc)},
            status_code=503,
        )
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        logger.exception("Generation failed")
        gen.status = "error"
        db.commit()
        return templates.TemplateResponse(
            request, "error.html",
            {"user": user, "message": f"Generation failed: {exc}"},
            status_code=500,
        )

    gen.page_paths = "\n".join(f"{out_rel}/{p.name}" for p in page_paths)
    gen.status = "done"
    db.commit()
    return RedirectResponse(f"/generations/{gen.id}", status_code=303)


@router.get("/generations/{gen_id}")
def view_generation(
    gen_id: int,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    gen = db.get(Generation, gen_id)
    if gen is None or gen.user_id != user.id:
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse(
        request, "result.html", {"user": user, "generation": gen}
    )
