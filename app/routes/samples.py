"""Upload, and delete handwriting style samples."""

import uuid

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import get_settings
from app.db import get_db
from app.models import StyleSample, User
from app.preprocess import preprocess_style_image

router = APIRouter()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post("/samples")
async def upload_sample(
    request: Request,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    raw = await file.read()
    if not raw:
        return RedirectResponse("/?error=empty_upload", status_code=303)
    if len(raw) > MAX_UPLOAD_BYTES:
        return RedirectResponse("/?error=upload_too_large", status_code=303)

    try:
        processed = preprocess_style_image(raw)
    except ValueError:
        return RedirectResponse("/?error=bad_image", status_code=303)

    rel_dir = f"{user.id}/samples"
    out_dir = settings.upload_path / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex}.png"
    processed.save(out_dir / stored_name)

    sample = StyleSample(
        user_id=user.id,
        filename=f"{rel_dir}/{stored_name}",
        original_name=(file.filename or "sample")[:255],
    )
    db.add(sample)
    db.commit()
    return RedirectResponse("/", status_code=303)


@router.post("/samples/{sample_id}/delete")
def delete_sample(
    sample_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    sample = db.get(StyleSample, sample_id)
    if sample is not None and sample.user_id == user.id:
        file_path = settings.upload_path / sample.filename
        file_path.unlink(missing_ok=True)
        db.delete(sample)
        db.commit()
    return RedirectResponse("/", status_code=303)
