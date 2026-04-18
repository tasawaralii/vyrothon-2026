from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db
from app.schemas.auth import SelfieAuthResponse
from app.services.auth_service import AuthService
from app.services.face_engine import FaceEngine

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/selfie", response_model=SelfieAuthResponse)
async def authenticate_with_selfie(
    file: Annotated[UploadFile, File(...)],
    db: Annotated[Session, Depends(get_db)],
) -> SelfieAuthResponse:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only image files are supported",
        )

    selfie_bytes = await file.read()
    if not selfie_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    settings = get_settings()
    service = AuthService(
        db=db,
        face_engine=FaceEngine(detection_model=settings.face_detection_model),
        match_threshold=settings.face_match_threshold,
    )
    grab_id, token, distance = service.authenticate(selfie_bytes)
    return SelfieAuthResponse(
        grab_id=grab_id,
        access_token=token,
        token_type="bearer",
        distance=distance,
    )
