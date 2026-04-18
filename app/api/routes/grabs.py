from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_grab_id
from app.core.database import get_db
from app.models.entities import Identity, Image, ImageIdentity
from app.schemas.grabs import GrabImagesResponse, ImageOut

router = APIRouter(tags=["grabs"])


def _fetch_images_for_grab_id(db: Session, grab_id: str) -> list[Image]:
    identity = db.scalar(select(Identity).where(Identity.grab_id == grab_id))
    if identity is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"grab_id '{grab_id}' does not exist",
        )

    stmt = (
        select(Image)
        .join(ImageIdentity, ImageIdentity.image_id == Image.id)
        .where(ImageIdentity.identity_id == identity.id)
        .order_by(Image.created_at.desc())
        .distinct()
    )
    return list(db.scalars(stmt).all())


def _to_response(grab_id: str, images: list[Image]) -> GrabImagesResponse:
    return GrabImagesResponse(
        grab_id=grab_id,
        total=len(images),
        images=[
            ImageOut(
                image_id=image.id,
                file_name=image.file_name,
                storage_path=image.storage_path,
                discovered_at=image.created_at,
            )
            for image in images
        ],
    )


@router.get("/grabs/{grab_id}/images", response_model=GrabImagesResponse)
def get_images_by_grab_id(
    grab_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> GrabImagesResponse:
    images = _fetch_images_for_grab_id(db, grab_id)
    return _to_response(grab_id, images)


@router.get("/me/images", response_model=GrabImagesResponse)
def get_my_images(
    current_grab_id: Annotated[str, Depends(get_current_grab_id)],
    db: Annotated[Session, Depends(get_db)],
) -> GrabImagesResponse:
    images = _fetch_images_for_grab_id(db, current_grab_id)
    return _to_response(current_grab_id, images)
