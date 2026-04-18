from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db
from app.schemas.discovery import DiscoveryRequest, DiscoveryResponse
from app.services.discovery_service import DiscoveryService
from app.services.face_engine import FaceEngine

router = APIRouter(prefix="/discovery", tags=["discovery"])


@router.post("/crawl", response_model=DiscoveryResponse)
def crawl_storage(
    payload: DiscoveryRequest,
    db: Annotated[Session, Depends(get_db)],
) -> DiscoveryResponse:
    settings = get_settings()
    storage_path = payload.storage_path or settings.storage_root
    service = DiscoveryService(
        db=db,
        face_engine=FaceEngine(detection_model=settings.face_detection_model),
        match_threshold=settings.face_match_threshold,
    )
    stats = service.crawl_storage(storage_path=storage_path, recursive=payload.recursive)
    return DiscoveryResponse(
        processed_images=stats.processed_images,
        skipped_images=stats.skipped_images,
        discovered_faces=stats.discovered_faces,
        new_identities=stats.new_identities,
        mappings_created=stats.mappings_created,
    )
