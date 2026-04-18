from datetime import datetime

from pydantic import BaseModel


class ImageOut(BaseModel):
    image_id: str
    file_name: str
    storage_path: str
    discovered_at: datetime


class GrabImagesResponse(BaseModel):
    grab_id: str
    total: int
    images: list[ImageOut]
