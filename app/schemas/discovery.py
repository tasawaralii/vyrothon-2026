from pydantic import BaseModel, Field


class DiscoveryRequest(BaseModel):
    storage_path: str | None = Field(
        default=None,
        description="Directory path to crawl. Falls back to STORAGE_ROOT when omitted.",
    )
    recursive: bool = True


class DiscoveryResponse(BaseModel):
    processed_images: int
    skipped_images: int
    discovered_faces: int
    new_identities: int
    mappings_created: int
