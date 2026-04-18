from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import GrabpicError
from app.models.entities import Identity, Image, ImageIdentity
from app.services.face_engine import DetectedFace, FaceEngine
from app.utils.files import list_image_files, sha256_file


@dataclass(slots=True)
class DiscoveryStats:
    processed_images: int = 0
    skipped_images: int = 0
    discovered_faces: int = 0
    new_identities: int = 0
    mappings_created: int = 0


class DiscoveryService:
    def __init__(self, db: Session, face_engine: FaceEngine, match_threshold: float) -> None:
        self.db = db
        self.face_engine = face_engine
        self.match_threshold = match_threshold

    def crawl_storage(self, storage_path: str, recursive: bool = True) -> DiscoveryStats:
        image_paths = list_image_files(storage_path, recursive=recursive)
        if not image_paths:
            raise GrabpicError(
                message=f"No images found in '{storage_path}'",
                status_code=404,
                code="images_not_found",
            )

        stats = DiscoveryStats()
        identities_cache = self._load_identity_cache()
        next_grab_counter = self._next_grab_counter()

        for image_path in image_paths:
            checksum = sha256_file(image_path)
            existing = self.db.scalar(select(Image).where(Image.checksum == checksum))
            if existing is not None:
                stats.skipped_images += 1
                continue

            try:
                detected_faces = self.face_engine.detect_and_encode_path(str(image_path))
            except RuntimeError as exc:
                raise GrabpicError(
                    message=str(exc),
                    status_code=500,
                    code="face_engine_unavailable",
                ) from exc

            image = Image(
                file_name=image_path.name,
                storage_path=str(image_path.resolve()),
                checksum=checksum,
            )
            self.db.add(image)
            self.db.flush()
            stats.processed_images += 1

            for detected_face in detected_faces:
                identity, match_distance, is_new, next_grab_counter = self._resolve_identity(
                    detected_face=detected_face,
                    identities_cache=identities_cache,
                    next_grab_counter=next_grab_counter,
                )

                if is_new:
                    stats.new_identities += 1

                top, right, bottom, left = detected_face.box
                mapping = ImageIdentity(
                    image_id=image.id,
                    identity_id=identity.id,
                    box_top=top,
                    box_right=right,
                    box_bottom=bottom,
                    box_left=left,
                    match_distance=match_distance,
                )
                self.db.add(mapping)
                stats.discovered_faces += 1
                stats.mappings_created += 1

        self.db.commit()
        return stats

    def _load_identity_cache(self) -> list[tuple[Identity, list[float]]]:
        identities = list(self.db.scalars(select(Identity).order_by(Identity.id.asc())).all())
        return [(identity, list(identity.embedding)) for identity in identities]

    def _next_grab_counter(self) -> int:
        last_grab_id = self.db.scalar(select(Identity.grab_id).order_by(Identity.id.desc()).limit(1))
        if not last_grab_id:
            return 1

        try:
            current = int(str(last_grab_id).split("-")[-1])
            return current + 1
        except ValueError:
            return 1

    def _resolve_identity(
        self,
        detected_face: DetectedFace,
        identities_cache: list[tuple[Identity, list[float]]],
        next_grab_counter: int,
    ) -> tuple[Identity, float | None, bool, int]:
        best_identity: Identity | None = None
        best_index: int | None = None
        best_known_embedding: list[float] | None = None
        best_distance = float("inf")

        for index, (identity, known_embedding) in enumerate(identities_cache):
            current_distance = self.face_engine.distance(detected_face.embedding, known_embedding)
            if current_distance < best_distance:
                best_distance = current_distance
                best_identity = identity
                best_index = index
                best_known_embedding = known_embedding

        if (
            best_identity is not None
            and best_index is not None
            and best_known_embedding is not None
            and best_distance <= self.match_threshold
        ):
            # Keep an adaptive identity template to reduce duplicate IDs across varied images.
            updated_embedding = self._blend_embeddings(best_known_embedding, detected_face.embedding)
            best_identity.embedding = updated_embedding
            identities_cache[best_index] = (best_identity, updated_embedding)
            return best_identity, best_distance, False, next_grab_counter

        new_identity = Identity(
            grab_id=f"GRAB-{next_grab_counter:06d}",
            embedding=list(detected_face.embedding),
        )
        self.db.add(new_identity)
        self.db.flush()
        identities_cache.append((new_identity, list(detected_face.embedding)))
        return new_identity, None, True, next_grab_counter + 1

    @staticmethod
    def _blend_embeddings(
        existing_embedding: list[float],
        incoming_embedding: list[float],
        alpha: float = 0.2,
    ) -> list[float]:
        existing_vec = np.asarray(existing_embedding, dtype=float)
        incoming_vec = np.asarray(incoming_embedding, dtype=float)

        if existing_vec.size == 0:
            return [float(v) for v in incoming_vec.tolist()]
        if incoming_vec.size == 0 or existing_vec.shape != incoming_vec.shape:
            return [float(v) for v in existing_vec.tolist()]

        blended = ((1.0 - alpha) * existing_vec) + (alpha * incoming_vec)
        norm = float(np.linalg.norm(blended))
        if norm > 0.0:
            blended = blended / norm
        return [float(v) for v in blended.tolist()]
