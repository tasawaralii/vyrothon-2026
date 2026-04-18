from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import GrabpicError
from app.core.security import create_access_token
from app.models.entities import Identity
from app.services.face_engine import DetectedFace, FaceEngine


class AuthService:
    def __init__(self, db: Session, face_engine: FaceEngine, match_threshold: float) -> None:
        self.db = db
        self.face_engine = face_engine
        self.match_threshold = match_threshold

    def authenticate(self, selfie_bytes: bytes) -> tuple[str, str, float]:
        try:
            faces = self.face_engine.detect_and_encode_bytes(selfie_bytes)
        except RuntimeError as exc:
            raise GrabpicError(
                message=str(exc),
                status_code=500,
                code="face_engine_unavailable",
            ) from exc

        if not faces:
            raise GrabpicError(
                message="No face found in selfie",
                status_code=401,
                code="face_not_found",
            )

        identities = list(self.db.scalars(select(Identity).order_by(Identity.id.asc())).all())
        if not identities:
            raise GrabpicError(
                message="No identities indexed yet. Run discovery first",
                status_code=404,
                code="identities_empty",
            )

        primary_face = self._pick_primary_face(faces)
        best_identity: Identity | None = None
        best_distance = float("inf")

        for identity in identities:
            current_distance = self.face_engine.distance(primary_face.embedding, identity.embedding)
            if current_distance < best_distance:
                best_distance = current_distance
                best_identity = identity

        if best_identity is None or best_distance > self.match_threshold:
            raise GrabpicError(
                message="Selfie authentication failed",
                status_code=401,
                code="selfie_auth_failed",
            )

        token = create_access_token(best_identity.grab_id)
        return best_identity.grab_id, token, best_distance

    @staticmethod
    def _pick_primary_face(faces: list[DetectedFace]) -> DetectedFace:
        def area(face: DetectedFace) -> int:
            top, right, bottom, left = face.box
            return max(bottom - top, 1) * max(right - left, 1)

        return max(faces, key=area)
