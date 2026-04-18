import io
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

try:
    from insightface.app import FaceAnalysis
except ImportError:  # pragma: no cover
    FaceAnalysis = None


@dataclass(slots=True)
class DetectedFace:
    box: tuple[int, int, int, int]
    embedding: list[float]


class FaceEngine:
    def __init__(self, detection_model: str = "buffalo_l") -> None:
        self.detection_model = detection_model
        self._analyzer = None

    def _require_library(self) -> None:
        if FaceAnalysis is None:
            raise RuntimeError(
                "insightface is not installed. Install dependencies from requirements.txt."
            )

    def _get_analyzer(self) -> FaceAnalysis:
        self._require_library()
        if self._analyzer is None:
            self._analyzer = FaceAnalysis(
                name=self.detection_model,
                providers=["CPUExecutionProvider"],
            )
            # ctx_id=-1 ensures CPU mode regardless of local GPU setup.
            self._analyzer.prepare(ctx_id=-1, det_size=(640, 640))
        return self._analyzer

    def detect_and_encode_path(self, image_path: str) -> list[DetectedFace]:
        rgb_image = np.array(Image.open(image_path).convert("RGB"))
        return self._extract_faces(rgb_image)

    def detect_and_encode_bytes(self, image_bytes: bytes) -> list[DetectedFace]:
        image = np.array(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        return self._extract_faces(image)

    def _extract_faces(self, image: np.ndarray) -> list[DetectedFace]:
        analyzer = self._get_analyzer()
        bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        faces = analyzer.get(bgr_image)

        detected_faces: list[DetectedFace] = []
        for face in faces:
            bbox = face.bbox.astype(int).tolist()
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

            embedding = getattr(face, "normed_embedding", None)
            if embedding is None:
                embedding = getattr(face, "embedding", None)
            if embedding is None:
                continue

            normalized_embedding = self.normalize_embedding(embedding)

            detected_faces.append(
                DetectedFace(
                    box=(y1, x2, y2, x1),
                    embedding=normalized_embedding,
                )
            )
        return detected_faces

    @staticmethod
    def normalize_embedding(vector: Sequence[float]) -> list[float]:
        vec = np.asarray(vector, dtype=float)
        if vec.size == 0:
            return []

        magnitude = float(np.linalg.norm(vec))
        if magnitude == 0.0:
            return [float(v) for v in vec.tolist()]

        return [float(v) for v in (vec / magnitude).tolist()]

    @staticmethod
    def distance(left: Sequence[float], right: Sequence[float]) -> float:
        left_vec = np.asarray(left, dtype=float)
        right_vec = np.asarray(right, dtype=float)
        if left_vec.size == 0 or right_vec.size == 0 or left_vec.shape != right_vec.shape:
            return float("inf")

        left_norm = float(np.linalg.norm(left_vec))
        right_norm = float(np.linalg.norm(right_vec))
        if left_norm == 0.0 or right_norm == 0.0:
            return float("inf")

        cosine_similarity = float(np.dot(left_vec, right_vec) / (left_norm * right_norm))
        cosine_similarity = float(np.clip(cosine_similarity, -1.0, 1.0))
        return 1.0 - cosine_similarity
