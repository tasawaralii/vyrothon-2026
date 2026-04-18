from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.database import get_db
from app.main import create_app
from app.models import entities  # noqa: F401
from app.models.base import Base
from app.services.face_engine import DetectedFace, FaceEngine


@pytest.fixture
def sample_image_dir(tmp_path: Path) -> Path:
    image_dir = tmp_path / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    (image_dir / "img1.jpg").write_bytes(b"img-1")
    (image_dir / "img2.jpg").write_bytes(b"img-2")
    (image_dir / "img3.jpg").write_bytes(b"img-3")

    return image_dir


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    database_file = tmp_path / "test.db"
    engine = create_engine(
        f"sqlite:///{database_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    testing_session_factory = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        future=True,
    )
    Base.metadata.create_all(bind=engine)

    app = create_app()

    def override_get_db():
        db = testing_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    embeddings = {
        "runner_a": [0.1, 0.1, 0.1],
        "runner_b": [0.9, 0.9, 0.9],
        "unknown": [9.0, 9.0, 9.0],
    }

    def fake_detect_and_encode_path(self: FaceEngine, image_path: str):
        image_name = Path(image_path).name.lower()
        if image_name == "img1.jpg":
            return [
                DetectedFace(box=(0, 10, 10, 0), embedding=embeddings["runner_a"]),
                DetectedFace(box=(5, 25, 25, 5), embedding=embeddings["runner_b"]),
            ]
        if image_name == "img2.jpg":
            return [DetectedFace(box=(0, 10, 10, 0), embedding=embeddings["runner_a"])]
        return []

    def fake_detect_and_encode_bytes(self: FaceEngine, image_bytes: bytes):
        payload = image_bytes.decode("utf-8")
        if payload == "runner_a":
            return [DetectedFace(box=(0, 10, 10, 0), embedding=embeddings["runner_a"])]
        if payload == "runner_b":
            return [DetectedFace(box=(0, 10, 10, 0), embedding=embeddings["runner_b"])]
        if payload == "no_face":
            return []
        return [DetectedFace(box=(0, 10, 10, 0), embedding=embeddings["unknown"])]

    monkeypatch.setattr(FaceEngine, "detect_and_encode_path", fake_detect_and_encode_path)
    monkeypatch.setattr(FaceEngine, "detect_and_encode_bytes", fake_detect_and_encode_bytes)

    with TestClient(app) as test_client:
        yield test_client
