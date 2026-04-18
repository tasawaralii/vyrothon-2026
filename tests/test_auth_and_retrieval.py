from pathlib import Path

from fastapi.testclient import TestClient


def _run_discovery(client: TestClient, sample_image_dir: Path) -> None:
    response = client.post(
        "/api/v1/discovery/crawl",
        json={"storage_path": str(sample_image_dir), "recursive": True},
    )
    assert response.status_code == 200


def test_selfie_auth_and_fetch_my_images(client: TestClient, sample_image_dir: Path) -> None:
    _run_discovery(client, sample_image_dir)

    auth_response = client.post(
        "/api/v1/auth/selfie",
        files={"file": ("selfie.jpg", b"runner_a", "image/jpeg")},
    )
    assert auth_response.status_code == 200

    body = auth_response.json()
    assert body["grab_id"] == "GRAB-000001"
    assert body["token_type"] == "bearer"

    access_token = body["access_token"]
    retrieval_response = client.get(
        "/api/v1/me/images",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert retrieval_response.status_code == 200

    retrieval_body = retrieval_response.json()
    assert retrieval_body["grab_id"] == "GRAB-000001"
    assert retrieval_body["total"] == 2


def test_selfie_auth_rejects_unknown_face(client: TestClient, sample_image_dir: Path) -> None:
    _run_discovery(client, sample_image_dir)

    auth_response = client.post(
        "/api/v1/auth/selfie",
        files={"file": ("selfie.jpg", b"unknown", "image/jpeg")},
    )
    assert auth_response.status_code == 401
    assert auth_response.json()["error"]["code"] == "selfie_auth_failed"
