from pathlib import Path

from fastapi.testclient import TestClient


def test_discovery_creates_identities_and_mappings(client: TestClient, sample_image_dir: Path) -> None:
    response = client.post(
        "/api/v1/discovery/crawl",
        json={"storage_path": str(sample_image_dir), "recursive": True},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["processed_images"] == 3
    assert payload["skipped_images"] == 0
    assert payload["discovered_faces"] == 3
    assert payload["new_identities"] == 2
    assert payload["mappings_created"] == 3


def test_discovery_skips_already_indexed_images(client: TestClient, sample_image_dir: Path) -> None:
    first = client.post(
        "/api/v1/discovery/crawl",
        json={"storage_path": str(sample_image_dir), "recursive": True},
    )
    assert first.status_code == 200

    second = client.post(
        "/api/v1/discovery/crawl",
        json={"storage_path": str(sample_image_dir), "recursive": True},
    )
    assert second.status_code == 200
    payload = second.json()
    assert payload["processed_images"] == 0
    assert payload["skipped_images"] == 3
