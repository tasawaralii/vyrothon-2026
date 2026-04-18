import hashlib
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def list_image_files(storage_path: str, recursive: bool = True) -> list[Path]:
    root = Path(storage_path)
    if not root.exists() or not root.is_dir():
        return []

    candidates = root.rglob("*") if recursive else root.glob("*")
    images = [path for path in candidates if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(images)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
