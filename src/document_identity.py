
import hashlib
from pathlib import Path


def generate_document_id(path: str) -> str:
    """Generate a deterministic ID from a document path."""

    resolved_path = str(
        Path(path).expanduser().resolve()
    )

    return hashlib.sha256(
        resolved_path.encode("utf-8")
    ).hexdigest()


def calculate_content_hash(path: str) -> str:
    """Calculate the SHA-256 hash of a file's content."""

    hasher = hashlib.sha256()

    with open(path, "rb") as file:
        while block := file.read(65536):
            hasher.update(block)

    return hasher.hexdigest()
