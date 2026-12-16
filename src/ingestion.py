
from pathlib import Path


def load_document(path: str) -> str:
    """Load a UTF-8 text document."""

    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    return file_path.read_text(encoding="utf-8")
