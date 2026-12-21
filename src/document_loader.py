
from pathlib import Path

from src.ingestion import load_document
from src.pdf_loader import load_pdf


def load_file(path: str) -> list[dict]:
    """Load supported document formats into a unified structure."""

    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(path)

    elif extension == ".txt":
        text = load_document(path)

        if not text.strip():
            return []

        return [
            {
                "text": text,
                "source": file_path.name,
                "page": None,
            }
        ]

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )
