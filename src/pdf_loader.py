
from pathlib import Path

import pymupdf


def load_pdf(path: str) -> list[dict]:
    """Extract text and metadata from each PDF page."""

    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    pages = []

    with pymupdf.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()

            if not text:
                continue

            pages.append({
                "text": text,
                "source": file_path.name,
                "page": page_number,
            })

    return pages
