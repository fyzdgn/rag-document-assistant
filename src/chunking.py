
def chunk_text(
    text: str,
    chunk_size: int,
    overlap: int = 0
) -> list[str]:
    """Split text into overlapping word-based chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value.")

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        if end >= len(words):
            break

    return chunks
