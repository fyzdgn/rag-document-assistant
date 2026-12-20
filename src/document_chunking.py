
from src.chunking import chunk_text


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 100,
    overlap: int = 20
) -> list[dict]:
    """Split documents into chunks while preserving metadata."""

    all_chunks = []
    source_counters = {}

    for document in documents:

        text_chunks = chunk_text(
            document["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        source = document["source"]

        if source not in source_counters:
            source_counters[source] = 0

        for text in text_chunks:

            all_chunks.append({
                "text": text,
                "source": source,
                "page": document["page"],
                "chunk_id": source_counters[source]
            })

            source_counters[source] += 1

    return all_chunks
