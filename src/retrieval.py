
import numpy as np

from src.similarity import cosine_similarity


def retrieve(
    query_embedding: np.ndarray,
    chunk_embeddings: np.ndarray,
    chunks: list[str],
    top_k: int = 3,
    min_score: float = 0.2
) -> list[dict]:
    """Retrieve the most relevant document chunks."""

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if len(chunks) != len(chunk_embeddings):
        raise ValueError("Chunks and embeddings must match.")

    results = []

    for chunk, embedding in zip(chunks, chunk_embeddings):
        score = cosine_similarity(
            query_embedding,
            embedding
        )

    if score >= min_score:
        results.append({
            "text": chunk,
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]
