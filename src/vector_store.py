
import chromadb
import numpy as np


class VectorStore:
    """Persistent vector storage using ChromaDB."""

    def __init__(
        self,
        db_path: str = "data/processed/chroma"
    ):
        self.client = chromadb.PersistentClient(
            path=db_path
        )

        self.collection = self.client.get_or_create_collection(
            name="documents",
            embedding_function=None,
            configuration={
                "hnsw": {"space": "cosine"}
            }
        )

    def add_chunks(
        self,
        chunks: list[str],
        embeddings: np.ndarray,
        source: str
    ):
        """Store document chunks and their embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must match.")

        if not chunks:
            return

        self.collection.upsert(
            ids=[
                f"{source}_{i}"
                for i in range(len(chunks))
            ],
            documents=chunks,
            embeddings=embeddings.tolist(),
            metadatas=[
                {"source": source, "chunk_id": i}
                for i in range(len(chunks))
            ]
        )

    def count(self) -> int:
        """Return the number of stored chunks."""

        return self.collection.count()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
        min_score: float = 0.2
    ) -> list[dict]:
        """Search for semantically similar chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.count()),
            include=["documents", "distances", "metadatas"]
        )

        matches = []

        for text, distance, metadata in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0]
        ):
            score = 1 - distance

            if score >= min_score:
                matches.append({
                    "text": text,
                    "score": score,
                    "source": metadata["source"],
                    "chunk_id": metadata["chunk_id"]
                })

        return matches
