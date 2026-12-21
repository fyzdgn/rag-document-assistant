
import chromadb
import numpy as np


class MultiDocumentStore:
    """Persistent vector storage with document lifecycle management."""

    def __init__(
        self,
        db_path: str = "data/processed/chroma_multi_v2"
    ):
        self.client = chromadb.PersistentClient(path=db_path)

        self.collection = self.client.get_or_create_collection(
            name="multi_documents",
            embedding_function=None,
            configuration={
                "hnsw": {"space": "cosine"}
            }
        )

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: np.ndarray
    ) -> None:

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings must match."
            )

        if not chunks:
            return

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            ids.append(
                f"{chunk['document_id']}_{chunk['chunk_id']}"
            )

            documents.append(chunk["text"])

            metadatas.append({
                "document_id": chunk["document_id"],
                "content_hash": chunk["content_hash"],
                "index_signature": chunk["index_signature"],
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "page": (
                    chunk["page"]
                    if chunk["page"] is not None
                    else -1
                )
            })

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

    def count(self) -> int:
        return self.collection.count()

    def get_document_ids(
        self,
        document_id: str
    ) -> list[str]:

        results = self.collection.get(
            where={"document_id": document_id},
            include=[]
        )

        return results["ids"]

    def is_unchanged(
        self,
        document_id: str,
        content_hash: str,
        index_signature: str
    ) -> bool:

        results = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"]
        )

        metadata = results["metadatas"]

        return bool(metadata) and all(
            item["content_hash"] == content_hash
            and item["index_signature"] == index_signature
            for item in metadata
        )

    def delete_document(
        self,
        document_id: str
    ) -> int:

        ids = self.get_document_ids(document_id)

        if ids:
            self.collection.delete(ids=ids)

        return len(ids)

    def replace_document(
        self,
        document_id: str,
        chunks: list[dict],
        embeddings: np.ndarray
    ) -> int:

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings must match."
            )

        if any(
            chunk["document_id"] != document_id
            for chunk in chunks
        ):
            raise ValueError("Document ID mismatch.")

        old_ids = set(
            self.get_document_ids(document_id)
        )

        new_ids = {
            f"{document_id}_{chunk['chunk_id']}"
            for chunk in chunks
        }

        self.add_chunks(chunks, embeddings)

        stale_ids = old_ids - new_ids

        if stale_ids:
            self.collection.delete(ids=list(stale_ids))

        return len(stale_ids)

    def list_documents(self) -> list[dict]:

        results = self.collection.get(
            include=["metadatas"]
        )

        documents = {}

        for metadata in results["metadatas"]:

            document_id = metadata["document_id"]

            documents[document_id] = {
                "document_id": document_id,
                "source": metadata["source"],
                "content_hash": metadata["content_hash"]
            }

        return list(documents.values())


    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        min_score: float = 0.2,
        document_id: str | None = None
    ) -> list[dict]:
        """Retrieve relevant chunks with document metadata."""

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.count() == 0:
            return []

        query_args = {
            "query_embeddings": [
                query_embedding.tolist()
            ],
            "n_results": min(top_k, self.count()),
            "include": [
                "documents",
                "distances",
                "metadatas"
            ]
        }

        if document_id is not None:

            document_count = len(
                self.get_document_ids(document_id)
            )

            if document_count == 0:
                return []

            query_args["where"] = {
                "document_id": document_id
            }

            query_args["n_results"] = min(
                top_k,
                document_count
            )

        results = self.collection.query(**query_args)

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
                    "document_id": metadata["document_id"],
                    "chunk_id": metadata["chunk_id"],
                    "page": (
                        None
                        if metadata["page"] == -1
                        else metadata["page"]
                    )
                })

        return matches
