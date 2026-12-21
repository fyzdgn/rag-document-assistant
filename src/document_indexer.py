
from pathlib import Path

from src.document_identity import (
    generate_document_id,
    calculate_content_hash
)
from src.document_loader import load_file
from src.document_chunking import chunk_documents
from src.embeddings import EmbeddingModel
from src.multi_document_store import MultiDocumentStore


class DocumentIndexer:
    """Index only new or modified documents."""

    def __init__(self, store: MultiDocumentStore):

        self.store = store
        self.embedding_model = None

        self.model_name = (
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.chunk_size = 100
        self.overlap = 20

        self.index_signature = (
            f"{self.model_name}"
            f"|size={self.chunk_size}"
            f"|overlap={self.overlap}"
            "|pipeline=v1"
        )

    def index_file(self, path: str) -> dict:

        path = str(Path(path).expanduser().resolve())

        document_id = generate_document_id(path)
        content_hash = calculate_content_hash(path)

        if self.store.is_unchanged(
            document_id,
            content_hash,
            self.index_signature
        ):
            return {
                "source": Path(path).name,
                "status": "skipped",
                "embedded_chunks": 0
            }

        documents = load_file(path)

        
        chunks = chunk_documents(
            documents,
            chunk_size=self.chunk_size,
            overlap=self.overlap
        )

        if not chunks:
            raise ValueError(
                "No extractable text found. "
                "Existing indexed content has been preserved."
            )

        for chunk in chunks:
            chunk["document_id"] = document_id
            chunk["content_hash"] = content_hash
            chunk["index_signature"] = self.index_signature

        if self.embedding_model is None:
            self.embedding_model = EmbeddingModel(
                self.model_name
            )

        embeddings = self.embedding_model.encode([
            chunk["text"]
            for chunk in chunks
        ])


        if calculate_content_hash(path) != content_hash:
            raise RuntimeError(
                "Document changed during indexing."
            )

        removed = self.store.replace_document(
            document_id,
            chunks,
            embeddings
        )

        return {
            "source": Path(path).name,
            "status": "indexed",
            "embedded_chunks": len(chunks),
            "stale_chunks_removed": removed
        }
