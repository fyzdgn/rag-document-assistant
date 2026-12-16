
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingModel:
    """Generate vector embeddings for text."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        """Convert texts into normalized embeddings."""

        return self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
