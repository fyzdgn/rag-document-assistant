
from sentence_transformers import CrossEncoder


class Reranker:
    """Rerank retrieved chunks using a cross-encoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    ):
        self.model = CrossEncoder(
            model_name,
            device="cpu"
        )

    def rerank(
        self,
        question: str,
        results: list[dict],
        top_k: int = 2
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not results:
            return []

        pairs = [
            (question, result["text"])
            for result in results
        ]

        scores = self.model.predict(pairs)

        reranked_results = []

        for result, score in zip(results, scores):
            reranked_results.append({
                **result,
                "rerank_score": float(score)
            })

        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked_results[:top_k]
