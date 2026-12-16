
import json
from statistics import mean

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.reranking import Reranker
from src.evaluation import (
    precision_at_k,
    recall_at_k,
    hit_at_k,
    reciprocal_rank
)


with open(
    "data/evaluation/questions.json",
    encoding="utf-8"
) as file:
    dataset = json.load(file)


model = EmbeddingModel()
store = VectorStore()
reranker = Reranker()

before_metrics = []
after_metrics = []
negative_results = []

K = 2


def calculate_metrics(retrieved, relevant):
    return {
        "precision": precision_at_k(
            retrieved, relevant, K
        ),
        "recall": recall_at_k(
            retrieved, relevant, K
        ),
        "hit": hit_at_k(
            retrieved, relevant, K
        ),
        "rr": reciprocal_rank(
            retrieved[:K], relevant
        )
    }


for item in dataset:

    question = item["question"]
    relevant = item["relevant_chunk_ids"]

    query_embedding = model.encode(
        [question]
    )[0]

    results = store.search(
        query_embedding,
        top_k=5,
        min_score=0.2
    )

    reranked = reranker.rerank(
        question,
        results,
        top_k=K
    )

    before_ids = [
        result["chunk_id"]
        for result in results[:K]
    ]

    after_ids = [
        result["chunk_id"]
        for result in reranked
    ]

    print(f"\nQuestion: {question}")
    print(f"Expected: {relevant}")
    print(f"Before:   {before_ids}")
    print(f"After:    {after_ids}")

    if not relevant:
        negative_results.append(
            not bool(results)
        )
        continue

    before_metrics.append(
        calculate_metrics(before_ids, relevant)
    )

    after_metrics.append(
        calculate_metrics(after_ids, relevant)
    )


print("\n--- EVALUATION SUMMARY ---")

for metric in ["precision", "recall", "hit", "rr"]:

    before = mean(
        item[metric] for item in before_metrics
    )

    after = mean(
        item[metric] for item in after_metrics
    )

    print(
        f"{metric.upper()}: "
        f"{before:.4f} -> {after:.4f}"
    )

print(
    f"\nNo-answer retrieval rejection rate: "
    f"{mean(negative_results):.2%}"
)
