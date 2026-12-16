
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.reranking import Reranker


model = EmbeddingModel()
store = VectorStore()
reranker = Reranker()

while True:
    question = input("\nAsk a question (or 'exit'): ")

    if question.lower().strip() == "exit":
        break

    if not question.strip():
        continue

    query_embedding = model.encode([question])[0]

    results = store.search(
        query_embedding,
        top_k=5,
        min_score=0.2
    )

    if not results:
        print("No relevant information found.")
        continue

    print("\n--- BEFORE RERANKING ---")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Text: {result['text']}")

    reranked = reranker.rerank(
        question,
        results,
        top_k=2
    )

    print("\n--- AFTER RERANKING ---")

    for rank, result in enumerate(reranked, start=1):
        print(f"\nRank {rank}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Rerank score: {result['rerank_score']:.4f}")
        print(f"Text: {result['text']}")
        print(f"Source: {result['source']}")
