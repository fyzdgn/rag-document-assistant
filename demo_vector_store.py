
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


model = EmbeddingModel()
store = VectorStore()

print(f"Stored chunks: {store.count()}")

while True:
    question = input("\nAsk a question (or 'exit'): ")

    if question.lower().strip() == "exit":
        break

    if not question.strip():
        continue

    query_embedding = model.encode([question])[0]

    results = store.search(
        query_embedding,
        top_k=3,
        min_score=0.2
    )

    if not results:
        print("No relevant information found.")
        continue

    for rank, result in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Text: {result['text']}")
        print(f"Source: {result['source']}")
        print(f"Chunk ID: {result['chunk_id']}")
