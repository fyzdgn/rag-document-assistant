
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.reranking import Reranker
from src.llm import LocalLLM


embedding_model = EmbeddingModel()
store = VectorStore()
reranker = Reranker()
llm = LocalLLM()

print("RAG Document Assistant")
print(f"Indexed chunks: {store.count()}")

while True:

    question = input("\nAsk a question (or 'exit'): ")

    if question.lower().strip() == "exit":
        break

    if not question.strip():
        continue

    # Step 1: Embed the question
    query_embedding = embedding_model.encode(
        [question]
    )[0]

    # Step 2: Retrieve relevant chunks
    results = store.search(
        query_embedding,
        top_k=5,
        min_score=0.2
    )

    if not results:
        print("No relevant information found.")
        continue

    # Step 3: Rerank the retrieved chunks
    reranked = reranker.rerank(
        question,
        results,
        top_k=2
    )

    # Step 4: Generate the answer
    answer = llm.generate(
        question,
        reranked
    )

    print("\n--- ANSWER ---")
    print(answer)

    print("\n--- RETRIEVED SOURCES ---")

    for i, result in enumerate(reranked, start=1):
        print(f"\nSource {i}")
        print(f"File: {result['source']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Text: {result['text']}")
