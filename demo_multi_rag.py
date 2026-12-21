
from src.embeddings import EmbeddingModel
from src.multi_document_store import MultiDocumentStore
from src.reranking import Reranker
from src.llm import LocalLLM


store = MultiDocumentStore()

print("Multi-Document RAG Assistant")
print("Indexed chunks:", store.count())

if store.count() == 0:
    print("Please index documents first.")
    raise SystemExit(0)

embedding_model = EmbeddingModel()
reranker = Reranker()
llm = LocalLLM()


while True:

    question = input(
        "\nAsk a question (or 'exit'): "
    ).strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    # Step 1: Query embedding
    query_embedding = embedding_model.encode(
        [question]
    )[0]

    # Step 2: Semantic retrieval
    results = store.search(
        query_embedding,
        top_k=5,
        min_score=0.2
    )

    if not results:
        print("No relevant information found.")
        continue

    # Step 3: Cross-encoder reranking
    reranked = reranker.rerank(
        question,
        results,
        top_k=2
    )

    # Step 4: Grounded answer generation
    answer = llm.generate(
        question,
        reranked
    )

    print("\n--- ANSWER ---")
    print(answer)

    # Step 5: Source attribution
    print("\n--- RETRIEVED SOURCES ---")

    for i, result in enumerate(reranked, start=1):

        print(f"\n[Source {i}]")
        print(f"Document: {result['source']}")

        if result["page"] is not None:
            print(f"Page: {result['page']}")
        else:
            print("Page: N/A (TXT document)")

        print(
            f"Document ID: "
            f"{result['document_id'][:12]}"
        )

        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Rerank score: {result['rerank_score']:.4f}")
        print(f"Text: {result['text']}")
