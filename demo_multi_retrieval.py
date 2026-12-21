
from src.embeddings import EmbeddingModel
from src.multi_document_store import MultiDocumentStore


store = MultiDocumentStore()
embedding_model = EmbeddingModel()

print("Multi-Document Retrieval")
print("Indexed chunks:", store.count())

while True:

    question = input(
        "\nAsk a question (or 'exit'): "
    ).strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    query_embedding = embedding_model.encode(
        [question]
    )[0]

    results = store.search(
        query_embedding,
        top_k=5,
        min_score=0.2
    )

    if not results:
        print("No relevant information found.")
        continue

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Text: {result['text']}")
