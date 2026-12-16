
from src.ingestion import load_document
from src.chunking import chunk_text
from src.embeddings import EmbeddingModel
from src.retrieval import retrieve


document = load_document("data/raw/aws_intro.txt")

chunks = chunk_text(
    document,
    chunk_size=10,
    overlap=2
)

model = EmbeddingModel()
chunk_embeddings = model.encode(chunks)

while True:
    question = input("\nAsk a question (or 'exit'): ")

    if question.lower().strip() == "exit":
        break

    if not question.strip():
        continue

    query_embedding = model.encode([question])[0]

    results = retrieve(
        query_embedding,
        chunk_embeddings,
        chunks,
        top_k=3
    )
    if not results:
        print("No relevant information found.")
        continue

    for rank, result in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Text: {result['text']}")
