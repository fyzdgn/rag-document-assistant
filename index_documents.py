
from src.ingestion import load_document
from src.chunking import chunk_text
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


document = load_document("data/raw/aws_intro.txt")

chunks = chunk_text(
    document,
    chunk_size=10,
    overlap=2
)

model = EmbeddingModel()
embeddings = model.encode(chunks)

store = VectorStore()

store.add_chunks(
    chunks,
    embeddings,
    source="aws_intro.txt"
)

print(f"Indexed chunks: {len(chunks)}")
print(f"Total stored chunks: {store.count()}")
