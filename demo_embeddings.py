
from src.embeddings import EmbeddingModel

model = EmbeddingModel()

texts = [
    "Amazon EC2 provides virtual servers.",
    "AWS offers virtual machines.",
    "I love chocolate cake."
]

embeddings = model.encode(texts)

print("Embedding shape:", embeddings.shape)

for text, vector in zip(texts, embeddings):
    print("\nText:", text)
    print("First 10 values:", vector[:10])
