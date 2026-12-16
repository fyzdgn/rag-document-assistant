
from src.embeddings import EmbeddingModel
from src.similarity import cosine_similarity

model = EmbeddingModel()

texts = [
    "Amazon EC2 provides virtual servers.",
    "AWS offers virtual machines.",
    "I love chocolate cake."
]

embeddings = model.encode(texts)

for i in range(len(texts)):
    for j in range(i + 1, len(texts)):
        score = cosine_similarity(
            embeddings[i],
            embeddings[j]
        )

        print(f"\nText A: {texts[i]}")
        print(f"Text B: {texts[j]}")
        print(f"Similarity: {score:.4f}")
