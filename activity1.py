from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded!")
sentences = [
    "I love pizza",
    "Pizza is my favourite food",
    "Stock market is up today"
]

embeddings = model.encode(sentences)
print("Shape:", embeddings.shape)
# → (3, 384)  means 3 sentences × 384 numbers each
from sklearn.metrics.pairwise import cosine_similarity

scores = cosine_similarity(embeddings)

print("\nSimilarity Scores:")
for i in range(len(sentences)):
    for j in range(i+1, len(sentences)):
        print(f"  '{sentences[i]}'")
        print(f"  '{sentences[j]}'")
        print(f"  Score → {scores[i][j]:.2f}\n")
