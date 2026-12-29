from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample text
sentences = [
    "I know Python programming",
    "I have experience in Machine Learning",
    "I enjoy playing cricket"
]

# Generate embeddings
embeddings = model.encode(sentences)

print("Embeddings generated successfully!")

print("\nEmbedding shape:", embeddings.shape)

print("\nFirst sentence embedding:")
print(embeddings[0])