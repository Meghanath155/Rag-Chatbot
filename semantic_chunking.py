import numpy as np
from sentence_transformers import SentenceTransformer


# ---------------------------------
# 1. Load Embedding Model
# ---------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------
# 2. Sample Document
# ---------------------------------

sentences = [

    "I developed a Smart AI Assistant using Python.",

    "I integrated the Groq API to generate AI responses.",

    "I implemented conversation history using Streamlit.",

    "I completed my B.Tech in Artificial Intelligence and Data Science.",

    "I studied DBMS, Operating Systems and Computer Networks.",

    "I developed a Crop Recommendation System using Machine Learning.",

    "I used Random Forest to predict suitable crops."

]


# ---------------------------------
# 3. Generate Sentence Embeddings
# ---------------------------------

embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

print("Sentence embeddings generated successfully!")


# ---------------------------------
# 4. Calculate Cosine Similarity
# ---------------------------------

similarities = np.sum(
    embeddings[:-1] * embeddings[1:],
    axis=1
)

print("\nSimilarity Scores:")

for i, score in enumerate(similarities):

    print(f"\nSentence {i + 1} and Sentence {i + 2}")

    print("Similarity:", round(float(score), 4))


# ---------------------------------
# 5. Create Semantic Chunks
# ---------------------------------

threshold = 0.35

chunks = []

current_chunk = [sentences[0]]

for i, score in enumerate(similarities):

    if score >= threshold:

        current_chunk.append(sentences[i + 1])

    else:

        chunks.append(current_chunk)

        current_chunk = [sentences[i + 1]]


chunks.append(current_chunk)


# ---------------------------------
# 6. Display Semantic Chunks
# ---------------------------------

print("\n========== SEMANTIC CHUNKS ==========")

for i, chunk in enumerate(chunks):

    print(f"\nChunk {i + 1}:")

    for sentence in chunk:

        print("-", sentence)