from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# 1. Read PDF
reader = PdfReader("sample.pdf")

text = ""

for page in reader.pages:
    text += page.extract_text() or ""

print("PDF loaded successfully!")

# 2. Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(text)

print("Total chunks:", len(chunks))

# 3. Generate embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)

embeddings = np.array(embeddings).astype("float32")

print("Embeddings generated!")

# 4. Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print("FAISS database created!")
print("Total vectors:", index.ntotal)

# 5. Ask a question
query = "What are my technical skills?"

# Convert question into embedding
query_embedding = model.encode([query])

query_embedding = np.array(query_embedding).astype("float32")

# Search FAISS
distances, indices = index.search(query_embedding, k=3)

print("\nQuestion:", query)
print("\nRelevant information from resume:")

for i in indices[0]:
    print("\n", chunks[i])