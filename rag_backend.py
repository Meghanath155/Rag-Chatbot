import os
import numpy as np
import faiss

from io import BytesIO
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Load API key
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# Resume section headings
SECTION_HEADINGS = [
    "PROFESSIONAL SUMMARY",
    "TECHNICAL SKILLS",
    "PROFESSIONAL EXPERIENCE",
    "KEY PROJECTS",
    "ACHIEVEMENTS & CERTIFICATIONS",
    "EDUCATION"
]


def process_pdf(pdf_file):

    # Extract PDF text
    pdf = PdfReader(BytesIO(pdf_file))
    text = ""

    for page in pdf.pages:
        text += page.extract_text() or ""

    if not text.strip():
        raise ValueError("No readable text found in the PDF.")

    # Detect sections
    sections = {"OTHER": []}
    current_section = "OTHER"

    for line in text.splitlines():

        cleaned_line = line.strip().upper()

        if cleaned_line in SECTION_HEADINGS:
            current_section = cleaned_line
            sections[current_section] = []

        else:
            sections[current_section].append(line)

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = []
    metadata = []

    for section, lines in sections.items():

        section_text = "\n".join(lines)

        if not section_text.strip():
            continue

        section_chunks = splitter.split_text(section_text)

        for chunk in section_chunks:
            chunks.append(chunk)
            metadata.append(section)

    if not chunks:
        raise ValueError("No text chunks could be created.")

    # Generate embeddings
    embeddings = embedding_model.encode(chunks)
    embeddings = np.array(embeddings, dtype="float32")

    # Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, chunks, metadata


def detect_section(query):

    query = query.lower()

    section_keywords = {
        "EDUCATION": [
            "cgpa", "education", "college", "degree",
            "school", "percentage"
        ],

        "TECHNICAL SKILLS": [
            "skills", "python", "sql", "programming",
            "technical", "tools", "machine learning"
        ],

        "KEY PROJECTS": [
            "project", "chatbot", "crop"
        ],

        "PROFESSIONAL EXPERIENCE": [
            "internship", "experience", "company", "work"
        ],

        "ACHIEVEMENTS & CERTIFICATIONS": [
            "achievement", "certification",
            "certificate", "award"
        ],

        "PROFESSIONAL SUMMARY": [
            "summary", "about me", "profile"
        ]
    }

    for section, keywords in section_keywords.items():

        if any(keyword in query for keyword in keywords):
            return section

    return None


def answer_question(query, index, chunks, metadata):

    # Generate query embedding
    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(
        query_embedding,
        dtype="float32"
    )

    # Retrieve relevant chunks
    distances, indices = index.search(
        query_embedding,
        k=min(2, index.ntotal)
    )

    retrieved_chunks = []

    detected_section = detect_section(query)

    for idx in indices[0]:

        if idx == -1:
            continue

        # Apply section preference
        if detected_section and metadata[idx] != detected_section:
            continue

        retrieved_chunks.append({
            "content": chunks[idx],
            "section": metadata[idx]
        })

    # Fallback to global retrieval if section filtering returns nothing
    if not retrieved_chunks:

        for idx in indices[0]:

            if idx != -1:
                retrieved_chunks.append({
                    "content": chunks[idx],
                    "section": metadata[idx]
                })

    context = "\n\n".join(
        item["content"] for item in retrieved_chunks
    )

    prompt = f"""
    Answer the question using only the context below.

    If the answer is not available, say:
    I couldn't find that information in your Document.

    Context:
    {context}

    Question:
    {query}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    answer = response.choices[0].message.content

    return answer, retrieved_chunks