import os
import numpy as np
import faiss

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# ---------------------------------
# 1. Load Groq API Key
# ---------------------------------

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# ---------------------------------
# 2. Define Section Headings
# ---------------------------------

section_headings = [
    "PROFESSIONAL SUMMARY",
    "TECHNICAL SKILLS",
    "PROFESSIONAL EXPERIENCE",
    "KEY PROJECTS",
    "ACHIEVEMENTS & CERTIFICATIONS",
    "EDUCATION"
]


# ---------------------------------
# 3. Load PDF
# ---------------------------------

pdf_path = "sample.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:

    extracted_text = page.extract_text() or ""

    text += extracted_text + "\n"

print("PDF loaded successfully!")


# ---------------------------------
# 4. Detect PDF Sections
# ---------------------------------

sections = {}

current_section = "OTHER"

sections[current_section] = []

for line in text.splitlines():

    cleaned_line = line.strip()

    if cleaned_line.upper() in section_headings:

        current_section = cleaned_line.upper()

        sections[current_section] = []

    else:

        sections[current_section].append(line)


print("\nDetected Sections:")

for section, content in sections.items():

    print(section, ":", len(content), "lines")


# ---------------------------------
# 5. Create Documents with Metadata
# ---------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

documents = []

for section, content in sections.items():

    section_text = "\n".join(content).strip()

    if not section_text:
        continue

    chunks = text_splitter.split_text(section_text)

    for chunk in chunks:

        doc = Document(
            page_content=chunk,
            metadata={
                "source": pdf_path,
                "section": section
            }
        )

        documents.append(doc)


print("\nTotal documents:", len(documents))


# ---------------------------------
# 6. Display Document Metadata
# ---------------------------------

print("\nDocument Metadata:")

for i, doc in enumerate(documents):

    print(f"Document {i + 1}: {doc.metadata}")


# ---------------------------------
# 7. Load Embedding Model
# ---------------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ---------------------------------
# 8. Generate Embeddings
# ---------------------------------

chunks = [
    doc.page_content for doc in documents
]

embeddings = embedding_model.encode(chunks)

embeddings = np.array(
    embeddings
).astype("float32")

print("\nEmbeddings generated successfully!")

print("Embedding shape:", embeddings.shape)


# ---------------------------------
# 9. Create Global FAISS Database
# ---------------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print("\nFAISS database created successfully!")

print("Total vectors stored:", index.ntotal)


# ---------------------------------
# 10. Create Section-Specific FAISS Indexes
# ---------------------------------

section_indexes = {}

for section in sections.keys():

    section_docs = [
        doc for doc in documents
        if doc.metadata["section"] == section
    ]

    if not section_docs:
        continue

    section_chunks = [
        doc.page_content for doc in section_docs
    ]

    section_embeddings = embedding_model.encode(
        section_chunks
    )

    section_embeddings = np.array(
        section_embeddings
    ).astype("float32")

    section_index = faiss.IndexFlatL2(
        section_embeddings.shape[1]
    )

    section_index.add(section_embeddings)

    section_indexes[section] = {
        "index": section_index,
        "documents": section_docs
    }

    print(
        f"{section} FAISS Index Created:",
        section_index.ntotal,
        "vectors"
    )


# ---------------------------------
# 11. Dynamic Section Detection
# ---------------------------------

def detect_section(query):

    query = query.lower()

    if any(word in query for word in [
        "cgpa", "education", "college", "degree",
        "school", "percentage"
    ]):

        return "EDUCATION"

    elif any(word in query for word in [
        "skills", "python", "sql", "programming",
        "technical", "tools"
    ]):

        return "TECHNICAL SKILLS"

    elif any(word in query for word in [
        "project", "chatbot", "crop"
    ]):

        return "KEY PROJECTS"

    elif any(word in query for word in [
        "internship", "experience", "company",
        "work"
    ]):

        return "PROFESSIONAL EXPERIENCE"

    elif any(word in query for word in [
        "achievement", "achievements", "achivements",
        "certification", "certifications",
        "certificate", "certificates", "award"
    ]):

        return "ACHIEVEMENTS & CERTIFICATIONS"

    elif any(word in query for word in [
        "summary", "about me", "profile"
    ]):

        return "PROFESSIONAL SUMMARY"

    else:

        return None


# ---------------------------------
# 12. Test Dynamic Section Detection
# ---------------------------------

test_questions = [
    "What is my CGPA?",
    "What are my technical skills?",
    "Explain my projects.",
    "Where did I do my internship?",
    "What are my achievements?"
]

print("\nDynamic Section Detection Test:")

for question in test_questions:

    section = detect_section(question)

    print("Question:", question)

    print("Detected Section:", section)

    print("-------------------------")


# ---------------------------------
# 13. Interactive RAG Chatbot
# ---------------------------------

while True:

    query = input(
        "\nAsk something about your resume (type 'exit' to stop): "
    )

    if query.lower().strip() == "exit":

        print("Chatbot stopped. Goodbye!")

        break

    if not query.strip():

        print("Please enter a question.")

        continue


    # ---------------------------------
    # 14. Detect Relevant Section
    # ---------------------------------

    selected_section = detect_section(query)

    print("\nSelected Section:", selected_section)


    # ---------------------------------
    # 15. Generate Query Embedding
    # ---------------------------------

    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(
        query_embedding
    ).astype("float32")


    # ---------------------------------
    # 16. Dynamic FAISS Retrieval
    # ---------------------------------

    if selected_section in section_indexes:

        selected_data = section_indexes[selected_section]

        search_index = selected_data["index"]

        search_documents = selected_data["documents"]

        print("Searching inside:", selected_section)

    else:

        search_index = index

        search_documents = documents

        print("Searching inside: Entire Resume")


    k = min(2, search_index.ntotal)

    distances, indices = search_index.search(
        query_embedding,
        k=k
    )


    # ---------------------------------
    # 17. Retrieve Relevant Chunks
    # ---------------------------------

    retrieved_chunks = []

    print("\nRetrieved Documents:")

    for distance, idx in zip(
        distances[0],
        indices[0]
    ):

        if idx == -1:
            continue

        doc = search_documents[idx]

        print("\nSection:", doc.metadata["section"])

        print("Distance:", round(float(distance), 4))

        print("Content:", doc.page_content[:150])

        print("--------------------")

        retrieved_chunks.append(doc.page_content)


    # ---------------------------------
    # 18. Combine Retrieved Context
    # ---------------------------------

    context = "\n\n".join(retrieved_chunks)


    # ---------------------------------
    # 19. Create Prompt
    # ---------------------------------

    prompt = f"""
    You are a helpful AI assistant.

    Answer the question using only the context provided below.

    If the answer is unavailable, say:
    "I couldn't find that information in your resume."

    Context:
    {context}

    Question:
    {query}

    Answer:
    """


    # ---------------------------------
    # 20. Generate Response Using Groq
    # ---------------------------------

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )


    print("\nFinal RAG Answer:")

    print(response.choices[0].message.content)