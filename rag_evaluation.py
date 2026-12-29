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
# 1. Load API Key
# ---------------------------------

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# ---------------------------------
# 2. Define Test Cases
# ---------------------------------

test_cases = [
    {
        "question": "What is my CGPA?",
        "expected_keywords": ["6.66"]
    },
    {
        "question": "What is my degree?",
        "expected_keywords": ["B.Tech", "Artificial Intelligence"]
    },
    {
        "question": "What machine learning algorithms do I know?",
        "expected_keywords": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "KNN",
            "SVM"
        ]
    },
    {
        "question": "Where did I do my internship?",
        "expected_keywords": ["Datavalley"]
    },
    {
        "question": "What is my intermediate CGPA?",
        "expected_keywords": []
    }
]


# ---------------------------------
# 3. Load PDF
# ---------------------------------

reader = PdfReader("sample.pdf")

text = ""

for page in reader.pages:
    text += (page.extract_text() or "") + "\n"

print("PDF loaded successfully!")


# ---------------------------------
# 4. Detect Sections
# ---------------------------------

section_headings = [
    "PROFESSIONAL SUMMARY",
    "TECHNICAL SKILLS",
    "PROFESSIONAL EXPERIENCE",
    "KEY PROJECTS",
    "ACHIEVEMENTS & CERTIFICATIONS",
    "EDUCATION"
]

sections = {"OTHER": []}

current_section = "OTHER"

for line in text.splitlines():

    cleaned_line = line.strip()

    if cleaned_line.upper() in section_headings:

        current_section = cleaned_line.upper()

        sections[current_section] = []

    else:

        sections[current_section].append(line)


# ---------------------------------
# 5. Create Documents
# ---------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

documents = []

for section, content in sections.items():

    section_text = "\n".join(content).strip()

    if not section_text:
        continue

    chunks = splitter.split_text(section_text)

    for chunk in chunks:

        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": "sample.pdf",
                    "section": section
                }
            )
        )


# ---------------------------------
# 6. Load Embedding Model
# ---------------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

chunks = [
    doc.page_content for doc in documents
]

embeddings = embedding_model.encode(chunks)

embeddings = np.array(
    embeddings
).astype("float32")


# ---------------------------------
# 7. Create FAISS Index
# ---------------------------------

index = faiss.IndexFlatL2(
    embeddings.shape[1]
)

index.add(embeddings)

print("\nFAISS database created successfully!")


# ---------------------------------
# 8. Detect Relevant Section
# ---------------------------------

def detect_section(query):

    query = query.lower()

    if any(word in query for word in [
        "cgpa", "education", "college",
        "degree", "school", "percentage"
    ]):
        return "EDUCATION"

    elif any(word in query for word in [
        "skills", "python", "sql",
        "programming", "technical", "tools"
    ]):
        return "TECHNICAL SKILLS"

    elif any(word in query for word in [
        "project", "chatbot", "crop"
    ]):
        return "KEY PROJECTS"

    elif any(word in query for word in [
        "internship", "experience",
        "company", "work"
    ]):
        return "PROFESSIONAL EXPERIENCE"

    elif any(word in query for word in [
        "achievement", "certification",
        "certificate", "award"
    ]):
        return "ACHIEVEMENTS & CERTIFICATIONS"

    elif any(word in query for word in [
        "summary", "about me", "profile"
    ]):
        return "PROFESSIONAL SUMMARY"

    return None


# ---------------------------------
# 9. Generate RAG Answer
# ---------------------------------

def generate_answer(query):

    selected_section = detect_section(query)

    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(
        query_embedding
    ).astype("float32")

    # Select documents belonging to the section
    if selected_section:

        filtered_docs = [
            doc for doc in documents
            if doc.metadata["section"] == selected_section
        ]

        if filtered_docs:
            search_documents = filtered_docs

            section_embeddings = embedding_model.encode(
                [doc.page_content for doc in filtered_docs]
            )

            section_embeddings = np.array(
                section_embeddings
            ).astype("float32")

            search_index = faiss.IndexFlatL2(
                section_embeddings.shape[1]
            )

            search_index.add(section_embeddings)

        else:
            search_index = index
            search_documents = documents

    else:

        search_index = index
        search_documents = documents

    # Retrieve Top-K chunks
    k = min(2, search_index.ntotal)

    distances, indices = search_index.search(
        query_embedding,
        k=k
    )

    retrieved_chunks = []

    for distance, idx in zip(
        distances[0],
        indices[0]
    ):

        if idx == -1:
            continue

        doc = search_documents[idx]

        retrieved_chunks.append(doc.page_content)

    context = "\n\n".join(retrieved_chunks)

    # Generate answer
    prompt = f"""
    Answer using only the provided resume context.

    If the information is unavailable, say:
    "I couldn't find that information in your resume."

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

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

    return response.choices[0].message.content


# ---------------------------------
# 10. Run Evaluation
# ---------------------------------

passed = 0

print("\n========== RAG EVALUATION ==========")

for i, test in enumerate(test_cases, start=1):

    question = test["question"]

    expected_keywords = test["expected_keywords"]

    print(f"\nTest {i}")
    print("Question:", question)

    actual_answer = generate_answer(question)

    print("Generated Answer:", actual_answer)

    answer_lower = actual_answer.lower()

    if expected_keywords:

        matched = sum(
            keyword.lower() in answer_lower
            for keyword in expected_keywords
        )

        score = matched / len(expected_keywords)

        result = score >= 0.6

    else:

        result = (
            "couldn't find" in answer_lower
            or "not available" in answer_lower
        )

    if result:

        passed += 1

        print("Result: PASS")

    else:

        print("Result: FAIL")


# ---------------------------------
# 11. Final Results
# ---------------------------------

total = len(test_cases)

failed = total - passed

accuracy = (passed / total) * 100

print("\n========== FINAL RESULTS ==========")

print("Total Tests:", total)

print("Passed:", passed)

print("Failed:", failed)

print("Test Pass Rate:", round(accuracy, 2), "%")