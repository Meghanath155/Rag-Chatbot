# 📄 RAG-Based PDF Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload PDF documents and ask questions about their content. It retrieves relevant information using semantic search and generates answers using an LLM.

## 🚀 Features

- Upload PDF documents.
- Extract text using PyPDF.
- Detect document sections.
- Split text into smaller chunks.
- Generate embeddings using Sentence Transformers.
- Perform similarity search using FAISS.
- Retrieve relevant context for user questions.
- Generate answers using Groq LLM.
- Display retrieved source information.
- Interactive interface using Streamlit.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| PyPDF | PDF text extraction |
| LangChain Text Splitters | Text chunking |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| Groq | LLM inference |
| NumPy | Numerical operations |
| Python-dotenv | Environment variable management |

## 🔄 How It Works

1. User uploads a PDF document.
2. PyPDF extracts text from the PDF.
3. The application identifies document sections.
4. Recursive Character Text Splitter divides text into chunks.
5. Sentence Transformers converts chunks into numerical embeddings.
6. FAISS stores the embeddings and performs similarity search.
7. User submits a question.
8. The question is converted into an embedding.
9. FAISS retrieves relevant chunks.
10. Retrieved context is passed to the Groq LLM.
11. The LLM generates an answer based on the retrieved context.
12. Streamlit displays the answer and source information.

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Meghanath155/Rag-Chatbot.git
cd Rag-Chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## 🔑 API Configuration

This project uses the Groq API.

1. Get an API key from the Groq Console.
2. Create a `.env` file in the project directory.
3. Add the following:

```env
GROQ_API_KEY=your_groq_api_key
```

**Important:** Never upload your `.env` file or expose your API key publicly.

## ▶️ Run the Application

```bash
streamlit run frontend.py
```

Open the local Streamlit URL displayed in your terminal.

## 📁 Project Structure

```text
Rag-Chatbot/
│
├── frontend.py
├── rag_backend.py
├── rag_pipeline.py
├── rag_evaluation.py
├── pdf_reader.py
├── embeddings.py
├── vector_store.py
├── groq_test.py
├── semantic_chunking.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚠️ Limitations

- Supports text-based PDFs; OCR for scanned documents is not included.
- Section detection is primarily designed for resume-style headings.
- FAISS index is maintained during the current application session and is not permanently stored.
- A Groq API key is required to generate answers.

## 🎯 Learning Outcomes

Through this project, I explored:

- Retrieval-Augmented Generation (RAG).
- PDF text extraction.
- Text chunking strategies.
- Semantic embeddings.
- Vector similarity search.
- Context retrieval.
- LLM integration.
- Building AI applications using Streamlit.

## 👨‍💻 Author

**Meghanath Yaddanapudi**

B.Tech – Artificial Intelligence and Data Science
