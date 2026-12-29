# 📄 RAG-Based PDF Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload PDF documents and ask questions about their content. It retrieves relevant information using semantic search and generates answers using an LLM.

## 🚀 Features

- Upload PDF documents.
- Extract text from PDFs.
- Detect document sections.
- Split text into smaller chunks.
- Generate embeddings using Sentence Transformers.
- Store and retrieve embeddings using FAISS.
- Retrieve relevant context for user questions.
- Generate answers using Groq LLM.
- Display retrieved source information.
- Simple interactive interface using Streamlit.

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
2. PyPDF extracts text from the document.
3. The application identifies document sections.
4. Recursive Character Text Splitter divides text into chunks.
5. Sentence Transformers converts chunks into numerical embeddings.
6. FAISS stores the embeddings and performs similarity search.
7. User submits a question.
8. The question is converted into an embedding.
9. FAISS retrieves the most relevant chunks.
10. Retrieved context is passed to the Groq LLM.
11. The LLM generates an answer based on the retrieved context.
12. Streamlit displays the answer and source information.

## 📦 Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RAG-Chatbot

2. Create a virtual environment
python -m venv venv

3. Activate the environment
Windows:
venv\Scripts\activate

Linux / macOS:
source venv/bin/activate

4. Install dependencies
pip install -r requirements.txt

🔑 API Configuration
This project uses the Groq API.
1. Get an API key from the Groq Console.
2. Create a .env file in the project directory.
3. Add the following:
GROQ_API_KEY=your_groq_api_key

Important: Never upload your .env file or expose your API key publicly.
▶️ Run the Application
streamlit run frontend.py

Open the local Streamlit URL displayed in your terminal.
📁 Project Structure
RAG-Chatbot/
│
├── frontend.py
├── rag_backend.py
├── requirements.txt
├── README.md
└── .gitignore

⚠️ Limitations
- Currently supports text-based PDFs; OCR for scanned documents is not included.
- Section detection is designed primarily for resume-style headings.
- FAISS index is maintained in the current application session and is not permanently stored.
- A Groq API key is required to generate answers.

🎯 Learning Outcomes
Through this project, I explored:
- Retrieval-Augmented Generation (RAG).
- Document loading and text extraction.
- Text chunking strategies.
- Semantic embeddings.
- Vector databases and similarity search.
- Context retrieval.
- LLM integration.
- Building AI applications using Streamlit.

👨‍💻 Author
Meghanath Yaddanapudi
