<div align="center">

# 🤖 AI Job & CV Research Assistant

**A production-ready RAG (Retrieval-Augmented Generation) powered API that helps candidates understand job requirements and how well their resume matches a target company.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6B35?style=for-the-badge)](https://trychroma.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Qwen2.5--7B-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)

</div>

---

## 📖 Overview

The **AI Job & CV Research Assistant** is a backend API built at the end of the [CampusX LangChain series](https://www.youtube.com/@campusx-official). It demonstrates advanced LangChain concepts applied to a real-world use case:

> Upload your resume (PDF) and ask the AI anything — _"Am I eligible for this Software Engineer role?"_, _"What skills am I missing?"_, _"What does NexusTech Solutions look for in interns?"_ — and get grounded, evidence-based answers drawn directly from company documents and your own CV.

### ✨ Key Features

| Feature                         | Details                                                                       |
| ------------------------------- | ----------------------------------------------------------------------------- |
| 🔍 **Dual RAG Pipeline**        | Simultaneously retrieves context from company knowledge base & user resume    |
| 📄 **PDF Resume Upload**        | Upload any PDF resume via REST API on the first message                       |
| 🧠 **Persistent Company KB**    | Company policies and JD documents pre-loaded into ChromaDB                    |
| ⚡ **MMR Retrieval**            | Maximal Marginal Relevance for diverse, non-redundant context                 |
| 💬 **Multi-turn Chat**          | Maintains conversation history across turns using LangChain messages          |
| 🏗️ **Structured Output Schema** | Pydantic `JobAnalysis` model with eligibility, matched & missing requirements |
| 🚀 **FastAPI Backend**          | Auto-generated Swagger docs at `/docs`                                        |

---

## 🏛️ Architecture

```
User Query + Resume PDF
        │
        ▼
┌──────────────────────────────────────────────┐
│              FastAPI  /api/chat               │
│                                              │
│  ┌─────────────────┐  ┌──────────────────┐  │
│  │  Resume Upload  │  │  Conversation    │  │
│  │  (first turn)   │  │  History         │  │
│  └────────┬────────┘  └──────────────────┘  │
│           │                                  │
│  ┌────────▼───────────────────────────────┐  │
│  │     RunnableParallel (LangChain)       │  │
│  │                                        │  │
│  │  ┌─────────────────┐  ┌─────────────┐ │  │
│  │  │ Company Retriever│  │Resume       │ │  │
│  │  │ (ChromaDB / MMR) │  │Retriever    │ │  │
│  │  │ company_documents│  │(ChromaDB/   │ │  │
│  │  │ vector store     │  │in-memory)   │ │  │
│  │  └─────────────────┘  └─────────────┘ │  │
│  └────────────────────────────────────────┘  │
│                    │                         │
│  ┌─────────────────▼──────────────────────┐  │
│  │         Prompt Template                │  │
│  │  System + Company Context +            │  │
│  │  Resume Context + User Query           │  │
│  └─────────────────┬──────────────────────┘  │
│                    │                         │
│  ┌─────────────────▼──────────────────────┐  │
│  │    Qwen2.5-7B-Instruct (HuggingFace)  │  │
│  └─────────────────┬──────────────────────┘  │
│                    │                         │
└────────────────────┼─────────────────────────┘
                     ▼
              AI Response (JSON)
```

---

## 🗂️ Project Structure

```
AI_Job_CV_Research_Assistant/
├── backend/
│   ├── main.py                          # FastAPI app & chat endpoint
│   ├── rag/
│   │   ├── company_retriever.py         # MMR retriever over company ChromaDB
│   │   ├── resume_retriever.py          # MMR retriever over resume ChromaDB
│   │   ├── resume_vector_store.py       # In-memory Chroma store for resumes
│   │   ├── document_splitter.py         # RecursiveCharacterTextSplitter helper
│   │   ├── embeddings_creator.py        # HuggingFace embeddings utility
│   │   ├── output_schema.py             # Pydantic JobAnalysis schema
│   │   └── template.py                  # System & query PromptTemplates
│   └── utils/
│       └── file_handler.py              # Async PDF upload handler (UUID filenames)
│
├── company_documents/                   # Place company PDFs here (gitignored)
│   └── .gitkeep
│
├── company_vector_store_data/           # ChromaDB persistence (gitignored)
│
├── uploads/                             # Uploaded resumes (gitignored)
│   └── .gitkeep
│
├── vector_store.py                      # Shared ChromaDB client (company KB)
├── adding_company_data_in_vector_db.py  # One-time ingestion script
│
├── .env.example                         # Environment variable template
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.10+
- A [HuggingFace](https://huggingface.co/settings/tokens) account with an API token (free tier works)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/AI_Job_CV_Research_Assistant.git
cd AI_Job_CV_Research_Assistant
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install fastapi uvicorn python-dotenv \
            langchain langchain-community langchain-core langchain-text-splitters \
            langchain-chroma langchain-huggingface \
            sentence-transformers chromadb pypdf pydantic
```

> 💡 **Tip:** After installing, freeze your environment: `pip freeze > requirements.txt`

### 4. Configure environment variables

```bash
cp .env.example .env
# Then open .env and fill in your HF_TOKEN
```

### 5. Add company documents

Drop your company PDF files (job descriptions, policies, etc.) into the `company_documents/` folder.

### 6. Ingest company documents into ChromaDB

```bash
python adding_company_data_in_vector_db.py
```

This loads all PDFs from `company_documents/`, splits them into chunks, and persists them to `company_vector_store_data/`.

### 7. Start the API server

```bash
uvicorn backend.main:app --reload
```

The API will be available at **http://127.0.0.1:8000**

---

## 🚀 Usage

### Interactive Docs

Visit **http://127.0.0.1:8000/docs** for the auto-generated Swagger UI.

### API Endpoints

| Method | Endpoint    | Description        |
| ------ | ----------- | ------------------ |
| `GET`  | `/`         | Health check       |
| `POST` | `/api/chat` | Main chat endpoint |

### `/api/chat` — Request Format

This endpoint accepts `multipart/form-data`:

| Field   | Type       | Required           | Description                     |
| ------- | ---------- | ------------------ | ------------------------------- |
| `query` | `string`   | ✅ Always          | Your question for the assistant |
| `file`  | `PDF file` | ✅ First turn only | Your resume in PDF format       |

### Example with `curl`

**First message (include your resume):**

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -F "query=Am I a good fit for the Software Engineer role?" \
  -F "file=@/path/to/your/resume.pdf"
```

**Follow-up messages (no file needed):**

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -F "query=What skills am I missing for this position?"
```

### Example Response

```json
{
  "message": "Response generated successfully",
  "Ai_reply": "Based on the job description and your resume, you appear to be a strong candidate. You have matched 4 out of 6 required qualifications. The key gap is production experience with Kubernetes...",
  "messages": [...]
}
```

---

## 🧠 LangChain Concepts Demonstrated

This project covers the following topics from the **CampusX LangChain series**:

- ✅ **Document Loaders** — `PyPDFLoader`, `DirectoryLoader`
- ✅ **Text Splitters** — `RecursiveCharacterTextSplitter`
- ✅ **Embeddings** — `HuggingFaceEmbeddings` with `sentence-transformers/all-MiniLM-L6-v2`
- ✅ **Vector Stores** — `ChromaDB` (persistent + in-memory)
- ✅ **Retrievers** — MMR (Maximal Marginal Relevance) retrieval
- ✅ **Prompt Templates** — `PromptTemplate` for system & query prompts
- ✅ **Chains** — `RunnableParallel` for concurrent dual-context retrieval
- ✅ **Chat Models** — `ChatHuggingFace` + `HuggingFaceEndpoint` (Qwen2.5-7B)
- ✅ **Message History** — `SystemMessage`, `HumanMessage`, `AIMessage`
- ✅ **Structured Output** — Pydantic `BaseModel` output schema
- ✅ **FastAPI Integration** — Async endpoints with file upload support

---

## 🔮 Future Improvements

- [ ] Add `requirements.txt` / `pyproject.toml`
- [ ] Per-session conversation isolation (session ID / Redis)
- [ ] Structured output via `.with_structured_output(JobAnalysis)`
- [ ] Frontend UI (React / Streamlit)
- [ ] Support for multiple resume formats (DOCX, TXT)
- [ ] Docker + Docker Compose setup
- [ ] Unit & integration tests

---

## 📚 Learning Resource

This project was built as the capstone of the **[CampusX LangChain Series](https://www.youtube.com/@campusx-official)** — a comprehensive Hindi-language YouTube series covering LangChain from basics to production.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<div align="center">
Made with ❤️ by <strong>Muhammad Hashim</strong> — Built after completing the CampusX LangChain Series
</div>
