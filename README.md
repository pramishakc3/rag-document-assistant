# 📄 RAG Document Assistant

A production-ready **Retrieval-Augmented Generation (RAG)** pipeline built with **OpenAI**, **Supabase pgvector**, and **FastAPI**.

Upload any document (PDF or plain text), ask questions in natural language, and get accurate, grounded answers — powered by semantic search and GPT.

---

## 🚀 Features

- 📥 **PDF & text document ingestion** — upload files via REST API
- 🔍 **Semantic vector search** — finds the most relevant chunks using cosine similarity
- 🤖 **GPT-powered answers** — grounded strictly in uploaded document content
- 🗄️ **Supabase + pgvector** — scalable vector storage with PostgreSQL
- ⚡ **FastAPI** — async REST API with auto-generated Swagger docs
- 🔒 **Session isolation** — query specific documents using session IDs

---

## 🏗️ Architecture

```
User Query
    │
    ▼
[FastAPI API]
    │
    ├── /upload/pdf or /upload/text
    │       │
    │       ▼
    │   [Text Chunking] → [OpenAI Embeddings] → [Supabase pgvector Store]
    │
    └── /query
            │
            ▼
        [Embed Query] → [Supabase Vector Search] → [Top K Chunks]
            │
            ▼
        [GPT-4o-mini] → [Grounded Answer]
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector DB | Supabase + pgvector |
| API Framework | FastAPI |
| PDF Parsing | pdfplumber |
| Auth & Config | python-dotenv |

---

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/pramisha-kc/rag-document-assistant.git
cd rag-document-assistant
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
# Edit .env and add your OpenAI and Supabase credentials
```

### 4. Set up Supabase
- Create a free project at [supabase.com](https://supabase.com)
- Open the **SQL Editor** and run the contents of `supabase_setup.sql`
- This creates the `documents` table, vector index, and search function

### 5. Run the API
```bash
uvicorn src.api:app --reload
```

Visit `http://localhost:8000/docs` for the interactive Swagger UI.

---

## 📡 API Endpoints

### Upload a PDF
```bash
curl -X POST http://localhost:8000/upload/pdf \
  -F "file=@your_document.pdf"
```

### Upload plain text
```bash
curl -X POST http://localhost:8000/upload/text \
  -H "Content-Type: application/json" \
  -d '{"content": "Your document content here...", "source": "my-doc"}'
```

### Ask a question
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main findings?", "session_id": "your-session-id"}'
```

**Response:**
```json
{
  "query": "What are the main findings?",
  "answer": "Based on the document, the main findings are...",
  "sources_used": 4,
  "session_id": "abc-123"
}
```

---

## 💡 Use Cases

- 📋 Legal document Q&A
- 🏥 Medical report summarisation
- 📊 Research paper analysis
- 🏢 Internal knowledge base assistant
- 🎖️ Claims and entitlement document processing

---

## 🗂️ Project Structure

```
rag-document-assistant/
├── src/
│   ├── rag_engine.py      # Core RAG pipeline (embed, store, retrieve, generate)
│   └── api.py             # FastAPI REST endpoints
├── supabase_setup.sql     # Database schema and vector search function
├── requirements.txt
├── .env.example
└── README.md
```

---

## 👩‍💻 Author

**Pramisha KC**
AI & Automation Specialist | Python | Machine Learning | Intelligent Automation

- 📧 pramishakc3377@gmail.com
- 🔗 [LinkedIn](https://linkedin.com/in/pramisha-kc-456513176)
- 📍 Sydney, NSW, Australia

---

## 📄 License

MIT License — free to use and modify.
