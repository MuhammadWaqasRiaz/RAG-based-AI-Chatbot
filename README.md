# RAG-based AI Chatbot

A **production-grade, fully local** Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **FAISS**, **sentence-transformers**, and **Ollama**.

Upload documents or scrape websites → ask questions → get AI-powered answers grounded in your content.

---

## Features

| Capability | Details |
|---|---|
| **Document Q&A** | Upload PDF, DOCX, or TXT files and ask questions about their content |
| **Website Q&A** | Provide a URL — the system scrapes, indexes, and answers questions |
| **Local LLM** | Runs entirely offline via Ollama (llama3, mistral, etc.) |
| **Vector Search** | FAISS inner-product index with sentence-transformer embeddings |
| **Session-based** | Each upload/URL creates an isolated index |
| **Async API** | Non-blocking FastAPI endpoints |

---

## Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.10+ | [python.org](https://python.org) |
| Ollama | latest | [ollama.com](https://ollama.com) |
| Git | any | [git-scm.com](https://git-scm.com) |

---

## Quick Start

### 1. Clone & enter the project

```bash
cd "RAG-based AI Chatbot"
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install & start Ollama

Download from [ollama.com](https://ollama.com), then:

```bash
ollama pull llama3
ollama serve          # runs on http://localhost:11434
```

### 5. Configure environment (optional)

Edit `.env` to change model, chunk size, etc. Defaults work out of the box.

### 6. Start the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/documents/upload` | Upload documents → get session ID |
| `POST` | `/api/websites/scrape` | Scrape URL → get session ID |
| `POST` | `/api/ask` | Ask a question against a session |
| `GET` | `/api/sessions` | List active sessions |
| `DELETE` | `/api/sessions/{id}` | Delete a session |

### Upload Documents

```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -F "files=@resume.pdf" \
  -F "files=@transcript.docx"
```

### Scrape a Website

```bash
curl -X POST http://localhost:8000/api/websites/scrape \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com"}'
```

### Ask a Question

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123def456", "question": "What degree is mentioned?"}'
```

---

## Project Structure

```
RAG-based AI Chatbot/
├── .env                          # Environment configuration
├── requirements.txt              # Python dependencies
├── README.md
└── app/
    ├── main.py                   # FastAPI application entry point
    ├── api/
    │   └── routes.py             # All API endpoints
    ├── core/
    │   ├── config.py             # Settings (pydantic-settings)
    │   └── logging.py            # Structured logging setup
    ├── models/
    │   └── schemas.py            # Pydantic request/response models
    ├── services/
    │   ├── document_loader.py    # PDF / DOCX / TXT text extraction
    │   ├── web_scraper.py        # Async website text scraper
    │   ├── chunker.py            # Text splitting into chunks
    │   ├── embedding_service.py  # sentence-transformers wrapper
    │   ├── vector_store.py       # Session-based FAISS manager
    │   ├── llm_service.py        # Ollama LLM client
    │   └── rag_service.py        # RAG orchestrator
    └── utils/                    # Shared utilities (future)
```

---

## Configuration (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | LLM model name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `FAISS_TOP_K` | `5` | Number of chunks retrieved |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## Architecture

```
User ──► FastAPI ──► Document Loader / Web Scraper
                          │
                          ▼
                     Text Chunker
                          │
                          ▼
                   Embedding Service ──► FAISS Vector Store
                          │                      │
                          ▼                      ▼
                     RAG Service ◄── Similarity Search
                          │
                          ▼
                    Ollama LLM ──► Answer
```

---

## License

MIT
