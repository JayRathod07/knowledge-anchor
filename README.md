# ⚓ KnowledgeAnchor

**Enterprise RAG System — Turn any document collection into a citable AI assistant**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-orange)](https://console.groq.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-purple)](https://trychroma.com)
[![Tests](https://img.shields.io/badge/tests-156%20passing-brightgreen)](#testing)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📸 Demo

![KnowledgeAnchor — answering a question with cited sources](docs/demo.png)

---

## What is KnowledgeAnchor?

KnowledgeAnchor is a production-grade Retrieval-Augmented Generation (RAG) system that:

- 📄 **Ingests** PDF, DOCX, and TXT documents
- 🔍 **Retrieves** relevant passages using hybrid keyword + semantic search
- 🧠 **Generates** precise answers with inline source citations
- 💬 **Remembers** context across multi-turn conversations
- 🔐 **Secures** all endpoints with API key authentication

> **"I only answer from your documents — and I cite every claim."**

---

## Architecture

```
                              ┌─────────────────────────────────────┐
                              │           User / Client              │
                              └───────────┬──────────────────────────┘
                                          │
                              ┌───────────▼─────────────────────────┐
                              │          Nginx (Port 80)             │
                              │   /        → Streamlit UI            │
                              │   /api/    → FastAPI REST            │
                              └───────────┬─────────────────────────┘
                        ┌─────────────────┴───────────────────┐
                        │                                     │
             ┌──────────▼──────────┐               ┌──────────▼──────────┐
             │   Streamlit UI      │               │   FastAPI Backend    │
             │   (Port 8501)       │               │   (Port 8000)        │
             │                     │               │                      │
             │  • Document upload  │               │  POST /upload        │
             │  • Chat interface   │               │  POST /query         │
             │  • Source viewer    │               │  GET  /documents     │
             └─────────────────────┘               │  POST /conversations │
                                                   │  GET  /health        │
                                                   └──────────┬──────────┘
                                                              │
                           ┌──────────────────────────────────┤
                           │                                  │
              ┌────────────▼───────────┐          ┌───────────▼──────────┐
              │   HybridRetriever      │          │     RAGEngine         │
              │                        │          │                       │
              │  ┌──────────────────┐  │          │  1. Build context     │
              │  │  BM25 Keyword    │  │          │  2. Inject history    │
              │  │  (rank_bm25)     │  │          │  3. Call OpenAI       │
              │  └──────────────────┘  │          │  4. Save to session   │
              │         ↓ RRF          │          └───────────────────────┘
              │  ┌──────────────────┐  │
              │  │  Vector Semantic │  │
              │  │  (ChromaDB)      │  │
              │  └──────────────────┘  │
              └────────────────────────┘
```

---

## Feature Highlights

| Feature | Details |
|---------|---------|
| **Document Ingestion** | PDF, DOCX, TXT · async background task (no HTTP timeout) |
| **Hybrid Search** | BM25 keyword + vector semantic · merged via Reciprocal Rank Fusion |
| **Re-ranking** | Optional cross-encoder (sentence-transformers) for precision |
| **Query Rewriting** | Optional LLM query reformulation for better recall |
| **Conversation Memory** | In-memory sessions with TTL · multi-turn Q&A |
| **Source Citations** | Every answer cites `[Source: file.pdf, Page: N]` |
| **API Security** | `X-API-Key` header auth · disabled in dev, enforced in prod |
| **Monitoring** | Request + query logs → `data/query_logs.jsonl` |
| **Containerised** | Docker + Docker Compose + Nginx |

---

## Quick Start

### Option 1 — Docker (Recommended)

```bash
git clone https://github.com/JayRathod07/knowledge-anchor.git
cd knowledge-anchor

cp .env.example .env
# Edit .env → add OPENAI_API_KEY=sk-...

docker-compose up --build
# Open http://localhost
```

### Option 2 — Local

```bash
git clone https://github.com/JayRathod07/knowledge-anchor.git
cd knowledge-anchor
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env → add OPENAI_API_KEY=sk-...

uvicorn app.main:app --reload          # API on :8000
streamlit run frontend/app.py          # UI  on :8501
```

---

## API Usage

```bash
# Health check
curl http://localhost:8000/health

# Upload a document
curl -X POST http://localhost:8000/upload \
  -F "file=@contract.pdf"

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the payment terms?"}'

# Multi-turn conversation
SESSION=$(curl -s -X POST http://localhost:8000/conversations | python -c "import sys,json; print(json.load(sys.stdin)['session_id'])")
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Summarise the contract\", \"conversation_id\": \"$SESSION\"}"
```

Full API reference → [`docs/api-docs.md`](docs/api-docs.md)

---

## Project Structure

```
knowledge-anchor/
├── app/
│   ├── main.py                 FastAPI entry point + middleware
│   ├── api/
│   │   ├── routes.py           All REST endpoints
│   │   └── dependencies.py     Singleton DI for services
│   ├── core/
│   │   ├── config.py           Settings (pydantic-settings)
│   │   ├── security.py         API key auth
│   │   ├── logging.py          Structured JSON logging
│   │   └── monitoring.py       Request + query logging (Phase 4)
│   ├── models/
│   │   ├── schemas.py          Pydantic request/response schemas
│   │   └── domain.py           Business domain entities
│   └── services/
│       ├── parser.py           PDF / DOCX / TXT parsers
│       ├── chunker.py          RecursiveCharacterTextSplitter
│       ├── vector_store.py     ChromaDB vector store
│       ├── rag_engine.py       LLM orchestration
│       ├── retriever.py        Hybrid BM25 + vector + RRF
│       └── conversation.py     In-memory session store
├── frontend/
│   └── app.py                  Streamlit UI
├── tests/
│   ├── unit/                   56 unit tests
│   └── integration/            37 integration tests
├── scripts/
│   └── evaluate.py             Offline RAG evaluation
├── docs/
│   ├── api-docs.md             Full API reference
│   └── deployment.md           Docker + cloud deployment guide
├── docker/
│   └── nginx.conf              Reverse proxy config
├── Dockerfile                  FastAPI image (multi-stage)
├── Dockerfile.frontend         Streamlit image
├── docker-compose.yml          Full-stack orchestration
└── requirements.txt
```

---

## Development

```bash
# Run all tests
python -m pytest tests/ -v

# Run only unit tests
python -m pytest tests/unit/ -v

# Run evaluation (API must be running)
python scripts/evaluate.py

# Save evaluation report
python scripts/evaluate.py --output eval_report.json
```

---

## Development Phases

| Phase | Status | Milestones |
|-------|--------|------------|
| Phase 1: MVP | ✅ Done | PDF parser, chunker, ChromaDB, RAGEngine, Streamlit UI |
| Phase 2: Production API | ✅ Done | FastAPI, async ingestion, Pydantic schemas, API key auth |
| Phase 3: Advanced RAG | ✅ Done | Hybrid search, RRF, re-ranking, query rewriting, conversation memory |
| Phase 4: Production Polish | ✅ Done | Docker, monitoring, evaluation, documentation |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 |
| Web Framework | FastAPI 0.111 |
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | ChromaDB 0.5 |
| Keyword Search | rank-bm25 |
| UI | Streamlit 1.36 |
| Container | Docker + Docker Compose |
| Proxy | Nginx |
| Testing | pytest + pytest-asyncio |

---

## License

MIT — see [LICENSE](LICENSE)
