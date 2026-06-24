<div align="center">

# ⚓ KnowledgeAnchor

### Enterprise-Grade RAG (Retrieval-Augmented Generation) System

*Ask questions about your documents. Get cited, grounded answers. Zero hallucinations.*

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6B35?style=for-the-badge)](https://www.trychroma.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

[Features](#-features) • [Architecture](#️-architecture) • [Quick Start](#-quick-start) • [Project Structure](#-project-structure) • [Tech Stack](#️-tech-stack) • [Roadmap](#-roadmap)

</div>

---

## 🎯 What is KnowledgeAnchor?

**KnowledgeAnchor** is an enterprise-grade document intelligence platform built on **Retrieval-Augmented Generation (RAG)**. It transforms your static documents into an interactive knowledge base where you can ask natural-language questions and get precise, auditable answers.

Unlike a generic AI chatbot (e.g., ChatGPT), KnowledgeAnchor:

| Generic Chatbot | KnowledgeAnchor |
|-----------------|-----------------|
| Answers from general training data | Answers **only** from your uploaded documents |
| May hallucinate facts | Explicitly says **"I don't know"** when unsure |
| No source attribution | **Cites the exact file, page, and paragraph** |
| No audit trail | Every claim is fully traceable |
| Sends your data to the cloud | Can run **100% locally** |

### 💼 Real-World Use Cases

| Industry | Use Case | Value |
|----------|----------|-------|
| **Legal** | "What does clause 4.2 say about termination?" | Find clauses in seconds, not hours |
| **Healthcare** | "What's the recommended dosage for X in pediatric patients?" | Quick answers from hospital protocols |
| **Finance** | "What are the tax implications of Section 80C for FY2025-26?" | Instant answers from tax documents |
| **Education** | "Explain quantum entanglement using only Chapter 3." | Grounded study assistance |
| **HR / Enterprise** | "Am I eligible for the parental leave policy?" | Self-service HR policy Q&A |
| **Research** | "Summarise findings from the uploaded papers." | Literature review acceleration |

---

## ✨ Features

### Phase 1 (Current — MVP)
- 📄 **Multi-format Document Support** — Upload PDF, DOCX, and TXT files
- 🧠 **Semantic Search** — Find relevant passages using OpenAI vector embeddings
- ✂️ **Smart Chunking** — Recursive character splitting preserves paragraph and sentence boundaries
- 🔗 **Source Citations** — Every answer includes `[Source: filename, Page: N]` references
- 💬 **Conversational Memory** — Multi-turn chat sessions with conversation history
- 🚫 **Hallucination Prevention** — Explicit "I don't know" response when context is insufficient
- 🗑️ **Document Management** — Index and delete individual documents from the vector store
- 🌙 **Premium Dark UI** — Beautiful, responsive Streamlit interface
- 🧪 **37 Unit Tests** — Full test coverage for parsers and chunking engine
- 🪙 **Token Usage Tracking** — Real-time token consumption display

### Coming Soon
- 🔍 **Hybrid Search** — BM25 keyword + semantic vector search combined
- 📊 **Re-ranking** — Cross-encoder for higher precision retrieval
- 🚀 **REST API** — FastAPI backend with async ingestion
- 🗄️ **Analytics Dashboard** — PostgreSQL query logs, cost tracking
- 🐳 **Docker Deployment** — Full containerised stack
- 📈 **RAGAS Evaluation** — Faithfulness, relevancy, and recall metrics

---

## 🏗️ Architecture

### High-Level System Design

```
┌─────────────────────────────────────────────────────────────┐
│                    CLIENT LAYER                              │
│         Streamlit Web UI  (frontend/app.py)                  │
│    Upload Panel · Chat Interface · Source Citations          │
└────────────────────────┬────────────────────────────────────┘
                         │  Python function calls
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   SERVICE LAYER (app/services/)              │
│                                                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │  parser.py  │  │ chunker.py  │  │  vector_store.py    │ │
│  │             │  │             │  │                     │ │
│  │ PDFParser   │─▶│ Recursive   │─▶│ ChromaDB            │ │
│  │ DOCXParser  │  │ Character   │  │ OpenAI Embeddings   │ │
│  │ TXTParser   │  │ Splitter    │  │ Cosine Similarity   │ │
│  └─────────────┘  └─────────────┘  └──────────┬──────────┘ │
│                                                │             │
│  ┌─────────────────────────────────────────────▼──────────┐ │
│  │                   rag_engine.py                         │ │
│  │  Retrieve top-k chunks → Build context → Call LLM      │ │
│  │  Strict system prompt → Cite sources → Return answer   │ │
│  └─────────────────────────────────────────────────────────┘ │
└────────────────────────┬──────────────────────┬─────────────┘
                         │                       │
              ┌──────────▼──────────┐  ┌─────────▼────────┐
              │  ChromaDB (Local)   │  │  OpenAI API       │
              │  Vector embeddings  │  │  text-embedding-  │
              │  Cosine similarity  │  │  3-small          │
              │  Persistent storage │  │  gpt-4o-mini      │
              └─────────────────────┘  └──────────────────┘
```

### Document Ingestion Pipeline

```
User uploads file
      │
      ▼
┌─────────────┐    ┌──────────────────┐    ┌─────────────────────┐
│   Validate  │───▶│   Parse & Extract│───▶│  Chunk & Clean      │
│             │    │                  │    │                     │
│ • File type │    │ PDFParser        │    │ RecursiveCharacter  │
│ • Max 50 MB │    │  → per page      │    │  TextSplitter       │
│ • Extension │    │ DOCXParser       │    │ chunk_size = 512    │
│   whitelist │    │  → per paragraph │    │ chunk_overlap = 50  │
└─────────────┘    │ TXTParser        │    │ Separators:         │
                   │  → per block     │    │ \n\n → \n → . →    │
                   └──────────────────┘    │  space → ""         │
                                           └──────────┬──────────┘
                                                      │
                                                      ▼
                                           ┌─────────────────────┐
                                           │  Embed & Store      │
                                           │                     │
                                           │ SHA-256 chunk ID    │
                                           │ (source+index+text) │
                                           │ Metadata attached:  │
                                           │  • source filename  │
                                           │  • page / paragraph │
                                           │  • chunk_index      │
                                           │ ChromaDB upsert     │
                                           │  (idempotent)       │
                                           └─────────────────────┘
```

### Query Pipeline

```
User asks a question
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│  RAG Engine                                                  │
│                                                              │
│  1. Embed the question (text-embedding-3-small)              │
│  2. Cosine similarity search → top-5 chunks                  │
│  3. Build context block with [Source: X, Page: N] labels     │
│  4. System prompt: "Answer ONLY from context. Cite sources." │
│  5. Include conversation history (multi-turn support)        │
│  6. Call gpt-4o-mini (temp=0.1 for factual accuracy)        │
│  7. Return answer + sources + token count                    │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
Answer with citations → displayed in Streamlit chat UI
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.9+** installed
- An **OpenAI API key** with access to:
  - `text-embedding-3-small` (embeddings)
  - `gpt-4o-mini` (chat completions)

### 1. Clone the Repository

```bash
git clone https://github.com/JayRathod07/knowledge-anchor.git
cd knowledge-anchor
```

### 2. Set Up Python Environment

```powershell
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows PowerShell
# source venv/bin/activate     # macOS / Linux

# Install all dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables

```powershell
# Copy the template
copy .env.example .env
```

Open `.env` in any text editor and fill in your OpenAI API key:

```env
OPENAI_API_KEY=sk-your-actual-key-here
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
VECTOR_DB_PATH=./data/chroma_db
COLLECTION_NAME=documents
CHUNK_SIZE=512
CHUNK_OVERLAP=50
TOP_K_RETRIEVAL=5
```

### 4. Run the Application

```powershell
streamlit run frontend/app.py
```

Open your browser at **`http://localhost:8501`**

### 5. Start Using KnowledgeAnchor

1. **Upload a document** using the sidebar (PDF, DOCX, or TXT)
2. Click **"⚡ Index Document"** — the system parses, chunks, and embeds it
3. **Ask a question** in the chat box
4. View the **answer with source citations** and expandable source snippets

---

## 📁 Project Structure

```
knowledge-anchor/
│
├── 📂 app/                              # Core application logic
│   ├── __init__.py
│   ├── 📂 core/
│   │   ├── __init__.py
│   │   └── config.py                   # Pydantic-settings configuration
│   │                                   # Reads .env, exposes type-safe Settings
│   │
│   ├── 📂 services/
│   │   ├── __init__.py
│   │   ├── parser.py                   # Document parsers
│   │   │                               # ├── BaseParser (ABC)
│   │   │                               # ├── PDFParser  (pypdf, per-page)
│   │   │                               # ├── DOCXParser (python-docx, per-paragraph)
│   │   │                               # ├── TXTParser  (per blank-line block)
│   │   │                               # └── get_parser() factory function
│   │   │
│   │   ├── chunker.py                  # Text chunking service
│   │   │                               # ├── RecursiveCharacterTextSplitter
│   │   │                               # ├── SHA-256 chunk ID generation
│   │   │                               # └── Metadata inheritance
│   │   │
│   │   ├── vector_store.py             # ChromaDB wrapper
│   │   │                               # ├── Cosine similarity collection
│   │   │                               # ├── add_chunks() — upsert/idempotent
│   │   │                               # ├── search() — semantic similarity
│   │   │                               # ├── delete_by_source()
│   │   │                               # └── list_sources()
│   │   │
│   │   └── rag_engine.py               # Core RAG orchestration
│   │                                   # ├── Strict hallucination-prevention prompt
│   │                                   # ├── Source citation builder
│   │                                   # ├── Multi-turn conversation support
│   │                                   # └── Tenacity retry on OpenAI errors
│   │
│   └── 📂 utils/
│       ├── __init__.py
│       └── helpers.py                  # Shared utilities
│                                       # ├── File validation (type, size)
│                                       # ├── Temp file management
│                                       # ├── Citation formatting
│                                       # └── Logging setup
│
├── 📂 frontend/
│   └── app.py                          # Streamlit UI
│                                       # ├── Premium dark-mode design
│                                       # ├── Document upload + indexing
│                                       # ├── Chat interface with history
│                                       # ├── Source citation panel
│                                       # ├── Token usage tracker
│                                       # └── Document delete functionality
│
├── 📂 tests/
│   ├── __init__.py
│   ├── conftest.py                     # Shared fixtures (sample PDF, TXT, text)
│   └── 📂 unit/
│       ├── __init__.py
│       ├── test_parser.py              # 17 tests — PDFParser, TXTParser, factory
│       └── test_chunker.py             # 20 tests — structure, metadata, determinism
│
├── 📂 data/
│   ├── raw/                            # Uploaded documents (git-ignored)
│   └── chroma_db/                      # ChromaDB vector storage (git-ignored)
│
├── .env.example                        # Environment variable template
├── .gitignore                          # Python, venv, secrets, local DB
├── pytest.ini                          # Pytest configuration
├── requirements.txt                    # All Python dependencies
└── README.md                           # This file
```

---

## 🛠️ Tech Stack

### Core Technologies

| Component | Technology | Version | Why This Choice |
|-----------|-----------|---------|-----------------|
| **Language** | Python | 3.9+ | Rich ML/AI ecosystem |
| **Embeddings** | OpenAI `text-embedding-3-small` | — | High quality, $0.02/1M tokens |
| **LLM** | OpenAI `gpt-4o-mini` | — | Fast, accurate, cost-effective |
| **Vector DB** | ChromaDB | 0.5.3 | Zero-config local persistent store |
| **Text Splitting** | LangChain TextSplitters | 0.2.2 | Semantic boundary awareness |
| **PDF Parsing** | pypdf | 4.2.0 | Pure Python, no system deps |
| **DOCX Parsing** | python-docx | 1.1.2 | Official OOXML support |
| **Frontend** | Streamlit | 1.36.0 | Rapid interactive data apps |
| **Config** | pydantic-settings | 2.3.3 | Type-safe env variable loading |
| **API Framework** | FastAPI | 0.111.0 | Async, auto-docs, Pydantic-native |
| **Retry Logic** | tenacity | 8.4.1 | Exponential backoff on API errors |
| **Testing** | pytest + pytest-asyncio | 8.2.2 | Industry-standard test framework |
| **Type Checking** | mypy | 1.10.1 | Static type safety |

### Why Raw Implementation (No LangChain Chains)?

This project intentionally builds the RAG pipeline **from scratch** rather than using LangChain's high-level chains:

```python
# ❌ LangChain way (hidden complexity, version churn)
chain = ConversationalRetrievalChain.from_llm(llm, retriever)

# ✅ KnowledgeAnchor way (explicit, understandable, controllable)
chunks = vector_store.search(question, top_k=5)
context = build_context_with_citations(chunks)
answer = await openai_client.chat.completions.create(...)
```

**Benefits:**
- Full control over chunking, retrieval, and prompting strategies
- No hidden abstractions that break across LangChain versions
- Clear separation of concerns between each pipeline stage
- Easier to debug, extend, and optimise

---

## 🧪 Testing

### Run All Tests

```powershell
pytest tests/ -v
```

### Test Coverage Summary

```
tests/unit/test_parser.py   — 17 tests
  TestPDFParser             — parse(), metadata, page numbers, error handling
  TestTXTParser             — parse(), block splitting, whitespace stripping
  TestGetParserFactory      — extension routing, case insensitivity, errors

tests/unit/test_chunker.py  — 20 tests
  TestChunkerOutputStructure— types, chunk_id, content, metadata
  TestMetadataInheritance   — source/page preservation, chunk_index, size
  TestChunkSizeConstraints  — max size, short/long document handling
  TestDeterminism           — idempotency, uniqueness, cross-doc isolation
  TestEdgeCases             — empty list, whitespace-only, multi-doc, chunk_text()

Total: 37 tests ✅ — 0 failures
```

### Key Engineering Decisions in Tests

**Deterministic Chunk IDs** — The `_generate_chunk_id()` function uses a salt of `source + index + content` to guarantee uniqueness even when documents contain repeated identical paragraphs:

```python
# ✅ Same document, different positions → different IDs
id_a = _generate_chunk_id("word word", source="doc.pdf", index=0)
id_b = _generate_chunk_id("word word", source="doc.pdf", index=1)
assert id_a != id_b

# ✅ Different documents, same content → different IDs
id_a = _generate_chunk_id("same text", source="file_a.pdf", index=0)
id_b = _generate_chunk_id("same text", source="file_b.pdf", index=0)
assert id_a != id_b
```

---

## ⚙️ Configuration Reference

All settings are managed via environment variables loaded from `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI secret key |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model name |
| `LLM_MODEL` | `gpt-4o-mini` | Chat completion model |
| `VECTOR_DB_PATH` | `./data/chroma_db` | ChromaDB local storage path |
| `COLLECTION_NAME` | `documents` | ChromaDB collection name |
| `CHUNK_SIZE` | `512` | Max characters per text chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `TOP_K_RETRIEVAL` | `5` | Chunks retrieved per query |
| `APP_NAME` | `KnowledgeAnchor` | Application display name |
| `DEBUG` | `False` | Enable debug logging |

### Chunking Strategy Explained

```
Original Page Text (1500 chars)
│
▼ RecursiveCharacterTextSplitter
│   Tries separators in order:
│   1. "\n\n"  → paragraph boundaries (preferred)
│   2. "\n"    → line breaks
│   3. ". "    → sentence endings
│   4. " "     → word boundaries
│   5. ""      → character (last resort)
│
▼ Produces chunks of ≤512 chars with 50-char overlap
│
├── Chunk 0: chars 0–512   (ID: sha256("doc.pdf::0::text..."))
├── Chunk 1: chars 462–974 (ID: sha256("doc.pdf::1::text..."))
└── Chunk 2: chars 924–1436 (ID: sha256("doc.pdf::2::text..."))
```

---

## 🔒 Security Considerations

- **API Keys**: Stored in `.env`, never hardcoded, excluded via `.gitignore`
- **File Validation**: Whitelist-only file types (PDF, DOCX, TXT), max 50 MB
- **Temp Files**: Cleaned up immediately after processing (`try/finally`)
- **Prompt Hardening**: System prompt explicitly prevents use of outside knowledge
- **No Sensitive Data in Logs**: Logging configuration suppresses API keys and file content

---

## 💰 Cost Estimation (OpenAI API)

For typical development use:

| Operation | Cost |
|-----------|------|
| Embed 100 pages (~500KB text) | ~$0.01 |
| 100 queries | ~$0.05–$0.15 |
| **Total for a day of development** | **< $0.50** |

**Cost optimisation tips:**
- `text-embedding-3-small` is 5x cheaper than `text-embedding-3-large`
- `gpt-4o-mini` is ~97% cheaper than `gpt-4o` with comparable accuracy for RAG
- ChromaDB stores embeddings locally — no repeated embedding cost on restart
- Idempotent upserts mean re-uploading the same file doesn't cost extra

---

## 🗺️ Roadmap

### ✅ Phase 1 — Local MVP (Current)
- [x] PDF, DOCX, TXT document parsers
- [x] Recursive semantic chunking with SHA-256 IDs
- [x] ChromaDB vector store with cosine similarity
- [x] OpenAI embeddings + GPT-4o-mini generation
- [x] Strict hallucination-prevention system prompt
- [x] Source citations (`[Source: file, Page: N]`)
- [x] Multi-turn conversation memory
- [x] Document delete-by-source
- [x] Premium dark-mode Streamlit UI
- [x] 37 unit tests (0 failures)

### 🔜 Phase 2 — Production REST API
- [ ] FastAPI server with `POST /upload`, `POST /query`, `GET /documents`
- [ ] Async background ingestion (non-blocking uploads)
- [ ] API Key authentication (`X-API-Key` header)
- [ ] Rate limiting (100 req/min per key)
- [ ] Structured JSON logging with correlation IDs
- [ ] Pydantic request/response schemas

### 🔜 Phase 3 — Advanced Retrieval
- [ ] Hybrid search: BM25 (sparse) + dense vector (combined)
- [ ] Cross-encoder re-ranking for precision improvement
- [ ] Query rewriting (LLM reformulates ambiguous queries)
- [ ] Conversation-aware query expansion

### 🔜 Phase 4 — Analytics & Feedback
- [ ] PostgreSQL metadata store (document info, query logs)
- [ ] User feedback endpoint (thumbs up/down per answer)
- [ ] Token usage and cost tracking per query
- [ ] Analytics dashboard

### 🔜 Phase 5 — Production Deployment
- [ ] Docker Compose (API + PostgreSQL + ChromaDB + Streamlit)
- [ ] RAGAS evaluation suite (faithfulness, relevancy, recall)
- [ ] GitHub Actions CI/CD pipeline
- [ ] Cloud deployment guide (AWS ECS / Render / Railway)

---

## 🤝 Contributing

Contributions are welcome! Please read the guidelines before submitting a PR:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Write tests for new functionality
4. Ensure all tests pass: `pytest tests/ -v`
5. Submit a pull request with a clear description

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Jay Rathod**
- GitHub: [@JayRathod07](https://github.com/JayRathod07)
- Email: jayrathod121005@gmail.com

---

<div align="center">

**⚓ KnowledgeAnchor** — *Ground your AI in facts, not fiction.*

Built with ❤️ as part of a portfolio RAG system project.

</div>
