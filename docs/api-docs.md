# KnowledgeAnchor API Reference

Base URL: `http://localhost:8000`  
Auth header (when enabled): `X-API-Key: <your-key>`

---

## Health

### `GET /health`
Check API health and vector store status.

**Response 200**
```json
{
  "status": "healthy",
  "version": "4.0.0",
  "app_name": "KnowledgeAnchor",
  "vector_store_chunks": 142
}
```

---

## Documents

### `POST /upload`
Upload and asynchronously index a document.

**Request** — `multipart/form-data`
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `file` | file | ✅ | PDF, DOCX, or TXT (max 50 MB) |

**Response 202**
```json
{
  "status": "accepted",
  "document_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "contract.pdf",
  "chunks_indexed": 0,
  "message": "Document 'contract.pdf' received and queued for indexing."
}
```

**Errors**
| Code | Reason |
|------|--------|
| 400 | Unsupported file type or empty file |
| 413 | File exceeds size limit |
| 401 | Missing or invalid API key |

---

### `GET /documents`
List all indexed source documents.

**Response 200**
```json
{
  "documents": [
    { "filename": "contract.pdf", "total_chunks": 0 },
    { "filename": "policy.docx", "total_chunks": 0 }
  ],
  "total_documents": 2
}
```

---

### `DELETE /documents/{source}`
Remove all indexed chunks for a specific document.

| Param | Type | Description |
|-------|------|-------------|
| `source` | path | Exact filename as stored (e.g. `contract.pdf`) |

**Response 200**
```json
{
  "status": "deleted",
  "chunks_deleted": 23,
  "filename": "contract.pdf"
}
```

**Errors** — `404` if source not found.

---

## Query

### `POST /query`
Ask a question about indexed documents.

**Request Body**
```json
{
  "question": "What are the termination conditions?",
  "top_k": 5,
  "conversation_id": null,
  "use_hybrid": null,
  "use_reranking": null,
  "rewrite_query": null
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `question` | string | required | Your question (1–2000 chars) |
| `top_k` | int | 5 | Chunks to retrieve (1–20) |
| `conversation_id` | string\|null | null | Session ID for multi-turn chat |
| `use_hybrid` | bool\|null | null | Override hybrid search for this request |
| `use_reranking` | bool\|null | null | Override re-ranking for this request |
| `rewrite_query` | bool\|null | null | Override query rewriting for this request |

**Response 200**
```json
{
  "answer": "The contract may be terminated with 30 days notice. [Source: contract.pdf, Page: 4]",
  "sources": [
    {
      "chunk_id": "abc123",
      "content": "Either party may terminate this agreement...",
      "metadata": { "source": "contract.pdf", "page": 4 },
      "relevance_score": 0.0823
    }
  ],
  "tokens_used": 312,
  "latency_ms": 843,
  "model": "gpt-4o-mini",
  "rewritten_query": "termination conditions notice period contract",
  "conversation_id": null,
  "used_hybrid": true,
  "used_reranking": false
}
```

---

## Conversations (Multi-turn Chat)

### `POST /conversations`
Create a new conversation session.

**Response 201**
```json
{
  "session_id": "b3d4c5e6-...",
  "message": "Conversation session created. Pass this ID as conversation_id in POST /query."
}
```

---

### `GET /conversations/{session_id}`
Get the full history of a conversation.

**Response 200**
```json
{
  "session_id": "b3d4c5e6-...",
  "turn_count": 2,
  "history": [
    { "role": "user", "content": "What does the contract say about payment?" },
    { "role": "assistant", "content": "Payments are due within 30 days... [Source: contract.pdf, Page: 7]" },
    { "role": "user", "content": "And termination?" },
    { "role": "assistant", "content": "Either party can terminate with 30 days notice... [Source: contract.pdf, Page: 4]" }
  ],
  "created_at": "2026-07-04T10:00:00",
  "last_active": "2026-07-04T10:05:22"
}
```

---

### `DELETE /conversations/{session_id}`
Clear and delete a conversation session.

**Response 200**
```json
{ "status": "deleted", "session_id": "b3d4c5e6-..." }
```

---

## Multi-turn Chat Example

```bash
# 1. Create a conversation
SESSION=$(curl -s -X POST http://localhost:8000/conversations | python -c "import sys,json; print(json.load(sys.stdin)['session_id'])")

# 2. First question
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is this document about?\", \"conversation_id\": \"$SESSION\"}"

# 3. Follow-up (system remembers the first question)
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Can you give me more details about that?\", \"conversation_id\": \"$SESSION\"}"
```
