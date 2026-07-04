# KnowledgeAnchor — Deployment Guide

## Local Development (No Docker)

```bash
# 1. Clone & set up
git clone https://github.com/JayRathod07/knowledge-anchor.git
cd knowledge-anchor

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env         # Windows
# cp .env.example .env         # macOS/Linux
# Edit .env and add: OPENAI_API_KEY=sk-...

# 5. Start API server
uvicorn app.main:app --reload

# 6. Start Streamlit UI (separate terminal)
streamlit run frontend/app.py
```

API available at: http://localhost:8000  
Swagger UI at: http://localhost:8000/docs  
Streamlit UI at: http://localhost:8501

---

## Docker Compose (Recommended)

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed
- `.env` file configured

### Steps

```bash
# 1. Copy and fill in your .env
copy .env.example .env

# 2. Add your OpenAI API key to .env:
#    OPENAI_API_KEY=sk-...

# 3. Build and start all services
docker-compose up --build

# 4. Open the UI
#    http://localhost          (Streamlit via Nginx)
#    http://localhost/docs     (Swagger API docs)
#    http://localhost:8000     (API directly)
```

### Useful Docker commands

```bash
# View logs
docker-compose logs -f

# View only API logs
docker-compose logs -f api

# Stop all services
docker-compose down

# Stop and remove volumes (deletes indexed documents!)
docker-compose down -v

# Rebuild only the API container
docker-compose up --build api

# Run a one-off eval against the running API
docker-compose exec api python scripts/evaluate.py
```

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ Yes | — | Your OpenAI API key |
| `API_KEY` | No | `""` | Set to enable `X-API-Key` auth. Leave blank to disable |
| `LLM_MODEL` | No | `gpt-4o-mini` | Chat completion model |
| `EMBEDDING_MODEL` | No | `text-embedding-3-small` | Embedding model |
| `VECTOR_DB_PATH` | No | `./data/chroma_db` | ChromaDB storage path |
| `CHUNK_SIZE` | No | `512` | Document chunk size (chars) |
| `CHUNK_OVERLAP` | No | `50` | Overlap between chunks (chars) |
| `TOP_K_RETRIEVAL` | No | `5` | Chunks to retrieve per query |
| `USE_HYBRID_SEARCH` | No | `true` | Enable BM25 + vector hybrid search |
| `USE_RERANKING` | No | `false` | Enable cross-encoder re-ranking |
| `USE_QUERY_REWRITING` | No | `false` | Enable LLM query rewriting |
| `CONVERSATION_TTL_MINUTES` | No | `30` | Session expiry window |
| `CORS_ORIGINS` | No | `*` | Comma-separated allowed origins |
| `DEBUG` | No | `false` | Enable debug logging |

---

## AWS ECS Deployment

### Prerequisites
- AWS CLI configured: `aws configure`
- Docker Hub or ECR repository

### Steps

```bash
# 1. Build and push API image
docker build -t knowledge-anchor-api .
docker tag knowledge-anchor-api:latest <ECR_URI>/knowledge-anchor-api:latest
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ECR_URI>
docker push <ECR_URI>/knowledge-anchor-api:latest

# 2. Create ECS task definition (use the image URI above)
# 3. Create ECS service with desired count = 1
# 4. Set environment variables via ECS task environment or AWS Secrets Manager
# 5. Attach an Application Load Balancer
```

### Key Settings for Production
- Set `VECTOR_DB_PATH` to an EFS mount for persistence
- Set `API_KEY` to a strong random string
- Set `CORS_ORIGINS` to your frontend domain
- Use AWS Secrets Manager for `OPENAI_API_KEY`

---

## GCP Cloud Run Deployment

```bash
# Build and push to Google Artifact Registry
gcloud builds submit --tag gcr.io/<PROJECT_ID>/knowledge-anchor-api

# Deploy to Cloud Run
gcloud run deploy knowledge-anchor-api \
  --image gcr.io/<PROJECT_ID>/knowledge-anchor-api \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars OPENAI_API_KEY=<YOUR_KEY>
```

---

## Monitoring & Logs

Query logs are written to `data/query_logs.jsonl`:

```bash
# View recent queries
tail -f data/query_logs.jsonl | python -m json.tool

# Count queries per hour
cat data/query_logs.jsonl | python -c "
import json, sys
from collections import Counter
hours = Counter(line['timestamp'][:13] for line in (json.loads(l) for l in sys.stdin) if line.get('event')=='query')
for h, c in sorted(hours.items()): print(f'{h}:00  {c} queries')
"
```

Request logs are in `data/request_logs.jsonl`.
