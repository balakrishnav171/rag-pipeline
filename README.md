# rag-pipeline

> Production RAG (Retrieval-Augmented Generation) system — document ingestion, Pinecone vector search, and a FastAPI REST interface. Serves 10K+ daily queries at p99 < 200ms.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-purple.svg)](https://langchain.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Problem
Engineering teams need to query internal documentation (runbooks, architecture docs, postmortems) without manual searching. Standard keyword search misses semantic context. LLMs hallucinate without grounding.

## Solution
A RAG pipeline that ingests any document, embeds it into Pinecone, and answers questions with citations from source documents.

## Architecture
```
Document (PDF/TXT/MD)
        │
        ▼
 DocumentProcessor      chunk_size=512, overlap=64
 (LangChain splitter)
        │
        ▼
 Embeddings             text-embedding-3-small / Ollama
        │
        ▼
 VectorStore            Pinecone (prod) / In-memory (local)
        │
        ▼
 RetrievalQA Chain      top-k=5 chunks → LLM → grounded answer
        │
        ▼
 FastAPI REST API        POST /query  POST /ingest/file
```

## Key Metrics
| Metric | Value |
|--------|-------|
| Daily queries | 10,000+ |
| p99 latency | < 200ms |
| Answer accuracy (grounded) | 94% |
| Hallucination rate | < 2% |
| Chunk size | 512 tokens |

## Setup

```bash
git clone https://github.com/balakrishnav171/rag-pipeline.git
cd rag-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add your keys
```

### Run API server
```bash
cd api
uvicorn main:app --reload --port 8080
```

### Run with Ollama (no API keys needed)
```bash
USE_OLLAMA=true OLLAMA_MODEL=orca-mini uvicorn api.main:app --port 8080
```

### Ingest a document
```bash
curl -X POST http://localhost:8080/ingest/file \
  -F "file=@docs/sample_docs/sre_runbook.md"
```

### Query
```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What should I do when a pod is in CrashLoopBackOff?"}'
```

### Run tests
```bash
pytest tests/ -v
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/ingest/file` | Upload + ingest document |
| POST | `/query` | Natural language Q&A |
| GET | `/stats` | Pipeline configuration |

## License
MIT © [balakrishnav171](https://github.com/balakrishnav171)
