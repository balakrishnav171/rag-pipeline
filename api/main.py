"""RAG Pipeline FastAPI — document ingestion + semantic search + Q&A endpoints."""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rag-pipeline")

# Global state
_chain = None
_vsm = None
_processor = None


def _build_llm():
    use_ollama = os.getenv("USE_OLLAMA", "false").lower() == "true"
    if use_ollama:
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "orca-mini"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0.1,
        )
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="gpt-4o", temperature=0.1, api_key=os.getenv("OPENAI_API_KEY", ""))


def _build_embeddings():
    use_ollama = os.getenv("USE_OLLAMA", "false").lower() == "true"
    if use_ollama:
        from langchain_community.embeddings import OllamaEmbeddings
        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_MODEL", "orca-mini"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        api_key=os.getenv("OPENAI_API_KEY", ""),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _chain, _vsm, _processor
    from ingestion.document_processor import DocumentProcessor
    from ingestion.vector_store import VectorStoreManager
    from retrieval.rag_chain import build_rag_chain

    llm = _build_llm()
    embeddings = _build_embeddings()
    _processor = DocumentProcessor(
        chunk_size=int(os.getenv("CHUNK_SIZE", 512)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 64)),
    )
    _vsm = VectorStoreManager(
        embeddings=embeddings,
        index_name=os.getenv("PINECONE_INDEX_NAME", "rag-pipeline"),
        use_pinecone=bool(os.getenv("PINECONE_API_KEY")),
    )

    # Pre-load sample docs if present
    sample_dir = Path("docs/sample_docs")
    if sample_dir.exists():
        chunks = _processor.process(sample_dir)
        if chunks:
            _vsm.ingest(chunks)

    retriever = _vsm.as_retriever(top_k=int(os.getenv("TOP_K_RESULTS", 5)))
    _chain = build_rag_chain(llm=llm, retriever=retriever)
    logger.info("RAG pipeline ready")
    yield


app = FastAPI(
    title="RAG Pipeline API",
    description="Production RAG system — document ingestion, vector search, Q&A",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    num_sources: int


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "rag-pipeline", "version": "1.0.0"}


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload and ingest a document (txt, md, pdf)."""
    allowed = {".txt", ".md", ".pdf"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}. Allowed: {allowed}")

    tmp_path = Path(f"/tmp/{file.filename}")
    try:
        tmp_path.write_bytes(await file.read())
        chunks = _processor.process(tmp_path)
        count = _vsm.ingest(chunks)
        return {"status": "ingested", "filename": file.filename, "chunks": count}
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/query", response_model=QueryResponse)
async def query_rag(req: QueryRequest) -> QueryResponse:
    """Query the RAG pipeline with a natural language question."""
    if not _chain:
        raise HTTPException(503, "RAG chain not initialized")
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    from retrieval.rag_chain import query as run_query
    result = run_query(_chain, req.question)
    return QueryResponse(**result)


@app.get("/stats")
async def stats() -> dict:
    """Return pipeline statistics."""
    return {
        "llm_backend": "ollama" if os.getenv("USE_OLLAMA", "false") == "true" else "openai",
        "vector_store": "pinecone" if os.getenv("PINECONE_API_KEY") else "in-memory",
        "chunk_size": int(os.getenv("CHUNK_SIZE", 512)),
        "top_k": int(os.getenv("TOP_K_RESULTS", 5)),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
