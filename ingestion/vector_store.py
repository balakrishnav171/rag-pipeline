"""Vector store abstraction — Pinecone in prod, in-memory for local/testing."""
import logging
from typing import Any

from langchain.schema import Document

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Wraps LangChain vector stores.
    Uses Pinecone when PINECONE_API_KEY is set, else falls back to in-memory FAISS/Chroma.
    """

    def __init__(self, embeddings, index_name: str = "rag-pipeline", use_pinecone: bool = True):
        self.embeddings = embeddings
        self.index_name = index_name
        self.use_pinecone = use_pinecone
        self._store = None

    def _init_pinecone(self):
        from pinecone import Pinecone, ServerlessSpec
        from langchain_pinecone import PineconeVectorStore
        import os

        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        existing = [i.name for i in pc.list_indexes()]
        if self.index_name not in existing:
            pc.create_index(
                name=self.index_name,
                dimension=1536,  # text-embedding-3-small
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            logger.info(f"Created Pinecone index: {self.index_name}")
        return PineconeVectorStore(index_name=self.index_name, embedding=self.embeddings)

    def _init_memory(self):
        """In-memory vector store using FAISS (no cloud deps)."""
        from langchain_community.vectorstores import FAISS
        # Seed with a dummy doc so FAISS index is created at correct dimension
        from langchain.schema import Document
        seed = [Document(page_content="init", metadata={})]
        store = FAISS.from_documents(seed, self.embeddings)
        store.delete([store.index_to_docstore_id[0]])  # remove seed
        return store

    def get_or_create(self):
        if self._store:
            return self._store
        if self.use_pinecone:
            try:
                self._store = self._init_pinecone()
                logger.info("Using Pinecone vector store")
            except Exception as e:
                logger.warning(f"Pinecone unavailable ({e}), falling back to in-memory store")
                self._store = self._init_memory()
        else:
            self._store = self._init_memory()
            logger.info("Using in-memory vector store")
        return self._store

    def ingest(self, chunks: list[Document]) -> int:
        """Add documents to vector store. Returns number ingested."""
        store = self.get_or_create()
        ids = [c.metadata.get("chunk_id", str(i)) for i, c in enumerate(chunks)]
        store.add_documents(chunks, ids=ids)
        logger.info(f"Ingested {len(chunks)} chunks into vector store")
        return len(chunks)

    def as_retriever(self, top_k: int = 5):
        store = self.get_or_create()
        return store.as_retriever(search_kwargs={"k": top_k})
