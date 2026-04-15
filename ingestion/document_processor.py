"""Document ingestion pipeline — loads, chunks, and embeds documents."""
import hashlib
import logging
from pathlib import Path
from typing import Any

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain.schema import Document

logger = logging.getLogger(__name__)


def _doc_id(content: str, source: str) -> str:
    """Stable ID for a chunk based on content hash."""
    return hashlib.md5(f"{source}::{content[:100]}".encode()).hexdigest()


class DocumentProcessor:
    """Loads files, splits into chunks, returns LangChain Documents."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load_file(self, path: str | Path) -> list[Document]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            loader = TextLoader(str(path), encoding="utf-8")

        docs = loader.load()
        logger.info(f"Loaded {len(docs)} pages from {path.name}")
        return docs

    def load_directory(self, directory: str | Path, glob: str = "**/*.{txt,md,pdf}") -> list[Document]:
        directory = Path(directory)
        all_docs: list[Document] = []
        for pattern in ["**/*.txt", "**/*.md", "**/*.pdf"]:
            for file in directory.glob(pattern):
                try:
                    all_docs.extend(self.load_file(file))
                except Exception as e:
                    logger.warning(f"Skipping {file}: {e}")
        logger.info(f"Loaded {len(all_docs)} documents from {directory}")
        return all_docs

    def chunk(self, docs: list[Document]) -> list[Document]:
        chunks = self.splitter.split_documents(docs)
        # Add stable IDs and chunk index
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = _doc_id(chunk.page_content, chunk.metadata.get("source", ""))
            chunk.metadata["chunk_index"] = i
        logger.info(f"Split into {len(chunks)} chunks")
        return chunks

    def process(self, path: str | Path) -> list[Document]:
        """Load + chunk in one call."""
        p = Path(path)
        if p.is_dir():
            docs = self.load_directory(p)
        else:
            docs = self.load_file(p)
        return self.chunk(docs)
