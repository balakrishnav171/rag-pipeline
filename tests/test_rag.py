"""Tests for RAG pipeline — document processing and chain logic."""
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from langchain.schema import Document

from ingestion.document_processor import DocumentProcessor, _doc_id


class TestDocumentProcessor:
    def setup_method(self):
        self.proc = DocumentProcessor(chunk_size=200, chunk_overlap=20)

    def test_chunk_text_documents(self):
        docs = [Document(page_content="A " * 300, metadata={"source": "test.txt"})]
        chunks = self.proc.chunk(docs)
        assert len(chunks) > 1
        for chunk in chunks:
            assert "chunk_id" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_chunk_ids_are_stable(self):
        docs = [Document(page_content="Hello world " * 50, metadata={"source": "test.txt"})]
        chunks1 = self.proc.chunk(docs)
        chunks2 = self.proc.chunk(docs)
        assert [c.metadata["chunk_id"] for c in chunks1] == [c.metadata["chunk_id"] for c in chunks2]

    def test_chunk_respects_size(self):
        long_text = "word " * 1000
        docs = [Document(page_content=long_text, metadata={"source": "big.txt"})]
        chunks = self.proc.chunk(docs)
        for chunk in chunks:
            assert len(chunk.page_content) <= 250  # chunk_size + some overlap

    def test_doc_id_deterministic(self):
        id1 = _doc_id("hello world", "file.txt")
        id2 = _doc_id("hello world", "file.txt")
        assert id1 == id2
        assert len(id1) == 32  # md5 hex

    def test_doc_id_different_content(self):
        id1 = _doc_id("content A", "file.txt")
        id2 = _doc_id("content B", "file.txt")
        assert id1 != id2

    def test_load_markdown_file(self, tmp_path):
        f = tmp_path / "test.md"
        f.write_text("# Title\n\nSome content here.\n\nMore content.")
        docs = self.proc.load_file(f)
        assert len(docs) >= 1
        assert "Title" in docs[0].page_content

    def test_process_directory(self, tmp_path):
        (tmp_path / "a.txt").write_text("Document A content. " * 20)
        (tmp_path / "b.txt").write_text("Document B content. " * 20)
        chunks = self.proc.process(tmp_path)
        assert len(chunks) >= 2

    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            self.proc.load_file("/nonexistent/path/file.txt")


class TestRagChain:
    def test_build_chain_with_fake_llm(self):
        from retrieval.rag_chain import build_rag_chain
        from langchain_community.llms.fake import FakeListLLM
        from langchain_core.retrievers import BaseRetriever
        from langchain_core.callbacks import CallbackManagerForRetrieverRun

        class FakeRetriever(BaseRetriever):
            def _get_relevant_documents(self, query, *, run_manager=None):
                return []

        llm = FakeListLLM(responses=["Test answer."])
        chain = build_rag_chain(llm=llm, retriever=FakeRetriever())
        assert chain is not None

    def test_query_returns_expected_shape(self):
        from retrieval.rag_chain import query
        mock_chain = MagicMock()
        mock_doc = Document(
            page_content="The answer is 42.",
            metadata={"source": "book.txt", "chunk_index": 0}
        )
        mock_chain.invoke.return_value = {
            "result": "The answer is 42.",
            "source_documents": [mock_doc],
        }
        result = query(mock_chain, "What is the answer?")
        assert result["answer"] == "The answer is 42."
        assert len(result["sources"]) == 1
        assert result["num_sources"] == 1
        assert "preview" in result["sources"][0]
