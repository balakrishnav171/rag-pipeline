"""RAG retrieval chain — combines vector search with LLM answer generation."""
import logging
from typing import Any

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

logger = logging.getLogger(__name__)

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:""",
)


def build_rag_chain(llm, retriever) -> RetrievalQA:
    """Build a RetrievalQA chain with custom prompt."""
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    logger.info("RAG chain built")
    return chain


def query(chain: RetrievalQA, question: str) -> dict[str, Any]:
    """Run a query and return answer + sources."""
    result = chain.invoke({"query": question})
    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "chunk_index": doc.metadata.get("chunk_index", 0),
            "preview": doc.page_content[:200],
        }
        for doc in result.get("source_documents", [])
    ]
    return {
        "answer": result.get("result", "").strip(),
        "sources": sources,
        "num_sources": len(sources),
    }
