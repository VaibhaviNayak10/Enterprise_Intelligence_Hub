
import logging
from functools import lru_cache

from src.ingestion.document_loader import load_documents
from src.vectorstore.chroma_store import get_collection
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.hybrid_search import hybrid_search
from src.retrieval.context_compressor import compress_documents

from src.agents.state import AgentState


logger = logging.getLogger(__name__)


# --------------------------------------------------
# RAG Resource Initialization
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_rag_resources():

    logger.info("Initializing RAG resources...")

    chunks = load_documents()

    if not chunks:
        raise RuntimeError("No documents found.")

    collection = get_collection()

    stored_data = collection.get(include=[])

    stored_ids = set(stored_data["ids"])
    current_ids = {chunk["id"] for chunk in chunks}

    if stored_ids != current_ids:
        raise RuntimeError(
            "ChromaDB is not synchronized with current documents. "
            "Run index_documents.py first."
        )

    bm25_retriever = BM25Retriever(chunks)

    logger.info(
        "RAG resources initialized with %s chunks.",
        len(chunks)
    )

    return chunks, bm25_retriever


# --------------------------------------------------
# Context Construction
# --------------------------------------------------

def build_context(compressed_results):

    context_parts = []

    for result in compressed_results:

        source = result.get("source", "Unknown source")
        metadata = result.get("metadata", {})
        page_number = metadata.get("page_number")

        source_info = f"Source: {source}"

        if page_number is not None:
            source_info += f" | Page: {page_number}"

        context_parts.append(
            f"{source_info}\n"
            f"Content: {result['text']}"
        )

    return "\n\n".join(context_parts)


# --------------------------------------------------
# Temporary RAG Diagnostics
# --------------------------------------------------




# --------------------------------------------------
# LangGraph RAG Node
# --------------------------------------------------

def rag_node(state: AgentState) -> dict:

    question = state["question"]

    is_reimbursement_query = "reimbursement" in question.lower()

    logger.info("Executing RAG node...")

    try:

        # Step 1: Initialize or reuse RAG resources
        chunks, bm25_retriever = get_rag_resources()

        # Step 2: Hybrid retrieval
        results = hybrid_search(
            query=question,
            chunks=chunks,
            bm25_retriever=bm25_retriever,
            top_k=5,
            candidate_k=20,
            rerank=True,
            rewrite=True,
            min_rerank_score=None
        )

        if not results:

            logger.warning("No relevant documents retrieved.")

            return {
                "retrieved_documents": [],
                "compressed_context": "",
                "execution_status": "no_retrieval_results"
            }

        logger.info(
            "Retrieved %s relevant documents.",
            len(results)
        )

        # Temporary diagnostic: inspect retrieved documents
        
        # Step 3: Context compression
        compressed_results = compress_documents(
            query=question,
            documents=results,
            max_sentences_per_chunk=3
        )

        if not compressed_results:

            logger.warning("No relevant context extracted.")

            return {
                "retrieved_documents": results,
                "compressed_context": "",
                "execution_status": "no_compressed_context"
            }

        # Temporary diagnostic: inspect compressed documents
       

        # Step 4: Construct source-aware context
        context = build_context(compressed_results)

        logger.info(
            "Context compression completed for %s chunks.",
            len(compressed_results)
        )

        # Step 5: Update LangGraph state
        return {
            "retrieved_documents": results,
            "compressed_context": context,
            "execution_status": "rag_completed"
        }

    except Exception as error:

        logger.exception("RAG node execution failed.")

        return {
            "error": f"RAG execution failed: {error}",
            "execution_status": "failed"
        }
