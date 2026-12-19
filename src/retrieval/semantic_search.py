
from src.embeddings.embedding_generator import embed_query
from src.vectorstore.chroma_store import query_documents


def search_documents(
    query,
    chunks=None,
    document_embeddings=None,
    top_k=3,
    where=None
):
    """
    Retrieve relevant document chunks using ChromaDB.

    Args:
        query: User's search query.
        chunks: Optional document chunks (maintained for compatibility).
        document_embeddings: Optional embeddings (maintained for compatibility).
        top_k: Maximum number of results.
        where: Optional ChromaDB metadata filter.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    if where is not None and not isinstance(where, dict):
        raise ValueError("Metadata filter must be a dictionary")

    # Generate query embedding
    query_embedding = embed_query(query)

    # Retrieve documents with optional metadata filtering
    results = query_documents(
        query_embedding=query_embedding,
        top_k=top_k,
        where=where
    )

    return results
