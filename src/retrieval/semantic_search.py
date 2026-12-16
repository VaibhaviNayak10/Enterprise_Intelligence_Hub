
from src.embeddings.embedding_generator import embed_query
from src.vectorstore.chroma_store import query_documents


def search_documents(
    query,
    chunks=None,
    document_embeddings=None,
    top_k=3
):
    """
    Retrieve relevant document chunks using ChromaDB.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    # Generate embedding for the user query
    query_embedding = embed_query(query)

    # Retrieve relevant chunks from ChromaDB
    results = query_documents(
        query_embedding=query_embedding,
        top_k=top_k
    )

    return results
