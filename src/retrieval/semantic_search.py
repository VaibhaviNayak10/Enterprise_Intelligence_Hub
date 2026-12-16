
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings.embedding_generator import embed_query


def search_documents(
    query,
    chunks,
    document_embeddings,
    top_k=3
):
    """
    Retrieve relevant document chunks using semantic similarity.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    if not chunks:
        return []

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    document_embeddings = np.asarray(
        document_embeddings,
        dtype=np.float32
    )

    # Validate embedding structure
    if document_embeddings.ndim != 2:
        raise ValueError("Document embeddings must be 2D")

    if len(chunks) != len(document_embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match"
        )

    if not np.isfinite(document_embeddings).all():
        raise ValueError("Invalid values in document embeddings")

    # Generate query embedding
    query_embedding = np.asarray(
        embed_query(query),
        dtype=np.float32
    ).reshape(1, -1)

    if query_embedding.shape[1] != document_embeddings.shape[1]:
        raise ValueError("Query and document dimensions do not match")

    # Calculate cosine similarity
    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Rank chunks by similarity
    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for index in ranked_indices[:top_k]:

        results.append({

            "id": chunks[index]["id"],

            "source": chunks[index]["source"],

            "text": chunks[index]["text"],

            "metadata": chunks[index]["metadata"],

            "score": float(scores[index])

        })

    return results
