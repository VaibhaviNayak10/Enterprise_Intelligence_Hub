
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "all-MiniLM-L6-v2"

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully!")


def generate_embeddings(chunks):

    if not chunks:
        raise ValueError("No document chunks available.")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    document_embeddings = model.encode(
        texts,
        convert_to_numpy=True
    )

    print(
        f"Generated embeddings for {len(texts)} chunks."
    )

    return document_embeddings


def search_documents(
    query,
    chunks,
    document_embeddings,
    top_k=3
):

    if not query.strip():
        return []

    if not chunks:
        return []

    # Generate query embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    # Calculate cosine similarity
    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Rank documents
    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for index in ranked_indices[:top_k]:

        results.append({
            "source": chunks[index]["source"],
            "content": chunks[index]["text"],
            "score": float(scores[index])
        })

    return results
