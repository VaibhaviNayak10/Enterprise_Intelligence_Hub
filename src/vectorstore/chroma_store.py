
import chromadb
from pathlib import Path


# --------------------------------------------------
# Database Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHROMA_DB_PATH = PROJECT_ROOT / "data" / "chroma_db"

COLLECTION_NAME = "enterprise_documents"


# --------------------------------------------------
# Initialize Persistent ChromaDB Client
# --------------------------------------------------

def get_chroma_client():

    """
    Initialize and return a persistent ChromaDB client.

    Database files are stored locally and remain
    available after application restarts.
    """

    CHROMA_DB_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH)
    )

    return client


# --------------------------------------------------
# Collection Management
# --------------------------------------------------

def get_collection():

    """
    Retrieve the existing collection or create it
    if it does not exist.
    """

    client = get_chroma_client()

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )

    return collection


# --------------------------------------------------
# Document Insertion
# --------------------------------------------------

def add_documents(chunks, embeddings, batch_size=100):

    """
    Insert or update document chunks and their embeddings
    in the ChromaDB collection.

    Args:
        chunks: Structured document chunks.
        embeddings: Corresponding embedding vectors.
        batch_size: Number of records processed per batch.

    Returns:
        Number of records upserted.
    """

    if not chunks:
        return 0

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    # Extract chunk IDs and validate uniqueness
    ids = [chunk.get("id") for chunk in chunks]

    if any(not chunk_id for chunk_id in ids):
        raise ValueError("Every chunk must have an ID.")

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found.")

    # Extract document text
    documents = [chunk.get("text", "") for chunk in chunks]

    if any(
        not isinstance(text, str) or not text.strip()
        for text in documents
    ):
        raise ValueError("Invalid or empty document text.")

    # Validate embedding dimensions
    for embedding in embeddings:

        if len(embedding) != 384:
            raise ValueError(
                "Expected 384-dimensional embeddings."
            )

    # Flatten metadata for ChromaDB
    metadatas = []

    for chunk in chunks:

        metadata = chunk.get("metadata", {}).copy()

        metadata["source"] = chunk["source"]

        # ChromaDB supports scalar metadata values
        for key, value in metadata.items():

            if not isinstance(
                value,
                (str, int, float, bool)
            ):
                raise ValueError(
                    f"Unsupported metadata value: {key}"
                )

        metadatas.append(metadata)

    # Get collection
    collection = get_collection()

    # Insert records in batches
    for start in range(0, len(chunks), batch_size):

        end = start + batch_size

        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end]
        )

    print(f"Successfully stored {len(chunks)} chunks.")

    return len(chunks)


# --------------------------------------------------
# Vector Retrieval
# --------------------------------------------------


def query_documents(query_embedding, top_k=3, where=None):

    """
    Retrieve similar document chunks from ChromaDB.

    Args:
        query_embedding: Query vector.
        top_k: Maximum number of results.
        where: Optional ChromaDB metadata filter.
    """

    if not query_embedding:
        raise ValueError("Query embedding cannot be empty.")

    if len(query_embedding) != 384:
        raise ValueError(
            "Expected a 384-dimensional query embedding."
        )

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if where is not None and not isinstance(where, dict):
        raise ValueError("Metadata filter must be a dictionary.")

    collection = get_collection()

    if collection.count() == 0:
        return []

    query_arguments = {
        "query_embeddings": [query_embedding],
        "n_results": top_k,
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    # Apply metadata filter when provided
    if where is not None:
        query_arguments["where"] = where

    results = collection.query(**query_arguments)

    retrieved_documents = []

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for chunk_id, document, metadata, distance in zip(
        ids, documents, metadatas, distances
    ):

        retrieved_documents.append({
            "id": chunk_id,
            "text": document,
            "source": metadata.get("source"),
            "metadata": metadata,
            "distance": float(distance),
            "similarity": float(1 - distance)
        })

    return retrieved_documents

