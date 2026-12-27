
import logging
import os
from functools import lru_cache
from contextlib import redirect_stderr

from sentence_transformers import SentenceTransformer


# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
BATCH_SIZE = 32

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_embedding_model():
    """
    Load the embedding model once and reuse it.

    Suppress terminal progress output during initialization
    because MCP stdio transport may not have a usable stderr.
    """

    logger.info("Loading embedding model: %s", MODEL_NAME)

    # Redirect progress output to the null device during loading.
    with open(os.devnull, "w") as null_stream:
        with redirect_stderr(null_stream):
            model = SentenceTransformer(MODEL_NAME)

    if model.get_embedding_dimension() != EMBEDDING_DIMENSION:
        raise ValueError("Unexpected embedding dimension")

    logger.info("Embedding model loaded successfully")

    return model


def generate_embeddings(texts):
    """
    Generate normalized embeddings for a list of texts.
    """

    if not texts:
        return []

    if not all(
        isinstance(text, str) and text.strip()
        for text in texts
    ):
        raise ValueError(
            "All input texts must be non-empty strings"
        )

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.tolist()


def embed_chunks(chunks):
    """
    Generate embeddings for structured document chunks.
    """

    if not chunks:
        return []

    chunk_ids = [chunk.get("id") for chunk in chunks]

    if any(not chunk_id for chunk_id in chunk_ids):
        raise ValueError("Every chunk must have an ID")

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found")

    texts = [chunk.get("text", "") for chunk in chunks]

    embeddings = generate_embeddings(texts)

    logger.info(
        "Generated embeddings for %d chunks",
        len(embeddings)
    )

    return embeddings


def embed_query(query):
    """
    Generate an embedding for a user search query.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string"
        )

    return generate_embeddings([query])[0]
