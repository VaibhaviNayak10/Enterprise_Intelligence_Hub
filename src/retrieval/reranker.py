
import logging
import os
from functools import lru_cache
from contextlib import redirect_stderr

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def load_reranker():
    """
    Load and cache the Cross-Encoder model.

    Redirect stderr during initialization to prevent
    tqdm progress output from failing under MCP stdio.
    """

    logger.info("Loading cross-encoder model: %s", MODEL_NAME)

    with open(os.devnull, "w") as null_stream:
        with redirect_stderr(null_stream):
            model = CrossEncoder(MODEL_NAME)

    logger.info("Cross-encoder loaded successfully")

    return model


def rerank_documents(query, documents, top_k=5):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be positive")

    if not documents:
        return []

    model = load_reranker()

    pairs = [
        (query, document["text"])
        for document in documents
    ]

    # Disable progress output during prediction.
    scores = model.predict(
        pairs,
        show_progress_bar=False
    )

    reranked_documents = []

    for document, score in zip(documents, scores):
        result = document.copy()
        result["rerank_score"] = float(score)
        reranked_documents.append(result)

    reranked_documents.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return reranked_documents[:top_k]


def filter_relevant_documents(
    documents,
    min_score=None
):
    """
    Remove documents below the configured Cross-Encoder score.

    When min_score is None, no documents are removed.
    """

    if min_score is None:
        return documents

    if isinstance(min_score, bool) or not isinstance(
        min_score, (int, float)
    ):
        raise ValueError("min_score must be numeric or None")

    if not documents:
        return []

    return [
        document
        for document in documents
        if document.get("rerank_score", float("-inf")) >= min_score
    ]
