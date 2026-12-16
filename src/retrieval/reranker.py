
import logging
from functools import lru_cache

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def load_reranker():
    logger.info("Loading cross-encoder model: %s", MODEL_NAME)
    model = CrossEncoder(MODEL_NAME)
    logger.info("Cross-encoder loaded successfully")
    return model


def rerank_documents(query, documents, top_k=5):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not documents:
        return []

    model = load_reranker()

    pairs = [
        (query, document["text"])
        for document in documents
    ]

    scores = model.predict(pairs)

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
