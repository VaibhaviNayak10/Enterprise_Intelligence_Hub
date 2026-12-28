
import re

from src.retrieval.reranker import load_reranker


def split_sentences(text):
    """
    Split document text into individual sentences.

    Protect common abbreviations such as Rs. before splitting
    to prevent monetary amounts from being separated.
    """

    if not isinstance(text, str) or not text.strip():
        return []

    # Temporarily protect Rs. when followed by a monetary amount.
    protected_text = re.sub(
        r"\bRs\.(?=\s*\d)",
        "Rs<PROTECTED_PERIOD>",
        text.strip(),
        flags=re.IGNORECASE
    )

    sentences = re.split(
        r"(?<=[.!?])\s+",
        protected_text
    )

    # Restore the original abbreviation.
    sentences = [
        sentence.replace(
            "Rs<PROTECTED_PERIOD>",
            "Rs."
        ).replace(
            "rs<PROTECTED_PERIOD>",
            "rs."
        ).strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return sentences


def compress_documents(
    query,
    documents,
    max_sentences_per_chunk=3
):
    """
    Extract the most relevant sentences from each document chunk.

    Original metadata and source information are preserved.
    Monetary amounts using Rs. are protected during sentence splitting.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    if max_sentences_per_chunk <= 0:
        raise ValueError(
            "max_sentences_per_chunk must be positive"
        )

    if not documents:
        return []

    model = load_reranker()
    compressed_documents = []

    for document in documents:

        sentences = split_sentences(document["text"])

        if not sentences:
            continue

        pairs = [
            (query, sentence)
            for sentence in sentences
        ]

        scores = model.predict(pairs)

        ranked_sentences = sorted(
            zip(sentences, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        selected = ranked_sentences[:max_sentences_per_chunk]

        # Preserve the original sentence order in the final context.
        selected_sentences = {
            sentence for sentence, score in selected
        }

        compressed_text = " ".join(
            sentence
            for sentence in sentences
            if sentence in selected_sentences
        )

        result = document.copy()
        result["original_text"] = document["text"]
        result["text"] = compressed_text

        compressed_documents.append(result)

    return compressed_documents
