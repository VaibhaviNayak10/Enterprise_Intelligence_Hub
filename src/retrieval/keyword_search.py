
import re
from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, chunks):

        if not chunks:
            raise ValueError("Document chunks cannot be empty")

        self.chunks = chunks
        self.chunk_ids = [chunk["id"] for chunk in chunks]

        if len(self.chunk_ids) != len(set(self.chunk_ids)):
            raise ValueError("Duplicate chunk IDs found")

        self.tokenized_documents = [
            self._tokenize(chunk["text"]) for chunk in chunks
        ]

        if any(not tokens for tokens in self.tokenized_documents):
            raise ValueError("Empty document encountered")

        self.bm25 = BM25Okapi(self.tokenized_documents)

    @staticmethod
    def _tokenize(text):

        return re.findall(r"\b\w+\b", text.lower())

    @staticmethod
    def _matches_metadata(chunk, where):
        """
        Match a chunk against simple metadata equality filters.

        Example:
            {"department": "HR"}
        """

        if where is None:
            return True

        metadata = chunk.get("metadata", {}).copy()

        # Source is also available at the top level.
        metadata.setdefault("source", chunk.get("source"))

        for key, expected_value in where.items():

            if key not in metadata:
                return False

            if metadata[key] != expected_value:
                return False

        return True

    def search(self, query, top_k=5, where=None):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be positive")

        if where is not None and not isinstance(where, dict):
            raise ValueError("Metadata filter must be a dictionary")

        tokenized_query = self._tokenize(query)

        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices:

            if scores[index] <= 0:
                continue

            chunk = self.chunks[index]

            # Apply metadata filtering before selecting top K.
            if not self._matches_metadata(chunk, where):
                continue

            result = chunk.copy()
            result["score"] = float(scores[index])

            results.append(result)

            if len(results) == top_k:
                break

        return results
