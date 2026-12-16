import re
from rank_bm25 import BM25Okapi

class BM25Retriever:

    def __init__(self,chunks):

        if not chunks:
            raise ValueError("Document chunks cannot be empty")

        self.chunks=chunks
        self.chunk_ids = [chunk["id"] for chunk in chunks]

        if len(self.chunk_ids) != len(set(self.chunk_ids)):
            raise ValueError("Duplicate chunk IDs found")

        self.tokenized_documents = [
            self._tokenize(chunk["text"]) for chunk in chunks
        ]

        if any(not tokens for tokens in self.tokenized_documents):
            raise ValueError("Empty document encountered")

        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_documents)

    @staticmethod
    def _tokenize(text):

        return re.findall(
            r"\b\w+\b",
            text.lower()
        )

    def search(self,query,top_k=5):

        if not isinstance(query,str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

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

        for index in ranked_indices[:top_k]:

            if scores[index] <= 0:
                continue

            result = self.chunks[index].copy()

            result["score"] = float(scores[index])

            results.append(result)

        return results

