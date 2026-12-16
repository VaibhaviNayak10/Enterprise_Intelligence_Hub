
import math


def precision_at_k(results, relevant_ids, k=5):
    if k <= 0:
        raise ValueError("k must be positive")

    retrieved_ids = [result["id"] for result in results[:k]]

    relevant_count = sum(
        1 for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    )

    return relevant_count / k


def recall_at_k(results, relevant_ids, k=5):
    if not relevant_ids:
        raise ValueError("Relevant IDs cannot be empty")

    retrieved_ids = [result["id"] for result in results[:k]]

    relevant_count = sum(
        1 for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(results, relevant_ids):
    for rank, result in enumerate(results, start=1):
        if result["id"] in relevant_ids:
            return 1 / rank

    return 0.0


def ndcg_at_k(results, relevant_ids, k=5):
    if k <= 0:
        raise ValueError("k must be positive")

    retrieved_ids = [result["id"] for result in results[:k]]

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved_ids, start=1)
        if chunk_id in relevant_ids
    )

    ideal_relevant_count = min(k, len(relevant_ids))

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate_retrieval(results, relevant_ids, k=5):
    return {
        "precision@k": precision_at_k(results, relevant_ids, k),
        "recall@k": recall_at_k(results, relevant_ids, k),
        "mrr": reciprocal_rank(results[:k], relevant_ids),
        "ndcg@k": ndcg_at_k(results, relevant_ids, k)
    }
