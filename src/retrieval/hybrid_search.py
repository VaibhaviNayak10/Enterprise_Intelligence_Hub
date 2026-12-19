
from src.retrieval.semantic_search import search_documents
from src.retrieval.reranker import (rerank_documents , filter_relevant_documents)
from src.retrieval.query_rewriter import rewrite_query


def reciprocal_rank_fusion(result_lists, k=60, top_k=20):

    if not result_lists:
        return []

    if k <= 0 or top_k <= 0:
        raise ValueError("k and top_k must be positive")

    fused_scores = {}
    result_lookup = {}

    for results in result_lists:

        seen_in_list = set()

        for rank, result in enumerate(results, start=1):

            chunk_id = result["id"]

            if chunk_id in seen_in_list:
                continue

            seen_in_list.add(chunk_id)

            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0.0
                result_lookup[chunk_id] = result

            fused_scores[chunk_id] += 1 / (k + rank)

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    fused_results = []

    for chunk_id in ranked_ids[:top_k]:

        result = result_lookup[chunk_id].copy()
        result["rrf_score"] = fused_scores[chunk_id]

        fused_results.append(result)

    return fused_results


def hybrid_search(
    query,
    chunks,
    bm25_retriever,
    top_k=5,
    candidate_k=20,
    rerank=True,
    where=None,
    rewrite=True,
    min_rerank_score=None
):
    """
    Hybrid retrieval using BM25 and ChromaDB,
    with optional query rewriting, metadata filtering,
    and Cross-Encoder reranking.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    if not chunks:
        return []

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("Retrieval limits must be positive")

    if candidate_k < top_k:
        raise ValueError(
            "candidate_k must be greater than or equal to top_k"
        )

    if where is not None and not isinstance(where, dict):
        raise ValueError("Metadata filter must be a dictionary")

    current_ids = {chunk["id"] for chunk in chunks}
    bm25_ids = set(bm25_retriever.chunk_ids)

    if current_ids != bm25_ids:
        raise ValueError(
            "BM25 index and supplied document chunks are inconsistent."
        )

    # 1. Rewrite the query when enabled.
    retrieval_query = query.strip()

    if rewrite:
        retrieval_query = rewrite_query(retrieval_query)

    # 2. BM25 retrieval.
    bm25_results = bm25_retriever.search(
        retrieval_query,
        top_k=candidate_k,
        where=where
    )

    # 3. Semantic retrieval.
    semantic_results = search_documents(
        query=retrieval_query,
        top_k=candidate_k,
        where=where
    )

    # 4. Reciprocal Rank Fusion.
    fused_results = reciprocal_rank_fusion(
        result_lists=[
            bm25_results,
            semantic_results
        ],
        k=60,
        top_k=candidate_k
    )

    
    # 5. Cross-Encoder reranking and relevance filtering
    if rerank and fused_results:

        reranked_results = rerank_documents(
            query=query,
            documents=fused_results,
            top_k=top_k
        )

        return filter_relevant_documents(
            documents=reranked_results,
            min_score=min_rerank_score
        )

    return fused_results[:top_k]
