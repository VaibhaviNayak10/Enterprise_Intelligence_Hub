from src.retrieval.semantic_search import search_documents

def reciprocal_rank_fusion(
    result_lists,
    k=60,
    top_k=5
):
    """
    Combine multiple ranked retrieval result lists
    using Reciprocal Rank Fusion.
    """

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

            # Prevent duplicate contributions from one retriever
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
    document_embeddings,
    bm25_retriever,
    top_k=5,
    candidate_k=20
):
    """
    Perform hybrid retrieval using BM25 and semantic search.
    Combine both rankings using Reciprocal Rank Fusion.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty")

    if not chunks:
        return []

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("Retrieval limits must be positive")

    # 1. Retrieve keyword-based results
    bm25_results = bm25_retriever.search(
        query,
        top_k=candidate_k
    )

    # 2. Retrieve semantic results
    semantic_results = search_documents(
        query=query,
        chunks=chunks,
        document_embeddings=document_embeddings,
        top_k=candidate_k
    )

    # 3. Combine both rankings using RRF
    hybrid_results = reciprocal_rank_fusion(
        result_lists=[
            bm25_results,
            semantic_results
        ],
        k=60,
        top_k=top_k
    )

    return hybrid_results
