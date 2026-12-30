
from src.ingestion.document_loader import load_documents
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.semantic_search import search_documents
from src.retrieval.hybrid_search import hybrid_search
from tests.evaluation.test_queries import EVALUATION_DATASET
from src.evaluation.evaluation_metrics import evaluate_retrieval


K = 5
CANDIDATE_K = 20

chunks = load_documents()

bm25_retriever = BM25Retriever(chunks)

evaluation_results = {
    "BM25": [],
    "Semantic": [],
    "Hybrid": [],
    "Hybrid + Reranking": []
}

for test_case in EVALUATION_DATASET:

    query = test_case["query"]
    relevant_ids = set(test_case["relevant_chunk_ids"])

    print(f"\nEvaluating: {query}")

    # 1. BM25
    bm25_results = bm25_retriever.search(
        query,
        top_k=K
    )

    # 2. Semantic
    semantic_results = search_documents(
        query,
        top_k=K
    )

    # 3. Hybrid without reranking
    hybrid_results = hybrid_search(
        query=query,
        chunks=chunks,
        bm25_retriever=bm25_retriever,
        top_k=K,
        candidate_k=CANDIDATE_K,
        rerank=False
    )

    # 4. Hybrid with reranking
    reranked_results = hybrid_search(
        query=query,
        chunks=chunks,
        bm25_retriever=bm25_retriever,
        top_k=K,
        candidate_k=CANDIDATE_K,
        rerank=True
    )

    methods = {
        "BM25": bm25_results,
        "Semantic": semantic_results,
        "Hybrid": hybrid_results,
        "Hybrid + Reranking": reranked_results
    }

    for method, results in methods.items():

        metrics = evaluate_retrieval(
            results,
            relevant_ids,
            k=K
        )

        evaluation_results[method].append(metrics)


# Display average metrics
print("\n========== RETRIEVAL EVALUATION ==========")

for method, query_metrics in evaluation_results.items():

    print(f"\n{method}")

    for metric in query_metrics[0]:

        average = sum(
            result[metric]
            for result in query_metrics
        ) / len(query_metrics)

        print(f"{metric}: {average:.4f}")

    print("-" * 45)
