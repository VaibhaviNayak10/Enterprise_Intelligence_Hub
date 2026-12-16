
from src.ingestion.document_loader import load_documents
from src.embeddings.embedding_generator import embed_chunks
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.semantic_search import search_documents
from src.retrieval.hybrid_search import hybrid_search
from src.retrieval.reranker import rerank_documents

from src.evaluation.test_queries import EVALUATION_DATASET
from src.evaluation.evaluation_metrics import evaluate_retrieval


K = 5
CANDIDATE_K = 20

# Load documents and initialize retrieval components
chunks = load_documents()
document_embeddings = embed_chunks(chunks)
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

    print(f"\nEvaluating query: {query}")

    # 1. BM25
    bm25_results = bm25_retriever.search(
        query,
        top_k=K
    )

    # 2. Semantic
    semantic_results = search_documents(
        query,
        chunks,
        document_embeddings,
        top_k=K
    )

    # 3. Hybrid retrieval
    hybrid_results = hybrid_search(
        query=query,
        chunks=chunks,
        document_embeddings=document_embeddings,
        bm25_retriever=bm25_retriever,
        top_k=CANDIDATE_K,
        candidate_k=CANDIDATE_K
    )

    # 4. Reranking
    reranked_results = rerank_documents(
        query=query,
        documents=hybrid_results,
        top_k=K
    )

    methods = {
        "BM25": bm25_results,
        "Semantic": semantic_results,
        "Hybrid": hybrid_results[:K],
        "Hybrid + Reranking": reranked_results
    }

    for method, results in methods.items():

        metrics = evaluate_retrieval(
            results,
            relevant_ids,
            k=K
        )

        evaluation_results[method].append(metrics)


# Display average metrics across all queries
print("\n========== RETRIEVAL EVALUATION ==========")

for method, query_metrics in evaluation_results.items():

    print(f"\n{method}")

    for metric in query_metrics[0]:
        average = sum(
            result[metric] for result in query_metrics
        ) / len(query_metrics)

        print(f"{metric}: {average:.4f}")

    print("-" * 45)
