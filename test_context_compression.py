
from src.ingestion.document_loader import load_documents
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.hybrid_search import hybrid_search
from src.retrieval.context_compressor import compress_documents

chunks = load_documents()
bm25_retriever = BM25Retriever(chunks)

query = "What happens to unused annual leave?"

print("\n========== RETRIEVAL ==========")

results = hybrid_search(
    query=query,
    chunks=chunks,
    bm25_retriever=bm25_retriever,
    top_k=5,
    candidate_k=20,
    rerank=True,
    rewrite=False
)

for rank, result in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Source:", result["source"])
    print("Rerank score:", result["rerank_score"])
    print("Original content:", result["text"])

print("\n========== RELEVANCE FILTERING ==========")

# Diagnostic only: inspect scores before choosing a threshold.
for result in results:
    print(
        result["source"],
        result["rerank_score"]
    )

print("\n========== CONTEXT COMPRESSION ==========")

compressed_results = compress_documents(
    query=query,
    documents=results,
    max_sentences_per_chunk=3
)

for rank, result in enumerate(compressed_results, start=1):

    print(f"\nRank: {rank}")
    print("Source:", result["source"])
    print("Compressed content:", result["text"])
    print("Original length:", len(result["original_text"]))
    print("Compressed length:", len(result["text"]))

print("\nAll tests completed.")
