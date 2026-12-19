
from src.ingestion.document_loader import load_documents
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.hybrid_search import hybrid_search

print("Loading documents...")
chunks = load_documents()

bm25_retriever = BM25Retriever(chunks)

query = "What leave benefits are available to employees?"

# Test 1: No metadata filter
print("\n========== WITHOUT FILTER ==========")

results = hybrid_search(
    query=query,
    chunks=chunks,
    bm25_retriever=bm25_retriever,
    top_k=5,
    candidate_k=20,
    rerank=False
)

for result in results:
    print(result["source"], result["metadata"].get("department"))

# Test 2: HR metadata filter
print("\n========== HR FILTER ==========")

results = hybrid_search(
    query=query,
    chunks=chunks,
    bm25_retriever=bm25_retriever,
    top_k=5,
    candidate_k=20,
    rerank=False,
    where={"department": "HR"}
)

for result in results:
    print(result["source"], result["metadata"].get("department"))

    assert result["metadata"].get("department") == "HR"

print("\nMetadata filtering test completed.")
