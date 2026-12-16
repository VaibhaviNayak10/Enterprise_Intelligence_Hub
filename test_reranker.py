
from src.ingestion.document_loader import load_documents
from src.embeddings.embedding_generator import embed_chunks
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.hybrid_search import hybrid_search
from src.retrieval.reranker import rerank_documents


chunks = load_documents()

document_embeddings = embed_chunks(chunks)

bm25_retriever = BM25Retriever(chunks)

query = "How many leaves can an employee take?"

hybrid_results = hybrid_search(
    query=query,
    chunks=chunks,
    document_embeddings=document_embeddings,
    bm25_retriever=bm25_retriever,
    top_k=20,
    candidate_k=20
)

final_results = rerank_documents(
    query=query,
    documents=hybrid_results,
    top_k=5
)

for rank, result in enumerate(final_results, start=1):

    print(f"\nRank: {rank}")
    print("Source:", result["source"])
    print("RRF Score:", result["rrf_score"])
    print("Rerank Score:", result["rerank_score"])
    print("Content:", result["text"][:200])
    print("-" * 60)
