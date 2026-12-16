
from src.ingestion.document_loader import load_documents

from src.embeddings.embedding_generator import embed_chunks

from src.retrieval.keyword_search import BM25Retriever

from src.retrieval.hybrid_search import hybrid_search


# Load document chunks
chunks = load_documents()

# Generate document embeddings
document_embeddings = embed_chunks(chunks)

# Initialize BM25 index once
bm25_retriever = BM25Retriever(chunks)

# Search query
query = "How many leaves can an employee take?"

# Perform hybrid retrieval
results = hybrid_search(
    query=query,
    chunks=chunks,
    document_embeddings=document_embeddings,
    bm25_retriever=bm25_retriever,
    top_k=5,
    candidate_k=20
)

# Display results
for rank, result in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Chunk ID:", result["id"])
    print("Source:", result["source"])
    print("RRF Score:", result["rrf_score"])
    print("Content:", result["text"][:200])

    print("-" * 60)
