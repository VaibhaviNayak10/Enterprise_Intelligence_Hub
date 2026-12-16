
from src.ingestion.document_loader import load_documents

from src.embeddings.embedding_generator import embed_chunks

from src.retrieval.semantic_search import search_documents


# Load document chunks
chunks = load_documents()

# Generate document embeddings
document_embeddings = embed_chunks(chunks)

# Perform semantic search
query = "How many leaves can an employee take?"

results = search_documents(
    query=query,
    chunks=chunks,
    document_embeddings=document_embeddings,
    top_k=5
)

# Display results
for rank, result in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("ID:", result["id"])
    print("Source:", result["source"])
    print("Similarity:", result["score"])
    print("Content:", result["content"][:200])
    print("-" * 60)

