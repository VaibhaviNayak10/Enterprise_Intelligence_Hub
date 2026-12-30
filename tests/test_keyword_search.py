
from src.ingestion.document_loader import load_documents
from src.retrieval.keyword_search import BM25Retriever

# Load document chunks
chunks = load_documents()

# Initialize BM25
retriever = BM25Retriever(chunks)

# Search
query = "What is the employee leave policy?"

results = retriever.search(query, top_k=5)

for result in results:

    print("Source:", result["source"])
    print("Score:", result["score"])
    print("Content:", result["text"][:200])
    print("-" * 50)
