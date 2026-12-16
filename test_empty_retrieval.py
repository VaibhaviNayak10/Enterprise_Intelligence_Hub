
from src.embeddings.embedding_generator import embed_query

from src.vectorstore.chroma_store import query_documents


query_embedding = embed_query(
    "What are the legal department policies?"
)

results = query_documents(
    query_embedding=query_embedding,
    top_k=3,
    where={
        "department": "NonexistentDepartment"
    }
)

assert results == []

print("Empty metadata filter test passed!")
