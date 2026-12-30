
from src.ingestion.document_loader import load_documents
from src.embeddings.embedding_generator import (
    embed_chunks,
    embed_query
)

# Load document chunks
chunks = load_documents()

# Generate document embeddings
embeddings = embed_chunks(chunks)

# Validate dimensions
assert len(embeddings) == len(chunks)

for embedding in embeddings:
    assert len(embedding) == 384

print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))
print("Embedding dimensions:", len(embeddings[0]))

# Test query embedding
query = "What is the employee leave policy?"

query_vector = embed_query(query)

assert len(query_vector) == 384

print("Query embedding dimensions:", len(query_vector))
print("Embedding pipeline working successfully!")
