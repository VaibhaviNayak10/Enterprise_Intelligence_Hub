
from src.ingestion.document_loader import load_documents

from src.embeddings.embedding_generator import (
    embed_chunks
)

from src.vectorstore.chroma_store import (
    add_documents,
    get_collection
)


# 1. Load document chunks
print("\nLoading documents...")

chunks = load_documents()

print("Total chunks:", len(chunks))


# 2. Generate embeddings
print("\nGenerating embeddings...")

embeddings = embed_chunks(chunks)

print("Total embeddings:", len(embeddings))


# 3. Insert into ChromaDB
print("\nInserting documents into ChromaDB...")

stored_count = add_documents(
    chunks,
    embeddings
)

print("Stored records:", stored_count)


# 4. Verify database
collection = get_collection()

print("\nDatabase verification")

print("Collection:", collection.name)

print("Total records:", collection.count())


# 5. Verify one stored document
if chunks:

    result = collection.get(
        ids=[chunks[0]["id"]],
        include=["documents", "metadatas"]
    )

    print("\nFirst stored document:")

    print("ID:", result["ids"][0])

    print("Text:", result["documents"][0])

    print("Metadata:", result["metadatas"][0])


print("\nDocument insertion test completed!")